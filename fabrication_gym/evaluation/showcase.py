"""Declared custom-target evaluation under paired, independently seeded episodes."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import secrets
from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import connected_components

from fabrication_gym.environments.fabrication import FabricationEnv
from fabrication_gym.environments.design import RunSettings, StructureDesign, write_json
from fabrication_gym.agents.participants import BASELINES, baseline
from fabrication_gym.simulation.training_transitions import FABRICATION_RATES, SENSITIVE_RATES, STOCHASTIC


@dataclass(frozen=True)
class Declaration:
    structure: StructureDesign
    settings: RunSettings
    episodes: int = 8
    si_slots: int | None = None

    def __post_init__(self):
        if not isinstance(self.structure, StructureDesign) or not isinstance(self.settings, RunSettings):
            raise ValueError("Declare a StructureDesign and RunSettings")
        if type(self.episodes) is not int or self.episodes < 2:
            raise ValueError("Formal evaluation requires at least two independently seeded episodes")
        slots = len(self.structure.target) if self.si_slots is None else self.si_slots
        if type(slots) is not int or not len(self.structure.target) <= slots <= 4*self.structure.nx*self.structure.ny:
            raise ValueError("Declared silicon slots must fit the target and the lattice")
        object.__setattr__(self, "si_slots", slots)
        # Only randomized starts are part of the formal design.
        object.__setattr__(self, "structure", replace(self.structure, initial=None))

    def document(self):
        return dict(format="graphene-showcase-declaration-v1", **asdict(self))

    @property
    def digest(self):
        data = json.dumps(self.document(), sort_keys=True, separators=(",", ":"))
        return sha256(data.encode()).hexdigest()

    def save(self, path):
        return write_json(path, dict(**self.document(), sha256=self.digest))

    @classmethod
    def load(cls, path):
        doc = json.loads(Path(path).read_text())
        if doc.pop("format") != "graphene-showcase-declaration-v1":
            raise ValueError("Unknown declaration format")
        digest = doc.pop("sha256")
        declaration = cls(StructureDesign(**doc.pop("structure")), RunSettings(**doc.pop("settings")), **doc)
        if digest != declaration.digest:
            raise ValueError("Declaration fingerprint mismatch")
        return declaration


def _ratio(value, denominator):
    return value / denominator if denominator else None


def _sites(obs):
    return np.flatnonzero(obs["si_at_site"]).tolist()


def _episode(env, declaration, policy, seed):
    started = perf_counter()
    obs, info = env.reset(seed=seed)
    simulation = perf_counter() - started
    inference = 0.
    design, settings = declaration.structure, declaration.settings
    target = design.target
    initial = _sites(obs)
    distance = info["initial_distance"]
    if tuple(np.flatnonzero(obs["target_si"])) != target or distance < 1 or distance != settings.displacement:
        raise RuntimeError("Reset violates the declared target or displacement")
    frames = [dict(sites=initial, action=None, event="initial", exposure=0)]
    counts = dict(intended_exchanges=0, unintended_exchanges=0, unsuccessful_irradiations=0,
                  protected_violations=0, invalid_actions=0)
    reason, invalid = None, None
    while reason is None:
        tic = perf_counter()
        try:
            if len(frames) == 1 and hasattr(policy, "reset"):
                policy.reset()
            action = policy(obs)
        except Exception as exc:
            # A participant policy failure is a recorded trial, including its partial state.
            invalid = f"{type(exc).__name__}: {exc}"
            reason = "policy_error"
            break
        finally:
            inference += perf_counter() - tic
        tic = perf_counter()
        obs, _, done, truncated, info = env.step(action)
        simulation += perf_counter() - tic
        if tuple(np.flatnonzero(obs["target_si"])) != target:
            raise RuntimeError("The declared target changed during evaluation")
        event = info["event"]
        counts["intended_exchanges"] += int(event == "exchange")
        counts["unintended_exchanges"] += int(event == "unintended")
        counts["unsuccessful_irradiations"] += int(event in ("miss", "damage", "unstable"))
        counts["protected_violations"] += int(info["protected_attempt"])
        counts["invalid_actions"] += int(event == "invalid")
        encoded = int(action) if env.action_space.contains(action) and not isinstance(action, (bool, np.bool_)) else None
        frames.append(dict(sites=_sites(obs), action=encoded, event=event, exposure=info["exposure"],
                           focus=info["selected_site"], landing=info["actual_site"]))
        if event in ("unstable", "invalid"):
            reason, invalid = event, info["failure"] or "Illegal beam command"
        elif done:
            reason = "complete" if info["success"] else "synthetic_damage"
        elif truncated:
            reason = "exposure_budget" if info["remaining_dose"] == 0 else "action_limit"

    final = frames[-1]["sites"]
    complete = invalid is None and info["success"] and tuple(final) == target
    exposure, actions = info["exposure"], info["steps"]
    final_distance = info["distance"]
    accuracy = 100 * len(set(final).intersection(target)) / len(target)
    return dict(episode_seed=seed, initial=initial, final=final, frames=frames, metrics=dict(
        valid=invalid is None, invalid_reason=invalid, termination=reason, silicon_count=len(target),
        initial_distance=distance, final_distance=final_distance, accuracy_pct=accuracy,
        exact_completion=complete, progress=(distance-final_distance)/distance,
        damage_events=info["damage"], damage_free_completion=complete and info["damage"] == 0,
        exposure=exposure, exposure_budget_pct=100 * exposure/settings.exposure,
        distance_per_exposure=_ratio(distance, exposure) if complete else None,
        actions=actions, distance_per_action=_ratio(distance, actions) if complete else None, **counts,
        inference_s=inference, simulator_s=simulation, episode_s=perf_counter()-started,
        physical_fabrication_s=None,
        difficulty=dict(lattice_sites=4*design.nx*design.ny, protected_sites=len(design.protected),
                        sensitive_sites=len(design.sensitive), initial_accuracy_pct=100*len(set(initial)&set(target))/len(target),
                        minimum_action_fraction=distance/settings.actions, minimum_exposure_fraction=distance/settings.exposure),
    ))


def summarize(episodes):
    rows = [ep["metrics"] for ep in episodes]
    valid = [r for r in rows if r["valid"]]
    n = len(rows)
    summary = dict(episodes=n, valid_episodes=len(valid), invalid_episodes=n-len(valid),
                   completion_rate=sum(r["exact_completion"] for r in rows)/n,
                   damage_free_completion_rate=sum(r["damage_free_completion"] for r in rows)/n)
    for key in ("accuracy_pct", "initial_distance", "final_distance", "progress", "exposure", "actions",
                "damage_events", "distance_per_action", "distance_per_exposure", "inference_s", "simulator_s", "episode_s"):
        values = [r[key] for r in valid if r[key] is not None]
        summary[key] = dict(mean=float(np.mean(values)) if values else None,
                            std=float(np.std(values)) if values else None)
    return summary


def _compare(agent, reference):
    pairs = [(a["metrics"], b["metrics"]) for a, b in zip(agent, reference, strict=True)
             if a["metrics"]["valid"] and b["metrics"]["valid"]]
    result = dict(paired_valid_episodes=len(pairs))
    for key in ("accuracy_pct", "exposure", "actions", "damage_events"):
        if not pairs:
            result[key] = dict(difference=None, improvement_pct=None)
            continue
        first, second = np.mean([(a[key], b[key]) for a, b in pairs], axis=0)
        gain = float(first-second if key == "accuracy_pct" else second-first)
        result[key] = dict(difference=gain, improvement_pct=_ratio(100*gain, float(second)))
    return result


def evaluate(declaration, policy, *, agent_description, training, seed=None, baselines=BASELINES):
    """Run a frozen observation-only policy and any requested reference controllers."""
    if not isinstance(declaration, Declaration) or not callable(policy):
        raise ValueError("Supply a Declaration and an observation-only policy")
    if not isinstance(agent_description, str) or not agent_description.strip() or not isinstance(training, dict):
        raise ValueError("Describe the agent and supply its training configuration")
    training = json.loads(json.dumps(training, allow_nan=False))
    names = tuple(baselines)
    if len(set(names)) != len(names) or not set(names) <= set(BASELINES):
        raise ValueError(f"Choose distinct baselines from {BASELINES}")
    if seed is None:
        seed = secrets.randbits(63)
    if type(seed) is not int or seed < 0:
        raise ValueError("The evaluation seed must be a nonnegative integer")
    fingerprint = declaration.digest
    seeds = [int(s.generate_state(1, dtype=np.uint64)[0])
             for s in np.random.SeedSequence(seed).spawn(declaration.episodes)]
    runs = {name: [] for name in ("participant", *names)}
    with FabricationEnv(declaration.structure, declaration.settings, si_slots=declaration.si_slots) as env:
        sites = list(declaration.structure.target)
        graph = env.lattice.topology[sites][:, sites]
        groups, labels = connected_components(graph, directed=False)
        target_geometry = dict(silicon_count=len(sites), adjacent_si_pairs=graph.nnz // 2,
                               connected_si_groups=groups, largest_si_group=int(np.bincount(labels).max()))
        for i, episode_seed in enumerate(seeds):
            for name, episodes in runs.items():
                controller = policy if name == "participant" else baseline(name, seed=i)
                row = _episode(env, declaration, controller, episode_seed)
                if name != "participant" and row["initial"] != runs["participant"][i]["initial"]:
                    raise RuntimeError("Controllers received different starting configurations")
                episodes.append(row)
    if fingerprint != declaration.digest:
        raise RuntimeError("The declaration changed during evaluation")
    return dict(format="graphene-showcase-v1", package_version=version("fabrication-gym"),
                numpy_version=np.__version__, declaration=declaration.document(), declaration_sha256=fingerprint,
                target_geometry=target_geometry, evaluation_seed=seed, agent_description=agent_description, training=training,
                simulator="fast synthetic site exchanges", timing_model=None,
                exposure_unit="synthetic exposure unit", distance_unit="editable graph hop",
                ordinary_rates=asdict(FABRICATION_RATES if declaration.settings.scenario == "fabrication" else STOCHASTIC),
                sensitive_rates=asdict(SENSITIVE_RATES), baseline_policy_seeds=list(range(len(seeds))), runs=runs,
                summaries={name: summarize(rows) for name, rows in runs.items()},
                comparisons={name: _compare(runs["participant"], runs[name]) for name in names})


def export_showcase(report, directory):
    """Write the machine-readable report and its fully offline animated viewer."""
    from fabrication_gym.visualization.showcase_html import report_html
    directory = Path(directory)
    result = write_json(directory / "showcase.json", report)
    html = directory / "showcase.html"
    html.write_text(report_html(report), encoding="utf-8")
    return result, html
