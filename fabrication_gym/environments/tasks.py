"""Versioned participant configurations on the registered AtomicFabricationEnv."""
from .compact_tasks import COMPACT_PROFILES
from fabrication_gym.evaluation.provenance import HYBRID_THREE, HYBRID_MULTI, RATE_MODES
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files
import json
import gymnasium as gym
import numpy as np
from scipy.optimize import linear_sum_assignment
from .actions import CompactBeamActions
from fabrication_gym.physics.atomic_motion import MotionConfig
from .goals import FabricationGoal
from .research_config import FabricationConfig, Specimen
from fabrication_gym.simulation.training_transitions import FABRICATION_RATES, STOCHASTIC

PROFILES = ("single_si_exchange_v1", "single_si_navigation_v1", "multi_si_fabrication_v1")
V2_PROFILES = ("single_si_navigation_v2", "two_si_fabrication_v2", "three_si_fabrication_v2")
PHYSICS_PROFILES = ("single_si_physical_exchange_v1", "single_si_physical_navigation_v1", "single_si_relative_beam_v1")
HYBRID_PROFILES = ("hybrid_single_si_exchange_v1", "hybrid_single_si_navigation_v1", HYBRID_MULTI)
FABRICATION_PROFILES = ("hybrid_single_si_exchange_v2", "hybrid_single_si_navigation_v2",
                        "hybrid_two_si_fabrication_v2", HYBRID_THREE)


@lru_cache(maxsize=1)
def _hybrid_layouts():
    return json.loads(files("fabrication_gym.data").joinpath("hybrid_task_sets.json").read_text())


GUIDED_PRESET = "local_plane_v1"


@dataclass(frozen=True)
class TaskCase:
    initial: tuple
    target: tuple
    protected: tuple = ()


@dataclass(frozen=True)
class BenchmarkCase(TaskCase):
    sensitive: tuple = ()
    scenario: str = "fabrication"
    exposure_budget: int = 0
    episode_steps: int = 0
    witness: tuple = ()


@lru_cache(maxsize=1)
def _v2_layouts():
    return json.loads(files("fabrication_gym.data").joinpath("task_sets_v2.json").read_text())


def variant_count(task, split):
    if task in COMPACT_PROFILES[:3] and split in ("train","validation","held_out"):
        from .compact_tasks import layouts
        return len(layouts()[task][split])
    if task in FABRICATION_PROFILES and split in ("train", "validation", "held_out"):
        return len(_hybrid_layouts()[task][split])
    if task in V2_PROFILES and split in ("train", "validation", "held_out"):
        return len(_v2_layouts()[task][split])
    if task in PROFILES + PHYSICS_PROFILES + HYBRID_PROFILES and split in ("train", "held_out"):
        return 3
    raise ValueError(f"Unknown task or split: {task}, {split}")


# First three cases per task are for development, last three for held-out evaluation.
_CASES = {
    PROFILES[0]: tuple(TaskCase((s,), (t,)) for s,t in ((5,4),(12,13),(33,22),(24,23),(10,21),(36,47))),
    PROFILES[1]: tuple(TaskCase((s,), (t,)) for s,t in ((5,16),(12,15),(33,10),(24,11),(10,19),(36,23))),
    PROFILES[2]: (
        TaskCase((5,24),(4,23),(6,25)), TaskCase((12,27,42),(11,26,41),(13,40)),
        TaskCase((10,31,44),(9,30,43),(21,45)), TaskCase((7,33),(8,32),(6,22)),
        TaskCase((14,27,42),(13,28,43),(15,41)), TaskCase((12,24,37),(11,25,38),(13,26))),
}


def task_case(task, split, variant):
    count = variant_count(task, split)
    if type(variant) is not int or not 0 <= variant < count:
        raise ValueError(f"Choose an integer variant from 0 through {count-1}")
    if task in COMPACT_PROFILES[:3] or task in FABRICATION_PROFILES:
        from .compact_tasks import layouts
        dataset = layouts() if task in COMPACT_PROFILES else _hybrid_layouts()
        row = dataset[task][split][variant]
        return BenchmarkCase(tuple(row["initial"]),tuple(row["target"]),tuple(row["protected"]),
                             exposure_budget=row["exposure_budget"],episode_steps=row["episode_steps"],
                             witness=tuple(map(tuple,row["witness"])))
    if task in V2_PROFILES:
        row = _v2_layouts()[task][split][variant]
        return BenchmarkCase(tuple(row["initial"]), tuple(row["target"]), tuple(row["protected"]),
                             tuple(row["sensitive"]), row["scenario"], row["exposure_budget"],
                             row["episode_steps"], tuple(map(tuple, row["witness"])))
    if task == HYBRID_MULTI:
        layouts = (((5,60),(4,43)), ((12,51),(11,50)), ((19,76),(18,75)),
                   ((24,65),(7,50)), ((32,87),(31,88)), ((35,91),(34,12)))
        return TaskCase(*layouts[variant + 3 * (split == "held_out")])
    if task in HYBRID_PROFILES:
        task = PHYSICS_PROFILES[HYBRID_PROFILES.index(task)]
    if task in PHYSICS_PROFILES:
        task = PROFILES[0 if task == PHYSICS_PROFILES[0] else 1]
    return _CASES[task][variant + 3 * (split == "held_out")]


def make_hackathon_env(task="multi_si_fabrication_v1", *, split="train", variant=0,
                       observation="compact", record=False, guided_preset=None, synthetic_damage=None,
                       optimized=None, background_damage=None, relative_beam=None, interaction_scenario="nominal",
                       initial_sites=None, target_sites=None, protected_sites=(), cell=None,
                       exposure_budget=None, episode_steps=None, damage_limit=None):
    if task in COMPACT_PROFILES:
        from .compact_tasks import configuration, custom_layout, layouts, verify_witness
        if observation not in ("compact","full") or guided_preset is not None or synthetic_damage is not None:
            raise ValueError("Compact profiles support compact/full observations and stochastic beam actions")
        custom = task == COMPACT_PROFILES[-1]
        if custom:
            if split != "train" or variant != 0:
                raise ValueError("Custom layouts do not use predefined splits or variants")
            row = custom_layout(initial_sites,target_sites,protected_sites,cell if cell is not None else (4,3),
                                160 if exposure_budget is None else exposure_budget,80 if episode_steps is None else episode_steps)
        else:
            if any(x is not None for x in (initial_sites,target_sites,cell,exposure_budget,episode_steps,damage_limit)) or protected_sites:
                raise ValueError("Use custom_si_structure_v1 to change a published layout")
            task_case(task,split,variant)
            row = layouts()[task][split][variant]
        cfg=configuration(task,row,interaction_scenario,observation,record,optimized,background_damage,relative_beam,
                          1 if damage_limit is None else damage_limit)
        goal=FabricationGoal(name=task,si_sites=tuple(row["target"]),protected_sites=tuple(row["protected"]))
        if custom:
            verify_witness(cfg,goal,row["witness"])
        env=gym.make("fabrication_gym/AtomicFabrication-v0",config=cfg,goals=goal)
        return env if relative_beam is not None else CompactBeamActions(env,si_slots=len(row["initial"]),angle_index=0)
    if interaction_scenario!="nominal" or protected_sites or any(x is not None for x in (initial_sites,target_sites,cell,exposure_budget,episode_steps,damage_limit)):
        raise ValueError("Interacting Si layout options require a compact fabrication profile")
    case = task_case(task, split, variant)
    if observation not in ("compact","full"):
        raise ValueError("Choose compact or full")
    v2 = task in V2_PROFILES
    synthetic_task = task == PROFILES[2] or v2
    if guided_preset is not None and (task != PROFILES[2] or guided_preset != GUIDED_PRESET):
        raise ValueError("local_plane_v1 is an optional multi-Si evaluation preset")
    if synthetic_damage is not None and (not synthetic_task or guided_preset):
        raise ValueError("Synthetic damage settings apply only to the fast synthetic profile")
    common = dict(specimen=Specimen(si_sites=case.initial), task_profile=task,
                  observation="compact" if observation == "compact" else "participant_full",
                  reward_profile="hackathon_v1", goal_capacity=1, record=record, site_registration="lattice")
    if (optimized or background_damage or relative_beam) and task not in HYBRID_PROFILES + FABRICATION_PROFILES:
        raise ValueError("Hybrid implementation options require a hybrid profile")
    if task in FABRICATION_PROFILES + HYBRID_PROFILES:
        if task == HYBRID_MULTI:
            common["specimen"] = Specimen(nx=6, ny=4, si_sites=case.initial)
        expanded = task in FABRICATION_PROFILES
        if expanded:
            row = _hybrid_layouts()[task][split][variant]
            common["specimen"] = Specimen(nx=row["nx"], ny=row["ny"], si_sites=case.initial)
        fast_kernel = expanded if optimized is None else optimized
        mode = {2: HYBRID_MULTI, 3: HYBRID_THREE}.get(len(case.initial), "hybrid_beam_v1")
        budget = case.exposure_budget if expanded else (60 if task == HYBRID_PROFILES[0] else 120)
        config = FabricationConfig.literature(mode=mode, episode_steps=60, exposure_budget=budget,
                          motion=MotionConfig(minimizer="compact_v1" if fast_kernel else "reference"),
                          background_damage=background_damage,relative_beam=relative_beam,**common)
    elif task in PHYSICS_PROFILES:
        from .research_config import RelativeBeam
        relative = task == PHYSICS_PROFILES[2]
        config = FabricationConfig.literature(relative_beam=RelativeBeam(1.5,(0.1,10.)) if relative else None,
                                              exposure_budget=60 if task == PHYSICS_PROFILES[0] else 120,
                                              episode_steps=60, **common)
    elif synthetic_task:
        rates = STOCHASTIC if v2 and case.scenario == "stochastic" else FABRICATION_RATES
        if synthetic_damage is not None:
            rates = replace(rates, damage=tuple(synthetic_damage))
        config = FabricationConfig(mode="fast" if guided_preset is None else "guided_motion",
                                   motion=MotionConfig(guide_reference="local_plane") if guided_preset else MotionConfig(),
                                   episode_steps=case.episode_steps if v2 else 12,
                                   exposure_budget=case.exposure_budget if v2 else 18,
                                   sensitive_sites=case.sensitive if v2 else (),
                                   observe_synthetic_rates=v2 and guided_preset is None,
                                   damage_limit=1, rates=rates, **common)
    else:
        short = task == PROFILES[0]
        config = FabricationConfig.putting_dune(dune_rate_provider="distance_formula_v1", dose_levels=(1,2,3),
                                                exposure_budget=6 if short else 15,
                                                episode_steps=5 if short else 12, **common)
    goal = FabricationGoal(name=task, si_sites=case.target, protected_sites=case.protected)
    env = gym.make("fabrication_gym/AtomicFabrication-v0", config=config, goals=goal)
    if task == PHYSICS_PROFILES[2] or relative_beam is not None:
        return env
    slots = len(case.initial) if v2 or task in FABRICATION_PROFILES or task == HYBRID_MULTI else (3 if synthetic_task else 1)
    return CompactBeamActions(env, si_slots=slots, angle_index=0)


def choose_action(env, controller, rng):
    """Public-state baselines. The dose heuristic scores expected first hops per unit cost."""
    from fabrication_gym.simulation.putting_dune_adapter import neighborhood, map_rates
    base = env.unwrapped
    if base.mode in RATE_MODES and controller == "dose_aware":
        from fabrication_gym.simulation.literature_backend import dose_aware_action
        return dose_aware_action(env)
    legal = np.flatnonzero(env.legal_action_mask())
    if not len(legal):
        raise ValueError("No structurally legal actions")
    if controller == "random":
        return int(rng.choice(legal))
    if controller not in ("greedy", "dose_aware"):
        raise ValueError("Choose random, greedy or dose_aware")
    ids = np.flatnonzero(base.species == 14)
    sites = base.structure.site[ids]
    goals = base.goals
    def distance(s):
        costs = [base.graph_hops[np.ix_(s, g.si_sites)] for g in goals]
        return min(m[linear_sum_assignment(m)].sum() for m in costs)
    baseline = distance(sites)
    table = env._commands()
    alternatives = {}
    for idx in legal:
        atom, dest, _, _ = table[idx]
        key = (atom, dest)
        if key not in alternatives:
            after = sites.copy()
            after[ids == atom] = dest
            alternatives[key] = baseline - distance(after)
    scores = []
    for idx in legal:
        atom, dest, level, _ = table[idx]
        dose = base.config.dose_levels[level]
        gain = alternatives[atom,dest]
        if controller == "greedy":
            score = (gain, -dose)
        elif base.mode == "putting_dune":
            carbon = np.flatnonzero(base.structure.site == dest)[0]
            ring, n, x = neighborhood(base, atom, base.md["unwrapped"][carbon])
            rates = map_rates("simple", n, x)
            probability = -np.expm1(-rates.sum()*dose*base.config.probe.dwell_s_per_unit) * rates / rates.sum()
            progress = sum(p*alternatives.get((atom, base.structure.site[b]), 0) for p,b in zip(probability,ring))
            score = (progress / dose, gain)
        else:
            law = base.config.rates
            other = [v for (a,b),v in alternatives.items() if a == atom and b != dest]
            progress = law.exchange[level] * gain + law.unintended[level] * (np.mean(other) if other else 0)
            cost = dose + .7 + 22*law.damage[level] + 2*law.unintended[level]
            score = (progress/cost, gain)
        scores.append((*score, -int(idx)))
    return -max(scores)[-1]
