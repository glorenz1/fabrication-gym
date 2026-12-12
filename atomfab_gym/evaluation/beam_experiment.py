"""Repeated, independent single-exposure trials using the canonical impact environment."""
from dataclasses import asdict, dataclass, replace
from math import sqrt
from statistics import NormalDist

import numpy as np

from atomfab_gym.physics.beam_model import ELEMENTARY_CHARGE_C


@dataclass(frozen=True)
class BeamSetting:
    """One scan point. Unspecified instrument settings inherit the experiment configuration."""
    offset_A: tuple
    dwell_s: float
    beam_keV: float | None = None
    current_pA: float | None = None
    fwhm_A: float | None = None

    def __post_init__(self):
        offset = np.asarray(self.offset_A, dtype=float)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("Supply a finite (x, y) beam offset in Å")
        object.__setattr__(self, "offset_A", tuple(map(float, offset)))

    def configure(self, config):
        if config.relative_beam is None:
            raise ValueError("Select the relative beam interface for an impact scan")
        motion = config.motion if self.beam_keV is None else replace(config.motion, beam_keV=self.beam_keV)
        probe = replace(config.probe, **{k: getattr(self, k) for k in ("current_pA", "fwhm_A")
                                        if getattr(self, k) is not None})
        return replace(config, motion=motion, probe=probe, record=False)

    def action(self, atom_id):
        return dict(atom_id=atom_id, offset_A=np.asarray(self.offset_A, dtype=float),
                    dwell_s=np.asarray(self.dwell_s, dtype=float))


def select_pair(env, si_atom=None, carbon_atom=None):
    """Select a bonded Si–C pair by persistent nuclear ID in the reset specimen."""
    silicon = np.flatnonzero(env.species == 14)
    if not len(silicon):
        raise ValueError("A Si–C exchange study needs a silicon dopant")
    if si_atom is None:
        si_atom = int(silicon[0])
    if si_atom not in silicon:
        raise ValueError("Selected silicon ID does not identify a Si nucleus")
    carbons = np.flatnonzero(env.structure.graph[si_atom] & (env.species == 6))
    if not len(carbons):
        raise ValueError("Selected Si has no bonded carbon neighbors")
    if carbon_atom is None:
        carbon_atom = int(carbons[0])
    if carbon_atom not in carbons:
        raise ValueError(f"Choose a bonded carbon atom from {carbons.tolist()}")
    return int(si_atom), int(carbon_atom)


def prepare_impact(config, *, seed, goals=None):
    """Freeze a reset impact specimen, including thermal velocities, for repeated irradiation.

    Use the returned config with different reset seeds to vary scattering alone.
    Prepared coordinates have already undergone any requested minimization.
    """
    from atomfab_gym.environments.atomistic import AtomicFabricationEnv

    if config.mode != "impact_motion":
        raise ValueError("Preparing an impact specimen requires impact_motion")
    with AtomicFabricationEnv(config, goals) as env:
        env.reset(seed=seed)
        specimen = replace(config.specimen, si_sites=env.initial_si, random_si_count=None,
                           coordinates=tuple(map(tuple, env.initial["unwrapped"])),
                           velocities=tuple(map(tuple, env.initial["velocities"])), relax=False)
    return replace(config, specimen=specimen)


def pair_exposure(info, pair, *, initial_info=None):
    """Describe one dwell. Pass reset info for progress on a single Si-site goal.

    Exchange requires intact topology. Damage has its own hold criterion and
    may remain classifiable when the site assignment is lost. A prescribed
    impulse has no physical dwell or incident electron count.
    """
    if info["event"] == "invalid":
        raise ValueError(info["failure"])
    r = info["action_receipt"]
    types = set(r["structural_types"])
    unstable = info["event"] == "unstable" or not r["numerically_stable"]
    complete = not unstable and r["persistent_structural_damage"] is not None
    status = "unstable" if unstable else "unresolved"
    exchange = unintended = unchanged = progress = None
    if complete and r["topology_valid"] and "unverified_reciprocal_swap" not in types:
        status = "classified"
        exchanges = info["changes"]["exchanges"]
        exchange = list(pair) in exchanges
        unintended = any(other != list(pair) for other in exchanges)
        unchanged = types <= {"no_structural_change", "reversible_displacement"}
        if initial_info is not None:
            progress = initial_info["goal_metrics"][0]["hops"] - info["goal_metrics"][0]["hops"]
    dwell = r["exposure"]["physical_beam_on_s"]
    return dict(status=status, structural_types=list(r["structural_types"]),
                model=r["model"], exchange=exchange, unintended=unintended, unchanged=unchanged,
                progress=progress, toward=None if progress is None else progress > 0,
                persistent_damage=r["persistent_structural_damage"] if complete else None,
                endpoint_damage=r["structural_damage"], topology_valid=r["topology_valid"],
                numerically_stable=r["numerically_stable"], hold_samples=r["hold_samples"],
                failure=info["failure"], event=info["event"], pair_ids=list(pair),
                struck_atom_ids=r["struck_atom_ids"], recoils=r["recoils"],
                focus_lab_A=r["command"]["focus_lab_A"], dwell_s=dwell,
                requested_dwell_s=r["command"].get("requested_dwell_s"),
                incident_electrons=(None if dwell is None else
                                    r["nominal_current_pA"] * 1e-12 * dwell / ELEMENTARY_CHARGE_C),
                md_time_fs=r["md_end_fs"] - r["md_start_fs"])


def probability_summary(values):
    """Pointwise 95% Wilson interval on classified trials; report incomplete coverage."""
    classified = [v for v in values if v is not None]
    n, k, total = len(classified), sum(classified), len(values)
    lo = hi = rate = None
    if n:
        rate = k / n
        z = NormalDist().inv_cdf(.975)
        scale = 1 + z*z/n
        center = (rate + z*z/(2*n)) / scale
        radius = z * sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / scale
        lo = 0. if k == 0 else center - radius
        hi = 1. if k == n else center + radius
    return dict(events=k, classified=n, total=total, unknown=total-n, probability=rate,
                wilson95=[lo, hi], sample_bounds=[k/total, (k+total-n)/total] if total else [None, None])


def _estimate(values):
    sample = [x for x in values if x is not None]
    n = len(sample)
    return dict(classified=n, mean=float(np.mean(sample)) if n else None,
                se=float(np.std(sample, ddof=1)/sqrt(n)) if n > 1 else None)


def run_beam_scan(config, settings, *, realizations, seed, pair, goals=None):
    """Reset for each draw, pairing seeds across settings. Use prepare_impact to fix the start.

    Each point reports pointwise Wilson intervals and means with sample standard errors.
    Progress (initial minus final hops) requires one Si-site goal. Illegal commands
    are recorded as unsupported and excluded from all estimates.
    """
    from atomfab_gym.environments.atomistic import AtomicFabricationEnv

    if config.mode != "impact_motion" or config.observation == "image":
        raise ValueError("Beam scans need impact_motion with structural observations")
    if type(realizations) is not int or realizations < 1:
        raise ValueError("Choose a positive integer number of stochastic realizations")
    if config.motion.hold_steps < 2:
        raise ValueError("At least two force-off hold steps are required to classify persistent damage")
    seeds = [int(child.generate_state(1)[0]) for child in np.random.SeedSequence(seed).spawn(realizations)]
    points = []
    for setting in settings:
        trials = []
        cfg = setting.configure(config)
        with AtomicFabricationEnv(cfg, goals) as env:
            action = setting.action(pair[1])
            for trial_seed in seeds:
                _, start = env.reset(seed=trial_seed)
                select_pair(env, *pair)
                if not env.is_relative_beam_action_legal(action):
                    trials.append(dict(seed=trial_seed, status="unsupported", event="invalid",
                                       structural_types=[], model=None,
                                       pair_ids=list(pair), requested_dwell_s=setting.dwell_s,
                                       failure="Illegal relative beam command", recoils=[], exchange=None,
                                       persistent_damage=None, unintended=None, unchanged=None, toward=None,
                                       progress=None, incident_electrons=None, dwell_s=None))
                    continue
                _, _, _, _, info = env.step(action)
                site_goal = len(env.goals) == 1 and env.goals[0].si_sites is not None
                outcome = pair_exposure(info, pair, initial_info=start if site_goal else None)
                trials.append(dict(seed=trial_seed, **outcome))
        metrics = {k: probability_summary([t[k] for t in trials])
                   for k in ("exchange", "unintended", "unchanged", "toward", "persistent_damage")}
        metrics["damage"] = metrics.pop("persistent_damage")
        for key in ("progress", "dwell_s", "incident_electrons"):
            metrics[key] = _estimate([t[key] for t in trials])
        points.append(dict(setting=asdict(setting), pair_ids=list(pair), beam_keV=cfg.motion.beam_keV,
                           current_pA=cfg.probe.current_pA, fwhm_A=cfg.probe.fwhm_A,
                           trials=trials, **metrics))
    return points
