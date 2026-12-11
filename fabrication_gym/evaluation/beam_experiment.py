"""Repeated, independent single-exposure trials using the canonical impact environment."""
from dataclasses import asdict, dataclass, replace
from math import sqrt
from statistics import NormalDist

import numpy as np

from fabrication_gym.physics.beam_model import ELEMENTARY_CHARGE_C
from fabrication_gym.environments.atomistic import AtomicFabricationEnv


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


def pair_exposure(info, pair):
    """One outcome per exposure, including zero-hit dwells and incomplete verification."""
    if info["event"] == "invalid":
        raise ValueError(info["failure"])
    r = info["action_receipt"]
    complete = bool(r["numerically_stable"] and r["persistent_structural_damage"] is not None)
    exchange = None
    if complete and r["topology_valid"]:
        exchange = list(pair) in info["changes"]["exchanges"]
    dwell = r["exposure"]["physical_beam_on_s"]
    return dict(exchange=exchange, persistent_damage=r["persistent_structural_damage"] if complete else None,
                endpoint_damage=r["structural_damage"], topology_valid=r["topology_valid"],
                numerically_stable=r["numerically_stable"], hold_samples=r["hold_samples"],
                failure=info["failure"], event=info["event"], pair_ids=list(pair),
                struck_atom_ids=r["struck_atom_ids"], recoils=r["recoils"],
                focus_lab_A=r["command"]["focus_lab_A"], dwell_s=dwell,
                requested_dwell_s=r["command"]["requested_dwell_s"],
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


def run_beam_scan(config, settings, *, realizations, seed, pair, goals=None):
    """Reset for *each* draw. Reuse realization seeds between settings for paired comparisons."""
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
                env.reset(seed=trial_seed)
                select_pair(env, *pair)
                _, _, _, _, info = env.step(action)
                trials.append(dict(seed=trial_seed, **pair_exposure(info, pair)))
        points.append(dict(setting=asdict(setting), beam_keV=cfg.motion.beam_keV,
                           current_pA=cfg.probe.current_pA, fwhm_A=cfg.probe.fwhm_A,
                           trials=trials, exchange=probability_summary([t["exchange"] for t in trials]),
                           damage=probability_summary([t["persistent_damage"] for t in trials])))
    return points
