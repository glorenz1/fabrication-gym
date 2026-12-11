"""Spatial beam scattering and optional controlled single-nucleus recoil experiments."""

import numpy as np
from fabrication_gym.physics.units import FS
from .beam_model import ELECTRON_REST_EV
from .probe import ElasticCollisions, ScanningProbe, unit_axis


def apply_recorded_impulse(engine, atom, dv, axis, model):
    """Apply a real MD momentum update and retain both sides of its energy ledger."""
    axis = unit_axis(axis)
    mass = float(engine.mass_u[atom])
    before = np.asarray(engine.state.momentum)[atom].copy()
    energy = engine.kick(atom, dv)
    after = np.asarray(engine.state.momentum)[atom]
    dp = after - before
    hit = dict(atom=int(atom), time_fs=engine.time_fs, model=model, beam_axis=axis.tolist(),
               mass_u=mass, dv_A_fs=np.asarray(dv).tolist(), energy_eV=energy,
               momentum_before_amu_A_fs=(before / FS).tolist(), momentum_after_amu_A_fs=(after / FS).tolist(),
               transferred_momentum_amu_A_fs=(dp / FS).tolist(), impulse_only_energy_eV=float(dp @ dp / (2 * mass)))
    if model == "screened elastic scattering":
        kinetic = engine.config.beam_keV * 1000
        hit["incident_momentum_eV_c"] = (np.sqrt(kinetic * (kinetic + 2*ELECTRON_REST_EV)) * axis).tolist()
    return hit


def recoil_schedule(engine, carbon, exposure, direction, rng, probe=None, focus=None):
    cfg = engine.config
    axis = unit_axis(direction)
    if cfg.recoil_eV is not None:
        v = axis * np.sqrt(2 * cfg.recoil_eV / engine.mass_u[carbon]) / FS
        return [
            (i * cfg.impact_steps // exposure, carbon, v.copy()) for i in range(exposure)
        ], "controlled recoil"
    probe = probe or ScanningProbe()
    state = engine.snapshot()
    collisions = ElasticCollisions(cfg.beam_keV, axis, engine.mass_u, engine.species, state["velocities"])
    xmin = np.sin(np.deg2rad(probe.min_angle_deg) / 2) ** 2
    sigma = collisions.cross_section(xmin)
    flux, _ = probe.flux(
        state["positions"], state["positions"][carbon] if focus is None else focus, axis, engine.box, np.array(cfg.pbc), sigma
    )
    counts = rng.poisson(flux * probe.dwell_s_per_unit * exposure * sigma)
    events = [
        (int(rng.integers(cfg.impact_steps)), atom, collisions.sample(rng, atom, xmin))
        for atom, n in enumerate(counts)
        for _ in range(n)
    ]
    return sorted(events, key=lambda e: e[0]), "screened elastic scattering"
