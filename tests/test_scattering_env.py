from copy import deepcopy

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from fabrication_gym.physics.dynamics import FS
from fabrication_gym.environments.single_dopant import GrapheneBeamEnv
from fabrication_gym.physics.beam_model import BeamModel, max_recoil_eV, site_fluence_e_A2


@pytest.fixture(scope="module")
def env():
    # Brief trajectories isolate the impulse and keep regression tests fast.
    e = GrapheneBeamEnv(md_steps=2)
    yield e
    e.close()


def test_action_matches_independently_applied_impulses(env):
    env.reset(seed=42)
    action = 7
    atom = env.atom_at_site[env.neighbors[env.si_site, action // 3]]
    mass = env.site_masses[atom]
    kicks = env.beam.sample(deepcopy(env.np_random), 2, mass, 6)
    assert len(kicks) > 0
    changes = []
    for kick in kicks:
        p = np.asarray(env.sim.state.momentum).copy()
        expected = p.copy()
        expected[atom] += mass * FS * kick
        changes.append((expected[atom] @ expected[atom] - p[atom] @ p[atom]) / (2 * mass))
        env.sim.apply_velocity_kick(atom, kick)
        np.testing.assert_allclose(env.sim.state.momentum, expected)
        env.sim.advance_md(env.md_steps)
    expected_positions = env.sim.get_positions()
    env.reset(seed=42)
    obs, _, _, _, info = env.step(action)
    assert env.observation_space.contains(obs)
    assert info["selected_carbon_atom"] == atom and info["requested_fluence_e_A2"] == 2 * env.beam.fluence_per_unit_e_A2
    assert info["applied_hits"] == len(kicks) == info["sampled_hits"]
    np.testing.assert_allclose(info["kinetic_changes_eV"], changes)
    energies = np.asarray(info["recoil_energies_eV"])
    assert np.all((energies >= env.beam.cutoff_eV) & (energies <= max_recoil_eV(60, mass)))
    np.testing.assert_allclose(env.sim.get_positions(), expected_positions, rtol=0, atol=1e-12)


@pytest.mark.parametrize("beam", [BeamModel(fluence_per_unit_e_A2=0), BeamModel(cutoff_eV=20)])
def test_no_resolved_hit_is_thermal_md_only(env, monkeypatch, beam):
    monkeypatch.setattr(env, "beam", beam)
    env.reset(seed=7)
    env.sim.advance_md(env.md_steps)
    expected = env.sim.get_positions()
    env.reset(seed=7)
    _, _, _, _, info = env.step(8)
    assert info["sampled_hits"] == info["applied_hits"] == 0
    assert info["delivered_fluence_e_A2"] == info["requested_fluence_e_A2"]
    assert not info["exchanged"] and not info["damaged"]
    assert info["md_steps"] == env.md_steps
    np.testing.assert_array_equal(env.sim.get_positions(), expected)


def test_geometry_reads_periodic_exchange_and_detachment(env, monkeypatch):
    env.reset(seed=9)
    start = env.si_site
    dest = env.neighbors[start, 0]
    positions = env.sim.get_positions()
    positions[[start, dest]] = positions[[dest, start]]
    positions = (positions + [2.0, -1.0, 0.0]) % env.initial.box
    monkeypatch.setattr(env.sim, "get_positions", lambda: positions)
    resolved, _, detached = env._read_lattice()
    assert resolved and not detached
    assert env.si_site == dest and env.atom_at_site[start] == dest
    positions[dest, 2] += 8.0
    resolved, damaged, detached = env._read_lattice()
    assert not resolved and damaged and detached


def test_gym_and_seed_replay(env):
    check_env(env, skip_render_check=True)


def test_detached_atom_interrupts_multi_hit_exposure(env, monkeypatch):
    beam = BeamModel(beam_keV=200, fluence_per_unit_e_A2=5e8, cutoff_eV=40)
    monkeypatch.setattr(env, "beam", beam)
    monkeypatch.setattr(env, "md_steps", 160)
    env.reset(seed=42)
    # Aim at site 38, with two units of fluence, on the seeded relaxed sheet.
    slot, = np.flatnonzero(env.neighbors[env.si_site] == 38)
    obs, reward, terminated, truncated, info = env.step(3 * slot + 1)
    assert info["sampled_hits"] > info["applied_hits"] == 1
    assert 0 < info["delivered_fluence_e_A2"] < info["requested_fluence_e_A2"]
    assert info["damaged"] and info["detached"] and not info["exchanged"]
    assert not info["lattice_resolved"] and not info["reached_target"]
    assert terminated and not truncated and env.observation_space.contains(obs)
    assert reward == -2 * env.weights.exposure - env.weights.damage


def test_measured_dose_conversion():
    # One electron over a two-Å² area, with half the beam landing on that site.
    assert site_fluence_e_A2(1.602176634e-7, 1, 0.5, 2) == pytest.approx(0.25)
    assert BeamModel().fluence_per_unit_e_A2 == pytest.approx(site_fluence_e_A2())
    assert site_fluence_e_A2(dwell_s=0.1) == 2 * site_fluence_e_A2(dwell_s=0.05)
    with pytest.raises(ValueError):
        site_fluence_e_A2(target_fraction=1.1)
