import numpy as np
import pytest
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env

from fabrication_gym.physics.geometry import Configuration
from fabrication_gym.physics.dynamics import FS, Simulation
from fabrication_gym.physics.potentials import Tersoff
from fabrication_gym.environments.fabrication_3d import Fabrication3DEnv
from fabrication_gym.physics.beam_model import BeamModel
from fabrication_gym.visualization.trajectory import write_extxyz


def test_rotation_preserves_recoil_energy_and_beam_parallel_impulse():
    beam = BeamModel(fluence_per_unit_e_A2=1e8)
    normal = beam.sample(np.random.default_rng(3), 1, 12., 6)
    assert len(normal) > 10
    for axis in ([1., 0., 0.], [0., 0., -1.], [1., 2., 3.]):
        tilted = beam.sample(np.random.default_rng(3), 1, 12., 6, axis)
        np.testing.assert_allclose(np.linalg.norm(normal, axis=1), np.linalg.norm(tilted, axis=1))
        np.testing.assert_allclose(tilted @ (axis / np.linalg.norm(axis)), normal[:, 2])
    with pytest.raises(ValueError):
        beam.sample(np.random.default_rng(3), 1, 12., 6, (0, 0, 0))


def test_open_z_removes_image_force_and_allows_escape():
    z = np.array([6, 6])
    box = np.array([10., 10., 10.])
    pos = np.array([[5., 5., .75], [5., 5., 9.25]])
    periodic_energy, _ = Tersoff(z, box).checked(pos)
    sim = Simulation(ensemble="nve", pbc=(True, True, False))
    v = np.array([[0., 0., 0.], [0., 0., .1]])
    initial = sim.reset(0, Configuration(pos, z, box), velocities=v)
    assert initial["potential_eV"] == 0 and periodic_energy < 0
    np.testing.assert_array_equal(initial["forces"], 0)
    final = sim.advance_md(20)
    assert final["positions"][1, 2] == pytest.approx(10.25)


@pytest.fixture(scope="module")
def env():
    # The two carbon sites have the same x/y and different z. IDs and goals must survive projection.
    cell = Configuration(np.array([[4., 4., 3.], [4., 4., 5.], [5.4, 4., 3.]]),
                         np.array([6, 14, 6]), np.full(3, 12.))
    return Fabrication3DEnv(cell, {0: [4., 4., 5.], 2: [5.4, 4., 4.]},
                            directions=[(0, 0, 1), (1, 0, 0)], md_steps=7, trajectory_stride=3,
                            max_steps=2, beam=BeamModel(fluence_per_unit_e_A2=4e6))


def test_3d_step_observation_trajectory_and_export(env, tmp_path):
    check_env(env, skip_render_check=True)
    obs, start = env.reset(seed=42)
    np.testing.assert_allclose(start["goal_distances_A"], [2., 1.])
    atom = 0
    after, reward, term, trunc, info = env.step([atom, 1, 1])
    assert env.observation_space.contains(after)
    assert reward == pytest.approx(sum(info["reward_terms"].values()))
    assert info["reward_terms"]["progress"] == pytest.approx(np.mean(start["goal_distances_A"]) - np.mean(info["goal_distances_A"]))
    assert info["reward_terms"]["exposure"] < 0
    assert info["applied_hits"] > 0
    trace = env.last_trajectory
    np.testing.assert_array_equal(trace[0]["positions_A"], obs["positions_A"])
    np.testing.assert_allclose(trace[-1]["positions_A"], after["positions_A"])
    assert trace[-1]["time_fs"] == info["md_time_fs"]
    assert trace[-1]["experiment_time_s"] == pytest.approx(info["dwell_s"])
    assert info["skipped_idle_s"] > 0
    k = next(i for i, f in enumerate(trace) if f["phase"] == "kick")
    atom = trace[k]["hit_atom"]
    dv = trace[k]["velocities_A_fs"] - trace[k-1]["velocities_A_fs"]
    assert dv[atom, 0] > 0
    np.testing.assert_array_equal(np.delete(dv, atom, axis=0), 0)
    assert info["recoil_energies_eV"][0] == pytest.approx(0.5 * env.mass_u[atom] * FS**2 * np.dot(dv[atom], dv[atom]))
    path = tmp_path / "trajectory.extxyz"
    write_extxyz(path, env)
    lines = path.read_text().splitlines()
    assert len(lines) == len(trace) * 5
    assert 'pbc="T T F"' in lines[1] and 'phase=kick' in lines[5*k+1]
    assert 'dynamics=impact_driven' in lines[5*k+1] and 'dynamics=initial' in lines[1]
    final_xyz = [list(map(float, line.split()[2:5])) for line in lines[-3:]]
    np.testing.assert_allclose(final_xyz, after["positions_A"])
    assert not term and not trunc
    _, _, _, truncated, _ = env.step([1, 0, 0])
    assert truncated
    with pytest.raises(ResetNeeded):
        env.step([0, 0, 0])
    env.reset(seed=42)
    assert not env.last_trajectory


def test_recording_does_not_change_dynamics(env, monkeypatch):
    env.reset(seed=42)
    recorded, *_ = env.step([0, 0, 1])
    monkeypatch.setattr(env, "trajectory_stride", None)
    env.reset(seed=42)
    plain, *_ = env.step([0, 0, 1])
    np.testing.assert_allclose(plain["positions_A"], recorded["positions_A"], atol=1e-12)
    assert not env.last_trajectory
