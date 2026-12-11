import json
import gymnasium as gym
import numpy as np
import pytest
from ase.io import read
from gymnasium.utils.env_checker import check_env
from fabrication_gym.physics.units import FS
from fabrication_gym.physics.atomic_motion import AtomicMotion, MotionConfig
from fabrication_gym.environments.continuous_control import ContinuousControlEnv, ControlConfig
from fabrication_gym.evaluation.control_trajectory import save_control_episode
from fabrication_gym.environments.lattice import Lattice


def feedback(env):
    """Cartesian proportional-derivative feedback with physical-force compensation."""
    s = env.state
    eligible = np.array(env.target.active)
    i = eligible[np.argmax(np.linalg.norm(s["error"][eligible], axis=1))]
    atom = env.pair[i]
    force = (
        env.engine.mass_u[atom] * FS**2 * (0.007 * s["error"][i] - 0.13 * s["md"]["velocities"][atom])
        - 2 * s["md"]["forces"][atom]
    )
    norm = np.linalg.norm(force)
    return np.r_[
        (-1 if i == 0 else 1), force / max(norm, 1e-12), 2 * min(norm / env.config.max_force, 1) - 1, 1.0
    ].astype(np.float32)


def test_public_gym_schema_seed_and_controls():
    e = gym.make("fabrication_gym/ContinuousControl-v0").unwrapped
    check_env(e, skip_render_check=True)
    obs, _ = e.reset(seed=941, options={"task": "steering_3d"})
    assert e.observation_space.contains(obs)
    atoms = e.engine.species.copy()
    target = e.target
    a = np.array([-0.8, 0.6, -0.8, 0, 0.0, 1.0], np.float32)
    selected, vector, ticks = e.decode(a)
    assert selected == 0 and ticks == max(e.config.durations)
    np.testing.assert_allclose(vector, [4.8, -6.4, 0.0], atol=1e-6)
    assert e.decode([1, 0, 1, 0, -1, -1])[0] == e.pair[1]
    with pytest.raises(ValueError):
        e.step([0, np.nan, 0, 0, 0, 0])
    assert e.steps == 0
    result = e.step(a)
    e.reset(seed=941, options={"task": "steering_3d"})
    assert target == e.target
    other = e.step(a)
    np.testing.assert_array_equal(result[0], other[0])
    assert result[1:] == other[1:]
    np.testing.assert_array_equal(atoms, e.engine.species)


def test_external_force_impulse_work_and_switch_off():
    lattice = Lattice()
    atoms = np.full(len(lattice.ids), 6)
    e = AtomicMotion(lattice.positions, atoms, lattice.box, MotionConfig(dt_fs=0.25, stride=1))
    force = np.zeros_like(lattice.positions)
    force[2] = [1.5, -2.0, 0.75]
    first = e.snapshot()
    series = e.advance(20, external_force=force)
    end = series[-1]
    total_momentum = (end["velocities"] * e.mass_u[:, None]).sum(axis=0) * FS**2
    np.testing.assert_allclose(total_momentum, force[2] * 5, atol=1e-8)
    work = force[2] @ (end["unwrapped"][2] - first["unwrapped"][2])
    delta = end["kinetic_eV"] + end["potential_eV"] - first["potential_eV"]
    # Velocity Verlet has a finite step-size error in work-energy balance.
    # Compare the same 5 fs experiment at half the timestep, retaining the
    # original absolute energy bound as well as testing second-order convergence.
    fine = AtomicMotion(lattice.positions, atoms, lattice.box, MotionConfig(dt_fs=0.125, stride=1))
    fine_end = fine.advance(40, external_force=force)[-1]
    fine_work = force[2] @ (fine_end["unwrapped"][2] - first["unwrapped"][2])
    fine_delta = fine_end["kinetic_eV"] + fine_end["potential_eV"] - first["potential_eV"]
    assert fine_delta == pytest.approx(fine_work, abs=1e-5) and work > 0
    assert abs(delta - work) / abs(fine_delta - fine_work) == pytest.approx(4.0, rel=0.015)
    _, physical = e.model.checked(end["unwrapped"])
    np.testing.assert_allclose(end["forces"], physical, atol=1e-8)
    assert all(not np.any(f["guiding_forces"]) for f in series)
    e.advance(8)
    np.testing.assert_allclose(np.asarray(e.state.force), e.physical_force, atol=1e-12)


def test_actual_hold_and_zero_force_and_unsafe_samples():
    e = ContinuousControlEnv(record=True, config=ControlConfig(budget=1))
    e.reset(seed=3)
    _, reward, terminated, truncated, info = e.step([-1, 0, 0, 1, -1, 0])
    assert not terminated and truncated and not e.success and reward < 0
    assert e.frames[-1]["time_fs"] == 16 and all(not np.any(f["control_forces"]) for f in e.frames)
    assert e._danger(e.frames) == ("", None)
    frames = [dict(f, unwrapped=f["unwrapped"].copy()) for f in e.frames]
    frames[2]["unwrapped"][1] = frames[2]["unwrapped"][0]
    assert e._danger(frames) == ("collision", frames[2]["time_fs"])
    with pytest.raises(gym.error.ResetNeeded):
        e.step(np.zeros(6))
    e.reset(seed=5, options={"task": "exchange"})
    assert e.target.active == (0, 1) and e.state["bad_bonds"] > 0 and not e.verified(e.state)
    assert e.expected_sites[e.pair[0]] == e.original[e.pair[1]]


def test_geometry_cannot_be_satisfied_by_translating_entire_sheet():
    e = ContinuousControlEnv()
    e.reset(seed=4)
    old = e.state
    frame = dict(old["md"], unwrapped=old["md"]["unwrapped"] + [0.17, -0.11, 0.33])
    other = e.measure(frame)
    np.testing.assert_allclose(other["error"], old["error"], atol=1e-13)
    assert not e.verified(other)
    with pytest.raises(ValueError, match="Bond constraint"):
        e.reset(seed=4, options={"forbidden_bonds": [(0, int(e.pair[1]))]})
    with pytest.raises(ValueError, match="components"):
        e.reset(seed=4, options={"offset": 0.3})


def test_no_success_for_a_transient_crossing(monkeypatch):
    env = ContinuousControlEnv()
    env.reset(seed=5)
    times = []

    def fleeting(s):
        times.append(s["md"]["time_fs"])
        return len(times) < 3

    monkeypatch.setattr(env, "verified", fleeting)
    _, _, term, _, info = env.step(feedback(env))
    assert len(times) == 3 and np.all(np.diff(times) > 0)
    assert not term and not info["success"] and info["reward_terms"]["completion"] == 0


def test_trajectory_export_and_control_cones(tmp_path):
    env = ContinuousControlEnv(record=True)
    env.reset(seed=13, options={"task": "steering_3d", "offset": [0.13, -0.14, 0.32]})
    env.step([1, 1, 0, 1, 0, -1])
    save_control_episode(env, tmp_path / "pair")
    with np.load(tmp_path / "pair.npz") as d:
        assert set(d["dynamics"]) == {"initial", "external_force", "unbiased"}
        assert d["forces"].shape == d["positions"].shape == d["control_forces"].shape
        assert np.allclose(np.diff(d["time_fs"]), 0.5)
        assert np.linalg.norm(np.diff(d["unwrapped"], axis=0), axis=-1).max() < 0.12
        assert np.isfinite(d["velocities"]).all() and np.all(d["guiding_eV"] == 0)
        c = env.pair[1]
        assert np.any(d["control_forces"][1, c] != 0)
        assert not np.any(d["control_forces"][9:]) and not np.any(d["control_forces"][:, 0])
        assert d["control_work_eV"][-1] == pytest.approx(env.work)
        assert json.loads(str(d["metadata"]))["pair_atom_ids"] == [0, c]
    a = read(tmp_path / "pair.extxyz", index=-1)
    assert a.info["dynamics"] == "unbiased" and a.info["motion_kind"] == "external_force"
    assert np.array_equal(a.numbers, env.engine.species)
    assert not np.any(a.arrays["control_forces"])
    fig = env.render()
    assert len(fig.frames) == len(env.frames)
    assert "Applied control force" in [t.name for t in fig.data]
    assert "External work" in [t.name for t in fig.data]
    assert "eV/Å" in fig.frames[1].layout.title.text
