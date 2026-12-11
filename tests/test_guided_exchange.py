import numpy as np
import pytest
from fabrication_gym.physics.atomic_motion import MotionConfig
from fabrication_gym.environments.assembly import GrapheneStructureEnv
from fabrication_gym.environments.lattice import Lattice, TargetStructure
from fabrication_gym.simulation.training_transitions import identify
from fabrication_gym.agents.structure_policy import choose
from fabrication_gym.evaluation.motion_trajectory import save_motion_episode
from ase.io import read


def one(si, destination, **kwargs):
    l = Lattice()
    return GrapheneStructureEnv("guided_motion", record=True, lattice=l, **kwargs), TargetStructure(
        (si,), (destination,), "custom", tuple(map(int, l.ids))
    )


@pytest.mark.parametrize("start,direction", [(5, 0), (0, 2)])
def test_md_exchange_verified_and_continuous(start, direction, tmp_path):
    target = int(Lattice().neighbors[start, direction])
    env, t = one(start, target, motion_config=MotionConfig(stride=1))
    obs, _ = env.reset(seed=6, options={"target": t})
    tr = env.transitions
    si = 0
    carbon = int(np.flatnonzero(tr.site_of_atom == target)[0])
    _, r, term, trunc, info = env.step(choose("greedy", env, obs, None))
    assert info["success"] and term and not trunc and r > 0
    assert info["observed_exchanges"] == 1
    frames = env.frames
    x = np.array([f["unwrapped"] for f in frames])
    dt = np.diff([f["time_fs"] for f in frames])
    assert np.allclose(dt, 0.5) and np.max(np.linalg.norm(np.diff(x, axis=0), axis=2)) < 0.15
    assert np.max(abs(x[:, si, 2] - x[0, si, 2])) > 1.0
    assert np.max(abs(x[:, carbon, 2] - x[0, carbon, 2])) > 0.5
    assert (
        np.max(
            abs(
                x[:, [a for a in range(len(tr.species)) if a not in (si, carbon)]]
                - x[0, [a for a in range(len(tr.species)) if a not in (si, carbon)]]
            )
        )
        > 0.05
    )
    sites = identify(env.lattice, tr.positions, tr.species)
    assert (sites[si], sites[carbon]) == (target, start)
    np.testing.assert_array_equal(sites, tr.site_of_atom)
    guide = np.array([f["guiding_forces"] for f in frames])
    assert np.max(abs(guide)) > 1 and np.all(guide[-33:] == 0)
    assert np.all(guide[:, np.setdiff1d(env.lattice.ids, [si, carbon])] == 0)
    mid = frames[100]
    np.testing.assert_allclose(mid["forces"], tr.engine.model.checked(mid["positions"])[1], atol=1e-8)
    assert all(f["reward"] == 0 for f in frames[:-1])
    if start == 5:
        save_motion_episode(env, tmp_path / "run")
        with np.load(tmp_path / "run.npz") as a:
            assert str(a["motion_kind"]) == "guided"
            assert {"guided", "thermal_relaxation", "unbiased"} <= set(a["dynamics"])
            assert list(a["ids"]) == list(env.lattice.ids)
            assert a["unwrapped"].shape == x.shape and np.isfinite(a["velocities"]).all()
        end = read(tmp_path / "run.extxyz", index=-1)
        assert end.info["dynamics"] == "unbiased" and end.info["motion_kind"] == "guided"
        np.testing.assert_array_equal(end.numbers, tr.species)
        assert tuple(end.pbc) == (True, True, False)
        assert end.info["accepted_endpoint"] and len(end.arrays["guiding_forces"]) == len(end)


def test_weak_guidance_cannot_claim_exchange():
    env, t = one(5, 4, motion_config=MotionConfig(spring=0.00001))
    obs, _ = env.reset(seed=1, options={"target": t})
    _, reward, _, _, info = env.step(choose("greedy", env, obs, None))
    assert not info["success"] and info["observed_exchanges"] == 0 and reward < 0
    assert env.transitions.site_of_atom[0] == 5
    assert env.frames[-1]["guiding_eV"] == 0
    assert info["reward_terms"]["completion"] == 0
