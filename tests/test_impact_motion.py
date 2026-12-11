import numpy as np
from fabrication_gym.physics.atomic_motion import MotionConfig
from fabrication_gym.environments.assembly import GrapheneStructureEnv
from fabrication_gym.agents.structure_policy import choose
from fabrication_gym.environments.lattice import Lattice, TargetStructure


def experiment(energy):
    l = Lattice()
    t = TargetStructure((5,), (4,), "one hop", tuple(l.ids))
    env = GrapheneStructureEnv(
        "impact_motion",
        record=True,
        motion_config=MotionConfig(
            recoil_eV=energy, directions=((0, 0, 1), (0.6, 0, 0.8)), extended_actions=True, stride=1
        ),
    )
    obs, _ = env.reset(seed=30, options={"target": t})
    return env, env.step([*choose("greedy", env, obs, None), 1])


def test_direction_hits_and_no_prescribed_exchange():
    env, (_, r, _, _, info) = experiment(0.2)
    event = info["beam"]["impulses"][0]
    assert np.allclose(event["kinetic_change_eV"], 0.2)
    dv = event["delta_v"]
    assert np.allclose(np.asarray(dv) / np.linalg.norm(dv), [0.6, 0, 0.8])
    before, kick = env.frames[:2]
    np.testing.assert_array_equal(kick["positions"], before["positions"])
    assert kick["time_fs"] == before["time_fs"] and kick["kinetic_eV"] > before["kinetic_eV"]
    assert env.transitions.site_of_atom[0] == 5 and not info["success"]
    assert all(f["guiding_eV"] == 0 and not np.any(f["guiding_forces"]) for f in env.frames)
    assert info["event"] == "no change" and r < 0


def test_ejection_is_retained_and_not_rewarded():
    env, (_, r, done, _, info) = experiment(80.0)
    assert done and info["failure"] and not info["success"] and not info["valid_geometry"]
    assert r < 0 and info["reward_terms"]["completion"] == 0
    assert env.frames[-1]["site_of_atom"].max() == -1
    assert not env.frames[-1]["accepted_endpoint"] and np.isfinite(env.frames[-1]["positions"]).all()
    assert np.max(np.linalg.norm(env.frames[-1]["unwrapped"] - env.frames[0]["unwrapped"], axis=1)) > 2.0


def test_failed_persistence_is_distinct_from_structural_damage(monkeypatch):
    env = GrapheneStructureEnv("impact_motion", motion_config=MotionConfig(recoil_eV=0.0))
    obs, _ = env.reset(seed=30)
    actual = env.transitions._sites
    checks = []

    def initially_unverified():
        checks.append(1)
        if len(checks) == 1:
            raise ValueError("ambiguous pre-hold assignment")
        return actual()

    monkeypatch.setattr(env.transitions, "_sites", initially_unverified)
    _, r, done, _, info = env.step(choose("greedy", env, obs, None))
    assert done and not info["valid_geometry"] and info["event"] == "unverified"
    assert not info["damage"] and r < 0 and not info["success"]
