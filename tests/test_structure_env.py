from dataclasses import replace
import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from fabrication_gym.environments.assembly import GrapheneStructureEnv
from fabrication_gym.environments.lattice import generate_target
from fabrication_gym.simulation.training_transitions import ExchangeRates


def test_gym_invalid_budget_and_seeded_replay():
    e = GrapheneStructureEnv(budget=2)
    check_env(e, skip_render_check=True)
    obs, _ = e.reset(seed=2)
    for step in range(2):
        after, reward, done, trunc, info = e.step([2,0,1])
        assert info["invalid_count"] == step+1 and info["exposure"] == 0 and reward < 0
        assert not done and trunc == (step == 1)
    with pytest.raises(gym.error.ResetNeeded):
        e.step([0,0,0])
    np.testing.assert_array_equal(e.reset(seed=2)[0], obs)
    assert after.shape == obs.shape


@pytest.mark.parametrize("level",[1,2,3,4])
def test_greedy_finishes_full_valid_target(level):
    e = GrapheneStructureEnv(level=level)
    target = generate_target(e.lattice, level, seed=1, split="test")
    e.reset(seed=123, options={"target":target.as_dict()})
    for _ in range(e.budget):
        slot, d = np.unravel_index(e.gains.argmax(), (3,3))
        _, _, done, trunc, info = e.step([slot,d,0])
        if done or trunc:
            break
        assert info["reward_terms"]["completion"] == 0
    assert done and info["success"] and info["distance"] == 0
    assert set(e.transitions.site_of_atom[:len(target.sites)]) == set(target.sites)


def test_damage_fails_and_occupied_neighbors_are_invalid():
    e = GrapheneStructureEnv(level=3, rates=ExchangeRates((0,0,0),(1,1,1)))
    t = generate_target(e.lattice,3,0)
    a = 0
    b = int(e.lattice.neighbors[a,0])
    if set(t.sites) == {a,b}:
        t = generate_target(e.lattice,3,1)
    e.reset(seed=0,options={"target":replace(t,initial=(a,b))})
    slot = list(e.slots).index(0)
    _, _, done, _, info = e.step([slot,0,0])
    assert not done and info["event"] == "invalid"
    slot, d = np.argwhere(e.legal)[0]
    _, r, done, trunc, info = e.step([slot,d,1])
    assert done and not trunc and not info["success"] and info["damage"] == 1 and r < 0


def test_unstable_geometry_cannot_complete_or_collect_progress(monkeypatch):
    e = GrapheneStructureEnv()
    e.reset(seed=42)
    def reject():
        raise ValueError("unstable geometry")
    monkeypatch.setattr(e.transitions, "verify", reject)
    slot, d = np.unravel_index(e.gains.argmax(), (3,3))
    _, r, done, _, info = e.step([slot,d,0])
    assert done and not info["success"] and info["event"] == "unstable" and r < 0


def test_plotly_episode_and_raw_export(tmp_path):
    from fabrication_gym.visualization.rendering import save_structure_episode
    e = GrapheneStructureEnv(record=True)
    e.reset(seed=2)
    slot, d = np.unravel_index(e.gains.argmax(), (3,3))
    e.step([slot,d,0])
    fig = save_structure_episode(e,tmp_path,"build")
    assert len(fig.frames) == 2 and fig.frames[-1].data[-1].y[-1] == 1
    with np.load(tmp_path/"build_fast.npz") as data:
        assert str(data["motion_kind"]) == "synthetic" and data["dynamics"][-1] == "synthetic"
        assert data["positions"].shape == (2,len(e.lattice.ids),3)
