"""Public, simulation-independent RL and evaluation contracts."""
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from atomfab_gym import (FabricationEnv, RewardTransition, RunSettings, StructureDesign,
                         StructureRewards, decode_action, encode_action, legal_actions)
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

TRIMER = StructureDesign("Bent silicon trimer", 2, 2, (0, 1, 7), protected=(6,), sensitive=(3, 4))
SETTINGS = RunSettings(2, 18, 32)


def test_registered_render_modes_and_compliance():
    with gym.make("atomfab_gym/Fabrication-v0", design=TRIMER, settings=SETTINGS) as env:
        check_env(env.unwrapped)
    for mode in ("ansi", "rgb_array"):
        with FabricationEnv(TRIMER, render_mode=mode) as env:
            with pytest.raises(gym.error.ResetNeeded):
                env.render()
            obs, _ = env.reset(seed=37)
            frame = env.render()
            if mode == "ansi":
                assert TRIMER.name in frame and "distance 2" in frame
            else:
                assert frame.dtype == np.uint8 and frame.shape[-1] == 3 and np.ptp(frame) > 0
            env.step(legal_actions(obs)[0])
            env.reset(seed=37)
            np.testing.assert_equal(env.render(), frame)


def test_command_mask_and_non_improving_exchange():
    design = StructureDesign("detour", 3, 2, (1, 2), initial=(1, 3))
    with FabricationEnv(design, RunSettings(1, 8, 8), manual=True, si_slots=3) as env:
        obs, info = env.reset(seed=1)
        np.testing.assert_equal(info["model_applicability_mask"], obs["action_mask"])
        np.testing.assert_equal(legal_actions(obs), np.flatnonzero(env.action_masks()))
        for action in range(env.action_space.n):
            slot, neighbor, dose = decode_action(action)
            assert encode_action(slot, neighbor, dose) == action
            legal = slot < 2 and not obs["si_at_site"][obs["neighbors"][design.initial[slot], neighbor]]
            assert bool(obs["action_mask"][action]) == legal
        # Move Si away from a filled target, even though this increases distance.
        action = encode_action(0, 0, 1)
        assert obs["action_mask"][action]
        _, _, _, _, step = env.step(action)
        assert step["event"] == "exchange" and step["distance_delta"] == 1
        assert step["occupancy_delta"] == -1 and step["step_exposure"] == 1
        assert (step["origin_site"], step["selected_site"], step["actual_site"]) == (1, 0, 0)
        assert step["intended_displacement_A"] == step["realized_displacement_A"]
        assert np.linalg.norm(step["realized_displacement_A"]) == pytest.approx(1.460601)
    for args in ((0, 3, 1), (-1, 0, 1), (0, False, 1), (0, 0, 0), (0, 1, 4)):
        with pytest.raises(ValueError):
            encode_action(*args)
    for action in (False, -1, 0.5):
        with pytest.raises(ValueError):
            decode_action(action)


def test_read_only_reward_isolation_and_transition_equivalence():
    transitions = []

    def objective(t):
        assert isinstance(t, RewardTransition)
        with pytest.raises(FrozenInstanceError):
            t.terminated = True
        for state in (t.previous, t.current):
            with pytest.raises(TypeError):
                state["budget"] = None
            for value in state.values():
                with pytest.raises(ValueError):
                    value.flags.writeable = True
        with pytest.raises(TypeError):
            t.info["default_reward_terms"]["damage"] = 100
        with pytest.raises(ValueError):
            t.info["model_applicability_mask"][0] = 0
        transitions.append(t)
        return {"geometry": np.sum(t.current["si_at_site"] * t.current["target_si"]),
                "cost": -0.5 * t.info["step_exposure"]}

    weights = StructureRewards(distance=0, occupancy=0, exposure=0, completion=10,
                               damage=0, action=0.25, invalid=0)
    events = set()
    with (FabricationEnv(TRIMER, si_slots=4) as original,
          FabricationEnv(TRIMER, si_slots=4, reward_weights=weights) as weighted,
          FabricationEnv(TRIMER, si_slots=4, reward_fn=objective) as custom):
        for seed in range(25):
            obs, _ = original.reset(seed=seed)
            for env in (custom, weighted):
                np.testing.assert_equal(env.reset(seed=seed)[0], obs)
            for i in range(24):
                action = int(legal_actions(obs)[-1]) if i else encode_action(3, 0, 1)
                previous = obs
                obs, reward, done, trunc, info = original.step(action)
                events.add(info["event"])
                assert reward == sum(info["reward_terms"].values())
                for env in (weighted, custom):
                    current, value, terminal, limit, details = env.step(action)
                    np.testing.assert_equal(obs, current)
                    assert (done, trunc) == (terminal, limit)
                    assert value == sum(details.pop("reward_terms").values())
                    details.pop("default_reward_terms", None)
                    np.testing.assert_equal(details, {k: v for k, v in info.items() if k != "reward_terms"})
                    if env is weighted:
                        assert value == 10 * info["success"] - .25
                    else:
                        t = transitions[-1]
                        np.testing.assert_equal(dict(t.previous), previous)
                        np.testing.assert_equal(dict(t.current), current)
                        assert t.action == action and (t.terminated, t.truncated) == (done, trunc)
                        assert value == info["occupied"] - .5 * info["step_exposure"]
                if done or trunc:
                    assert not legal_actions(obs).size
                    break
    assert events == {"exchange", "unintended", "miss", "damage", "invalid"}


def test_terminal_only_objective_and_budget_precedence():
    design = StructureDesign("only bond", 2, 1, (0,), protected=tuple(range(2, 8)))
    with FabricationEnv(design, RunSettings(1, 1, 1), reward_fn=lambda t: float(t.info["success"])) as env:
        endings = set()
        for seed in range(32):
            obs, _ = env.reset(seed=seed)
            assert len(legal_actions(obs)) == 1
            _, r, done, trunc, info = env.step(legal_actions(obs)[0])
            assert r == info["success"] and info["reward_terms"] == {"custom": r}
            assert done != trunc and done == bool(info["success"] or info["damage"])
            endings.add((done, trunc))
        assert len(endings) == 2


def test_objective_validation():
    with pytest.raises(ValueError):
        FabricationEnv(TRIMER, reward_weights=StructureRewards(), reward_fn=lambda t: 0)
    for bad in (None, np.nan, {}, {"bad": np.inf}, {"bad": "string"}):
        with FabricationEnv(TRIMER, reward_fn=lambda t: bad) as env:
            obs, _ = env.reset(seed=123)
            with pytest.raises(ValueError, match="finite"):
                env.step(legal_actions(obs)[0])


def test_manual_paired_evaluation_without_required_training_records(tmp_path):
    plan = EvaluationPlan(replace(TRIMER, initial=(0, 1, 2)), SETTINGS, 4, manual=True)
    assert EvaluationPlan.load(plan.save(tmp_path/"plan.json")) == plan

    def first(obs):
        return int(legal_actions(obs)[0])

    report = evaluate(plan, first, comparators={"other": first}, seed=3)
    assert report["timing_model"] is None
    for a, b in zip(report["runs"]["policy"], report["runs"]["other"], strict=True):
        assert a["initial"] == [0, 1, 2]
        assert a["frames"] == b["frames"]
        for key, value in a["metrics"].items():
            if key not in ("simulator_s", "episode_s", "inference_s"):
                assert value == b["metrics"][key]


def test_historical_q_learning_checkpoint_and_metrics(tmp_path):
    with FabricationEnv(TRIMER, SETTINGS) as env:
        policy = Agent.train(env, steps=1024, seed=17)
    path = tmp_path/"policy.json"
    policy.save(path)
    assert sha256(path.read_bytes()).hexdigest() == "142687b1db0a535da8e2d796a9fe950c40d3675b85231ec040df37be2081f4e0"
    report = evaluate(EvaluationPlan(TRIMER, SETTINGS, 12), policy, seed=845319,
                      baselines=("random", "greedy"))
    assert [r["completion_rate"] for r in report["summaries"].values()] == [10/12, 1/12, 1.]


def test_legacy_plan_and_atomistic_checkpoint_settings(tmp_path):
    import json
    from atomfab_gym.environments.research import FabricationConfig

    plan = EvaluationPlan(TRIMER, SETTINGS, 12)
    document = plan.document()
    document.pop("manual")
    document.update(format="graphene-showcase-declaration-v1",
                    sha256="dab141efc28c745741da50c57d55fec502642d787abca707d3ac0bc8cba0490a")
    path = tmp_path / "old.json"
    path.write_text(json.dumps(document))
    assert EvaluationPlan.load(path) == plan
    cfg = FabricationConfig.from_dict(dict(mode="fast", observation="participant_full",
                                           reward_profile="hackathon_v1"))
    assert cfg == FabricationConfig(mode="fast", observation="benchmark_full", reward_profile="progress_v1")


def test_target_conditioned_training_with_changing_dopant_count():
    pair = StructureDesign("pair", 2, 2, (1, 2))

    def sample(rng):
        return [TRIMER, pair][rng.integers(2)]

    with FabricationEnv(TRIMER, targets=sample, si_slots=3) as env:
        obs, _ = env.reset(seed=9)
        values = {}
        for _ in range(200):
            target = tuple(np.flatnonzero(obs["target_si"]))
            assert len(target) == obs["si_at_site"].sum()
            q = values.setdefault(target, np.zeros(env.action_space.n))
            choices = legal_actions(obs)
            assert choices.max() < len(target) * 9
            action = choices[q[choices].argmax()]
            obs, reward, done, truncated, _ = env.step(action)
            q[action] += 0.2 * (reward - q[action])
            if done or truncated:
                obs, _ = env.reset()
        assert set(values) == {TRIMER.target, pair.target}
        assert all(q.any() for q in values.values())
