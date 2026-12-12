from dataclasses import replace
import json

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from atomfab_gym import FabricationEnv, StructureDesign, RunSettings
from atomfab_gym.environments.design import episode_target
from atomfab_gym.agents.reference import BASELINES, ExposureAgent, baseline
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate, export_report
from atomfab_gym.visualization.report_html import report_html
from atomfab_gym.environments.lattice import Lattice, match

POINT = StructureDesign("Point", 2, 2, (3,))
RING = StructureDesign("Hexagon", 5, 4, (22, 23, 37, 38, 39, 40), (2, 3), (16, 21))
ISLANDS = StructureDesign("Two islands", 3, 2, (0, 1, 10, 11), (6,), (7,))


@pytest.mark.parametrize("design", (POINT, ISLANDS, RING))
def test_independent_custom_designs_and_checkpoint(design, tmp_path):
    settings = RunSettings(displacement=3)
    with gym.make("atomfab_gym/Fabrication-v0", design=design, settings=settings) as env:
        check_env(env.unwrapped, skip_render_check=True)
        initial = []
        for seed in (4, 5, 6, 4):
            obs, info = env.reset(seed=seed)
            assert env.observation_space.contains(obs)
            assert tuple(np.flatnonzero(obs["target_si"])) == design.target
            assert info["initial_distance"] == settings.displacement
            assert not any("seed" in k or "witness" in k for k in (*info, *obs))
            initial.append(tuple(np.flatnonzero(obs["si_at_site"])))
        assert initial[0] == initial[-1] and len(set(initial)) > 1
        agent = ExposureAgent.train(env, steps=12)
    restored = ExposureAgent.load(agent.save(tmp_path/"agent.json"))
    assert agent(obs) == restored(obs)
    report = evaluate(EvaluationPlan(design, settings, 3), restored, agent_description="Learned exposure",
                      training={"steps": 12}, seed=14, baselines=BASELINES)
    for i, policy in enumerate(report["runs"]["policy"]):
        for name in BASELINES:
            row = report["runs"][name][i]
            assert (row["initial"], row["episode_seed"]) == (policy["initial"], policy["episode_seed"])
            assert row["metrics"]["valid"]
    for rows in report["runs"].values():
        for row in rows:
            m = row["metrics"]
            assert m["actions"] == len(row["frames"]) - 1
            assert m["actions"] == m["intended_exchanges"] + m["unintended_exchanges"] + m["unsuccessful_irradiations"]
            assert m["exposure"] == sum(1 + f["action"] % 3 for f in row["frames"][1:])
            assert m["accuracy_pct"] == 100 * len(set(design.target) & set(row["final"])) / len(design.target)
            lat = Lattice(design.nx, design.ny)
            hops = lat.graph([i for i in lat.ids if i not in design.protected])
            assert m["final_distance"] == match(hops, row["final"], design.target)[0]
            assert m["progress"] == (3-m["final_distance"])/3
            assert m["exposure_budget_pct"] == 100*m["exposure"]/settings.exposure
            assert m["distance_per_exposure"] == (3/m["exposure"] if m["exact_completion"] else None)
            assert m["distance_per_action"] == (3/m["actions"] if m["exact_completion"] else None)
            assert m["physical_fabrication_s"] is None
            assert m["episode_s"] >= m["inference_s"] + m["simulator_s"]
    result, html = export_report(report, tmp_path)
    payload = json.loads(result.read_text())
    assert html.read_text() == report_html(payload)
    assert 'id="animation"' in html.read_text() and 'src="http' not in html.read_text()


def test_manual_starts_graph_limits_and_declaration(tmp_path):
    manual = replace(POINT, initial=(0,))
    settings = RunSettings(displacement=1)
    with FabricationEnv(manual, settings, manual=True) as env:
        for seed in (1, 2):
            obs, _ = env.reset(seed=seed)
            assert tuple(np.flatnonzero(obs["si_at_site"])) == manual.initial
        with pytest.raises(ValueError, match="Declare"):
            env.reset(options={"target": (0,)})
    with pytest.raises(ValueError, match="distinct arrangement"):
        replace(manual, initial=manual.target)
    locked = tuple(i for i in range(16) if i not in (0, 6))
    isolated = StructureDesign("isolated", 2, 2, (0,), protected=locked, initial=(6,))
    with pytest.raises(ValueError, match="unreachable"):
        episode_target(isolated, settings, 1, manual=True)
    with pytest.raises(ValueError, match="editable neighboring"):
        episode_target(isolated, settings, 1)
    with pytest.raises(ValueError, match="exceeds"):
        RunSettings(displacement=4, exposure=3)
    declared = EvaluationPlan(manual, settings, 4)
    assert declared.structure.initial is None and declared.structure.target == manual.target
    path = declared.save(tmp_path/"declaration.json")
    assert declared == EvaluationPlan.load(path)
    doc = json.loads(path.read_text())
    doc["structure"]["target"] = [7]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="fingerprint"):
        EvaluationPlan.load(path)
    with pytest.raises(ValueError, match="editable carbon"):
        StructureDesign("full", 2, 2, tuple(range(16)))


def test_replay_efficiencies_and_no_privileged_inputs():
    design = StructureDesign("One movable bond", 2, 1, (0,), protected=(2, 3, 4, 5, 6, 7))
    declared = EvaluationPlan(design, RunSettings(displacement=1, exposure=3, actions=1), 12)
    greedy = baseline("greedy")
    def policy(obs):
        action = greedy(obs)
        # Policies can edit their input arrays without changing the environment.
        obs["target_si"][:] = 0
        obs["neighbors"][:] = 0
        return action + 2

    kwargs = dict(agent_description="Three-unit pulse", training={}, baselines=("greedy",), seed=12)
    reports = [evaluate(declared, policy, **kwargs) for _ in range(2)]
    episodes = reports[0]["runs"]["policy"]
    successes = [e["metrics"] for e in episodes if e["metrics"]["exact_completion"]]
    assert successes and all(m["distance_per_exposure"] == 1/3 and m["distance_per_action"] == 1 for m in successes)
    assert reports[0]["summaries"]["policy"]["completion_rate"] == len(successes)/12
    assert reports[0]["comparisons"]["greedy"]["exposure"] == {"difference": -2, "improvement_pct": -200}
    for a, b in zip(episodes, reports[1]["runs"]["policy"]):
        assert a["frames"] == b["frames"] and a["episode_seed"] == b["episode_seed"]


def test_invalid_episodes_and_protected_attempts():
    design = StructureDesign("tiny", 2, 1, (0,), protected=(2, 3, 4, 5, 6, 7))
    declared = EvaluationPlan(design, RunSettings(displacement=1), 2)
    def protected(obs):
        source = np.flatnonzero(obs["si_at_site"])[0]
        direction = np.flatnonzero(obs["protected"][obs["neighbors"][source]])[0]
        return 3 * direction

    def broken(obs):
        raise RuntimeError("policy failed")

    for policy in (protected, broken, lambda obs: -1):
        report = evaluate(declared, policy, agent_description="invalid", training={}, seed=0, baselines=("greedy",))
        assert report["comparisons"]["greedy"]["exposure"]["improvement_pct"] is None
        assert report["summaries"]["policy"]["completion_rate"] == 0
        assert report["summaries"]["policy"]["accuracy_pct"]["mean"] is None
        for ep in report["runs"]["policy"]:
            m = ep["metrics"]
            assert m["invalid_reason"] and not m["valid"] and m["exposure"] == 0
            assert m["protected_violations"] == int(policy is protected)
            assert m["distance_per_exposure"] is None and m["distance_per_action"] is None
            assert m["actions"] == int(policy is not broken)
    # A baseline with zero damage has an undefined relative damage improvement.
    quiet = evaluate(declared, baseline("greedy"), agent_description="greedy", training={}, seed=2, baselines=("greedy",))
    assert quiet["summaries"]["greedy"]["damage_events"]["mean"] == 0
    assert quiet["comparisons"]["greedy"]["damage_events"]["improvement_pct"] is None


def test_designer_roundtrip_and_procedural_training(tmp_path):
    from atomfab_gym.visualization.environment_editor import StructureDesigner
    editor = StructureDesigner(POINT, RunSettings(displacement=1))
    # VBox uses the constructor snapshot when it first displays a child widget.
    assert len(editor.figure.get_state()["_widget_data"][1]["customdata"]) == 16
    editor.nx.value = 3
    editor.blank()
    for layer, sites in (("Target Si", (1, 2, 3)), ("Sensitive", (6,)), ("Protected", (5,))):
        editor.layer.value = layer
        for site in sites:
            editor.select(site)
    editor.layer.value = "Target Si"
    editor.select(3)
    editor.generate()
    assert editor.validate() == 1
    design = editor.structure()
    editor.path.value = str(tmp_path/"drawing.json")
    editor.save()
    editor.blank()
    editor.load()
    assert editor.structure() == design
    alternatives = [design, replace(design, target=(7, 8, 9), initial=None)]
    for source in (alternatives, lambda rng: alternatives[rng.integers(2)]):
        with FabricationEnv(design, targets=source, si_slots=3) as env:
            seen = {tuple(np.flatnonzero(env.reset(seed=i)[0]["target_si"])) for i in range(12)}
            assert seen == {d.target for d in alternatives}
            ExposureAgent.train(env, steps=8)


def test_optional_ppo_roundtrip(tmp_path):
    MaskablePPO = pytest.importorskip("sb3_contrib").MaskablePPO
    from atomfab_gym.agents.reference import train_ppo, ppo_policy
    with FabricationEnv(ISLANDS) as env:
        model = train_ppo(env, steps=16, n_steps=16, batch_size=8, n_epochs=1, policy_kwargs={"net_arch":[8]})
        model.save(tmp_path/"policy.zip")
        obs, _ = env.reset(seed=4)
        action = ppo_policy(MaskablePPO.load(tmp_path/"policy.zip"))(obs)
        assert obs["action_mask"][action] and action == ppo_policy(model)(obs)


def test_near_capacity_pattern_and_padded_evaluation():
    # A single mobile carbon vacancy in the Si occupancy of an otherwise full sheet.
    dense = StructureDesign("One carbon", 3, 2, tuple(range(23)))
    with FabricationEnv(dense, RunSettings(displacement=2), si_slots=24) as env:
        with pytest.raises(gym.error.ResetNeeded):
            env.step(0)
        obs, info = env.reset(seed=34)
        assert obs["si_at_site"].sum() == 23 and info["initial_distance"] == 2
        assert obs["action_mask"].reshape(24, 3, 3)[-1].sum() == 0
        for name in BASELINES:
            assert obs["action_mask"][baseline(name)(obs)]
    def padded(obs):
        assert len(obs["action_mask"]) == 24*9
        return baseline("greedy")(obs)
    report = evaluate(EvaluationPlan(dense, RunSettings(), 2, si_slots=24), padded,
                      agent_description="Padded policy", training={}, baselines=(), seed=8)
    assert report["summaries"]["policy"]["valid_episodes"] == 2


def test_decision_coverage_and_replay_budgets(tmp_path):
    from atomfab_gym import decode_action, silicon_sites
    from atomfab_gym.agents.tabular_agent import Agent
    from atomfab_gym.evaluation.policy import state_coverage

    plan = EvaluationPlan(RING, RunSettings(displacement=2, actions=6, exposure=7), episodes=10)
    with FabricationEnv(RING, plan.settings) as env:
        agent = Agent.train(env, steps=20, seed=9)
    agent.save(tmp_path / "q.json")
    restored = Agent.load(tmp_path / "q.json")
    report = evaluate(plan, agent, seed=37, comparators={"restored": restored})
    episodes = report["runs"]["policy"]
    summary = report["summaries"]["policy"]
    assert summary["distinct_starts"] == len({tuple(row["initial"]) for row in episodes})
    assert summary["damage_rate"] == np.mean([row["metrics"]["damage_events"] > 0 for row in episodes])
    missing = total = 0
    with FabricationEnv(RING, plan.settings) as env:
        for row, other in zip(episodes, report["runs"]["restored"], strict=True):
            assert row["frames"] == other["frames"]
            obs, _ = env.reset(seed=row["episode_seed"])
            for previous, frame in zip(row["frames"], row["frames"][1:]):
                assert previous["sites_by_slot"] == list(silicon_sites(obs))
                assert (previous["remaining_actions"], previous["remaining_exposure"]) == tuple(obs["budget"])
                total += 1
                if agent.state(obs) not in agent.q:
                    missing += 1
                    assert frame["action"] == np.flatnonzero(obs["action_mask"])[0]
                assert decode_action(frame["action"]) == (frame["slot"], frame["neighbor"], frame["requested_exposure"])
                obs, _, _, _, info = env.step(frame["action"])
                assert frame["origin"] == previous["sites_by_slot"][frame["slot"]]
                assert frame["requested_site"] == info["requested_site"]
                assert frame["landing"] == info["actual_site"]
                assert frame["step_exposure"] == frame["exposure"] - previous["exposure"]
                assert (frame["remaining_actions"], frame["remaining_exposure"]) == tuple(obs["budget"])
    seen = {tuple(map(int, key.split(","))) for key in agent.q}
    assert missing > 0
    assert state_coverage(episodes, seen) == dict(training_states=len(agent.q), decisions=total,
                                                 unseen_decisions=missing, unseen_fraction=missing/total)
    assert state_coverage([dict(frames=episodes[0]["frames"][:1])], seen)["unseen_fraction"] is None
