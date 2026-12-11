from dataclasses import replace
import json
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from fabrication_gym.environments.research import AtomicFabricationEnv, CompactBeamActions, FabricationConfig, FabricationGoal
from fabrication_gym.physics.atomic_motion import MotionConfig
from fabrication_gym.simulation.training_transitions import ExchangeRates
from fabrication_gym.environments.tasks import PROFILES, make_hackathon_env, task_case, choose_action


@pytest.mark.parametrize("task", PROFILES)
def test_fixed_cases_and_masks(task):
    assert {task_case(task,"train",i) for i in range(3)}.isdisjoint(
        task_case(task,"held_out",i) for i in range(3))
    env = make_hackathon_env(task, split="held_out", variant=1)
    try:
        obs, info = env.reset(seed=441)
        assert env.observation_space.contains(obs)
        assert 0 < env.unwrapped.feasibility[0]["minimum_exchanges"] <= env.unwrapped.config.episode_steps
        np.testing.assert_array_equal(info["model_applicability_mask"],info["structural_action_mask"])
        for action in np.flatnonzero(info["action_mask"]):
            cmd = env.action(action)
            assert env.unwrapped.legal_action_mask()[tuple(cmd)]
            assert not obs["protected"][cmd[1]]
        action = choose_action(env, "greedy", np.random.default_rng(0))
        first = env.step(action)
        env.reset(seed=441)
        second = env.step(action)
        assert first[-1]["action_receipt"] == second[-1]["action_receipt"]
        for k in first[0]:
            np.testing.assert_array_equal(first[0][k],second[0][k])
    finally:
        env.close()


def test_synthetic_exchange_cycle_and_checkpoint(tmp_path):
    cfg = FabricationConfig(mode="fast", rates=ExchangeRates(), reward_profile="hackathon_v1")
    env = AtomicFabricationEnv(cfg, goals=FabricationGoal(si_sites=(16,)))
    env.reset(seed=123)
    r1 = env.step([5,4,0,0])
    path = tmp_path/"checkpoint.npz"
    env.save(path)
    restored = AtomicFabricationEnv.load(path)
    r2 = restored.step([5,5,0,0])
    assert env.step([5,5,0,0])[-1]["action_receipt"] == r2[-1]["action_receipt"]
    assert r1[1]+r2[1] == pytest.approx(-2*cfg.rewards.exposure)
    assert r1[-1]["reward_components"]["target_progress"] == -r2[-1]["reward_components"]["target_progress"]
    r = r1[-1]["action_receipt"]
    assert r["synthetic_swap_atom_ids"] == [4,5] and not r["verified_exchange"]
    assert r["command"]["focus_site_id"] == 4 and r["command"]["intended_pair_ids"] == [5,4]
    assert r["recoils"] is None and r["exposure"]["physical_beam_on_s"] is None
    assert json.loads(json.dumps(dict(r),allow_nan=False)) == r
    env.close()
    restored.close()


def test_invalid_action_and_damage_have_no_completion_credit():
    cfg = FabricationConfig(mode="fast", rates=ExchangeRates((0,)*3,(1,)*3), reward_profile="hackathon_v1")
    env = AtomicFabricationEnv(cfg)
    env.reset(seed=45)
    old = env.md["positions"].copy()
    _, r, t, u, info = env.step([5,5,1,0])
    assert not (t or u) and r == -cfg.rewards.invalid
    assert info["action_receipt"]["exposure"]["requested"] == 2
    assert info["action_receipt"]["exposure"]["charged"] == 0
    _, r, t, u, info = env.step([5,4,0,0])
    assert t and not u and r < 0
    receipt = info["action_receipt"]
    assert receipt["synthetic_damage"] and receipt["topology_valid"] and not receipt["goal_complete"]
    assert receipt["persistent_defect_atom_ids"] is None
    np.testing.assert_array_equal(old,env.md["positions"])


def test_rejected_prior_and_missing_optional_provider(monkeypatch):
    env = CompactBeamActions(AtomicFabricationEnv(FabricationConfig.putting_dune(reward_profile="hackathon_v1")))
    import fabrication_gym.simulation.putting_dune_backend as prior
    def unavailable(*args):
        raise RuntimeError("optional upstream runtime missing")
    monkeypatch.setattr(prior, "upstream_rates", unavailable)
    _, info = env.reset(seed=8)
    old = env.unwrapped.md["positions"].copy()
    _, r, t, u, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    assert u and not t and not info["goal_complete"] and r < 0
    receipt = info["action_receipt"]
    assert receipt["exposure"]["delivered"] == receipt["exposure"]["charged"] == 0
    np.testing.assert_array_equal(env.unwrapped.md["positions"],old)
    assert receipt["sampled_events"] == [] and receipt["truncation_reason"]


def test_rejected_product_cannot_collect_target_bonus(monkeypatch):
    import fabrication_gym.simulation.putting_dune_backend as prior
    env = make_hackathon_env(PROFILES[0], record=True)
    obs, info = env.reset(seed=32)
    old = env.unwrapped.md["positions"].copy()
    monkeypatch.setattr(prior, "map_rates", lambda *args: np.ones(3)*1e8)
    monkeypatch.setattr(prior, "realize", lambda *args: (False, "rejected test geometry"))
    result = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    r = result[-1]["action_receipt"]
    assert result[3] and not result[2] and r["realization_success"] is False
    assert r["exposure"]["charged"] > r["exposure"]["delivered"] > 0
    assert result[-1]["reward_components"]["target_completion_bonus"] == 0
    assert env.unwrapped.frames[-1]["action_receipt"] == r
    np.testing.assert_array_equal(old,env.unwrapped.md["positions"])


@pytest.mark.parametrize("mode", ["beam_surrogate","experimental_stem","putting_dune"])
def test_unsupported_domain_separate_from_legality(mode):
    cfg = FabricationConfig(mode=mode,dune_release="experimental")
    env = CompactBeamActions(AtomicFabricationEnv(cfg))
    _, info = env.reset(seed=9)
    assert info["structural_action_mask"].any() and not info["model_applicability_mask"].any()
    env.close()


def test_impact_receipt_uses_actual_momentum():
    cfg = FabricationConfig(mode="impact_motion",motion=MotionConfig(recoil_eV=0.1,impact_steps=2,hold_steps=2))
    env = CompactBeamActions(AtomicFabricationEnv(cfg),si_slots=1)
    _, i = env.reset(seed=7)
    a = int(np.flatnonzero(i["action_mask"])[0])
    cmd = env.action(a)
    r = env.step(a)[-1]["action_receipt"]
    assert r["command"]["intended_pair_ids"][0] == 5
    assert r["struck_atom_ids"] == [cmd[0]]
    assert r["recoils"][0]["energy_eV"] == pytest.approx(.1)
    assert r["recoils"][0]["transferred_momentum_amu_A_fs"][2] > 0
    assert r["exposure"]["physical_beam_on_s"] is None
    assert r["md_end_fs"] - r["md_start_fs"] == 2.


@pytest.mark.parametrize("preset", ["compact","full"])
def test_participant_gym_checker(preset):
    env = make_hackathon_env(observation=preset)
    check_env(env,skip_render_check=True)
    obs, _ = env.reset(seed=100)
    assert env.observation_space.contains(obs)
    if preset == "full":
        assert obs["atoms"].shape == (48,16) and obs["adjacency"].shape == (48,48)
    env.close()


def test_invalid_registration_recovery_keeps_last_verified_progress(monkeypatch):
    env = AtomicFabricationEnv(FabricationConfig(mode="fast",reward_profile="hackathon_v1",
                                                rates=ExchangeRates()), goals=FabricationGoal(si_sites=(16,)))
    env.reset(seed=8)
    anchor = env.progress_anchor
    analyze = env._structure_at
    def ambiguous(x,reference=None):
        st = analyze(x,reference)
        if reference is not None:
            return replace(st,site=np.full_like(st.site,-1),intact=False)
        return st
    monkeypatch.setattr(env,"_structure_at",ambiguous)
    _,_,_,_,info = env.step([5,4,0,0])
    assert not info["goal_complete"] and info["action_receipt"]["registration_ambiguous"]
    assert info["termination_reason"] in ("damage limit","unverified geometry")
    assert info["reward_components"]["target_progress"] == 0 and anchor == env.progress_anchor
    # Translation/registration ambiguity alone does not imply broken bonds.
    weights = env.config.rewards
    recovery = weights.participant_components(anchor,anchor,accepted=True,complete=False,
                                               exposure=1,damage=0,invalid=False)
    assert recovery["target_progress"] == 0 and sum(recovery.values()) < 0


def test_guided_preset_and_archived_reward_are_independent():
    env = make_hackathon_env(guided_preset="local_plane_v1", observation="full", record=True)
    obs, info = env.reset(seed=17)
    before = obs["atoms"][:,:3].copy()
    action = choose_action(env,"greedy",np.random.default_rng(0))
    obs,_,_,_,info = env.step(action)
    receipt = info["action_receipt"]
    assert receipt["guide_preset"] == "local_plane_v1" and receipt["recoils"] is None
    assert receipt["md_end_fs"]-receipt["md_start_fs"] == 154
    assert receipt["exposure"]["physical_beam_on_s"] is None
    assert receipt["persistent_defect_atom_ids"] is not None
    np.testing.assert_array_equal(obs["atoms"][:,:3],before)
    assert FabricationConfig().motion.guide_reference == "sheet"
    assert FabricationConfig().reward_profile == "historical"
    env.close()


def test_damage_evidence_requires_persistence_and_distinguishes_registration():
    from fabrication_gym.evaluation.structural_analysis import ActionIntegrity
    env = AtomicFabricationEnv(FabricationConfig(mode="fast"))
    env.reset(seed=13)
    initial = env.structure
    graph = initial.graph.copy()
    graph[4,5] = graph[5,4] = False
    broken = replace(initial,graph=graph,intact=False,coordination=graph.sum(axis=1))
    def sample(watch, state, hold):
        watch.observe(env.lattice,state,env.initial_sites,initial.graph,env.md,hold=hold)
    watch = ActionIntegrity()
    sample(watch,broken,False)
    sample(watch,initial,True)
    sample(watch,initial,True)
    healed = watch.result(set(),True)
    assert healed["transient_disruption_atom_ids"] == [4,5] and not healed["persistent_structural_damage"]
    watch = ActionIntegrity()
    for _ in range(2):
        sample(watch,broken,True)
    assert watch.result({4,5},True)["persistent_broken_bonds"] == [[4,5]]
    assert watch.result({4,5},False)["persistent_structural_damage"] is None
    watch = ActionIntegrity()
    for _ in range(2):
        sample(watch,replace(initial,site=np.full(48,-1),intact=False),True)
    assert watch.result(set(),True)["persistent_defect_atom_ids"] == []
    env.close()


@pytest.mark.parametrize("first_legal", [False, True])
def test_mixed_vector_prior_outcome_and_receipt(first_legal):
    import gymnasium as gym
    batch = gym.vector.SyncVectorEnv([lambda: make_hackathon_env(PROFILES[0])] * 2)
    try:
        _,i = batch.reset(seed=[401,402])
        valid = int(np.flatnonzero(i["structural_action_mask"][0])[0])
        pair = [valid,-1] if first_legal else [-1,valid]
        _,_,_,_,info = batch.step(pair)
        receipts = info["action_receipt"]
        assert receipts[int(first_legal)]["backend_event"] == "invalid"
        assert receipts[int(not first_legal)]["mechanism"] == "rate_sampled_lattice_endpoint"
    finally:
        batch.close()


def test_damage_provider_abstains_outside_synthetic_domain():
    from fabrication_gym.simulation.training_transitions import DamageQuery, SyntheticDamageTable, FABRICATION_RATES
    provider = SyntheticDamageTable(FABRICATION_RATES)
    query = DamageQuery("synthetic", 1, 2, "synthetic_unit", 4, 3)
    estimate = provider.estimate(query)
    assert estimate.synthetic and estimate.probability == FABRICATION_RATES.damage[1]
    assert provider.estimate(replace(query,mechanism="impact_driven",exposure_unit="s")) is None
    assert provider.estimate(replace(query,exposure_index=-1)) is None
