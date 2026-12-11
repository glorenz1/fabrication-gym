from dataclasses import replace
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from scipy.constants import elementary_charge
from fabrication_gym.environments.research import AtomicFabricationEnv, CompactBeamActions, FabricationConfig, Specimen
from fabrication_gym.simulation.beam_surrogate import irradiate, apply_product
from fabrication_gym.simulation.beam_transition_model import Prediction, EVENTS, CollisionContext
from fabrication_gym.environments.goals import FabricationGoal
from fabrication_gym.physics.probe import ScanningProbe


def make(current):
    cfg = FabricationConfig(
        mode="beam_surrogate",
        probe=ScanningProbe(current_pA=current),
        specimen=Specimen(relax=False),
        episode_steps=4,
    )
    return AtomicFabricationEnv(cfg, FabricationGoal(si_sites=(4,)))


def test_hazard_recomputed_after_event_and_exact_dose():
    state = []

    def rates():
        return [1000 if not state else 0]

    def respond(atom):
        state.append(atom)
        return {"supported": True}

    r = irradiate(0.1, 35, np.random.default_rng(91), rates, respond)
    assert r["complete"] and state == [0] and len(r["events"]) == 1
    assert r["expected_electrons"] == pytest.approx(0.1 * 35e-12 / elementary_charge)


def test_gym_abstention_preserves_identity_and_no_fabrication_reward():
    env = make(1e6)
    check_env(env, skip_render_check=True)
    wrapper = CompactBeamActions(env)
    _, i = wrapper.reset(seed=181)
    before = env.md["unwrapped"].copy()
    ids = env.structure.site.copy()
    o, r, term, trunc, i = wrapper.step(int(np.flatnonzero(i["action_mask"])[0]))
    s = i["selected_action"]["surrogate"]
    assert (
        env.observation_space.contains(o)
        and trunc
        and not term
        and not i["success"]
        and not i["exchange_success"]
    )
    assert s["delivered_s"] < s["requested_s"] and s["events"][0]["outcome"] is None
    assert np.array_equal(before, env.md["unwrapped"]) and np.array_equal(
        ids, env.structure.site
    )
    assert not i["structural_damage"] and r <= 0 and i["numerically_stable"]
    assert not i["response_supported"] and not i["action_mask"].any()


def test_checkpoint_and_zero_current(tmp_path):
    env = CompactBeamActions(make(0))
    _, i = env.reset(seed=82, options={"beam_keV": 55})
    a = int(np.flatnonzero(i["action_mask"])[0])
    env.step(a)
    f = tmp_path / "cp.npz"
    env.save(f)
    other = CompactBeamActions.load(f)
    assert other.unwrapped.beam_keV == 55
    o, r, t, tr, i = env.step(a)
    o2, r2, t2, tr2, i2 = other.step(a)
    assert (r, t, tr) == (r2, t2, tr2) and np.array_equal(o["atoms"], o2["atoms"])
    assert (
        i["selected_action"] == i2["selected_action"]
        and i["selected_action"]["surrogate"]["expected_electrons"] == 0
    )
    assert np.array_equal(env.unwrapped.species, other.unwrapped.species)


def test_normalization_and_fixed_incidence():
    assert Prediction((0, 1, 0, 0, 0, 0), "analytic test").supported
    for p in ((0.4,), np.ones(len(EVENTS)), (np.nan, 0, 0, 0, 0, 1)):
        with pytest.raises(ValueError):
            Prediction(p, "test")
    cfg = make(1).config
    with pytest.raises(ValueError):
        replace(cfg, motion=replace(cfg.motion, directions=((1, 0, 0),)))




def test_real_scattering_rng_suffix_after_checkpoint(tmp_path):
    config = replace(
        make(35).config, probe=ScanningProbe(current_pA=35, dwell_s_per_unit=0.1)
    )
    wrapper = CompactBeamActions(
        AtomicFabricationEnv(config, FabricationGoal(si_sites=(4,)))
    )
    _, info = wrapper.reset(seed=132)
    action = int(np.flatnonzero(info["action_mask"])[-1])
    p = tmp_path / "before-exposure.npz"
    wrapper.save(p)
    restored = CompactBeamActions.load(p)
    sampled = []
    while True:
        a = wrapper.step(action)
        b = restored.step(action)
        assert a[1:4] == b[1:4]
        ledger = a[-1]["selected_action"]["surrogate"]
        assert ledger == b[-1]["selected_action"]["surrogate"]
        sampled.extend(ledger["events"])
        for key in a[0]:
            assert np.array_equal(a[0][key], b[0][key])
        if a[2] or a[3]:
            break
    assert sampled and sampled[0]["cm_x"] > 0


def test_unavailable_product_does_not_report_ejection_or_damage(monkeypatch):
    env = make(1e6)
    env.reset(seed=27)
    monkeypatch.setattr(
        env.beam_model,
        "predict",
        lambda context: Prediction((0, 0, 0, 0, 0, 1), "test kernel"),
    )
    initial = env.md["unwrapped"].copy()
    a = np.argwhere(env.legal_action_mask())[0]
    _, _, terminated, truncated, info = env.step(a)
    hit = info["selected_action"]["surrogate"]["events"][0]
    assert hit["outcome"] == "ejection" and not hit["supported"]
    assert (
        truncated
        and not terminated
        and not info["goal_complete"]
        and not info["structural_damage"]
    )
    assert np.array_equal(initial, env.md["unwrapped"])
