import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from dataclasses import replace
import numpy as np
import pytest

from fabrication_gym.environments.research import AtomicFabricationEnv, FabricationConfig, RelativeBeam
from fabrication_gym.physics.atomic_motion import MotionConfig
from fabrication_gym.evaluation.beam_experiment import BeamSetting, probability_summary, run_beam_scan, select_pair
from fabrication_gym.physics.probe import ScanningProbe
from fabrication_gym.evaluation.benchmarks import controller
from fabrication_gym.environments.research import FabricationGoal


def config(**kwargs):
    return FabricationConfig(mode="impact_motion", relative_beam=RelativeBeam(),
                             motion=MotionConfig(impact_steps=4, hold_steps=3),
                             probe=ScanningProbe(current_pA=0), **kwargs)


@pytest.mark.parametrize("policy", ["random", "heuristic"])
def test_relative_controller_uses_real_focus_and_remaining_dwell(policy):
    goal = FabricationGoal(si_sites=(4,), protected_sites=(6, 7))
    with AtomicFabricationEnv(config(exposure_budget=2), goals=goal) as env:
        env.reset(seed=42)
        # Start the controller with a fractional unit remaining.
        env.step(BeamSetting((0, 0), .00196).action(4))
        rng = np.random.default_rng(21)
        for _ in range(20):
            action = controller(env, rng, policy)
            assert env.action_space.contains(action) and env.is_relative_beam_action_legal(action)
            assert action["atom_id"] not in (6, 7)
            assert .00001 <= action["dwell_s"] <= .000040000000001
            if policy == "heuristic":
                assert action["atom_id"] == 4
                np.testing.assert_array_equal(action["offset_A"], (0., 0.))
            focus = env.md["positions"][action["atom_id"]] + np.r_[action["offset_A"], 0.]
            d = env.lattice.delta(env.lattice.positions - focus)[:, :2]
            assert np.argmin(np.linalg.norm(d, axis=1)) not in goal.protected_sites
        before = env.exposure
        info = env.step(action)[-1]
        receipt = info["action_receipt"]
        assert info["event"] != "invalid"
        np.testing.assert_allclose(receipt["command"]["focus_lab_A"], focus)
        assert receipt["command"]["incident_direction"] == [0, 0, 1]
        assert receipt["exposure"]["physical_beam_on_s"] == pytest.approx(float(action["dwell_s"]))
        assert env.exposure-before == pytest.approx(float(action["dwell_s"])/.001)
        if policy == "heuristic":
            with pytest.raises(ValueError, match="affordable"):
                controller(env, rng, policy)


def test_relative_invalid_request_keeps_requested_and_charged_separate():
    with AtomicFabricationEnv(config(exposure_budget=1)) as env:
        env.reset(seed=2)
        action = BeamSetting((0, 0), .002).action(4)
        assert not env.is_relative_beam_action_legal(action)
        receipt = env.step(action)[-1]["action_receipt"]
        assert receipt["exposure"]["requested"] == 2
        assert receipt["exposure"]["charged"] == receipt["exposure"]["physical_beam_on_s"] == 0
        assert receipt["command"]["requested_dwell_s"] == .002
        assert receipt["damage_budget_increment"] == 0
        assert receipt["transient_broken_and_reformed_bonds"] is None


def test_relative_action_reaches_the_sampler_and_checkpoint(monkeypatch, tmp_path):
    from fabrication_gym.environments import atomistic as research_env
    from fabrication_gym.physics.impact_motion import recoil_schedule
    seen = []
    def observe(engine, carbon, exposure, direction, rng, **kwargs):
        seen.append((carbon, exposure, kwargs["focus"].copy()))
        return recoil_schedule(engine, carbon, exposure, direction, rng, **kwargs)
    monkeypatch.setattr(research_env, "recoil_schedule", observe)
    e = AtomicFabricationEnv(config(exposure_budget=3))
    e.reset(seed=4)
    si, c = select_pair(e)
    act = BeamSetting((.37, -.23), .00135).action(c)
    focus = e.md["positions"][c] + [.37, -.23, 0.]
    obs, _, ended, cut, info = e.step(act)
    r = info["action_receipt"]
    assert not ended and not cut and e.observation_space.contains(obs)
    assert seen[0][0] == c and seen[0][1] == pytest.approx(1.35)
    np.testing.assert_allclose(seen[0][2], focus)
    np.testing.assert_allclose(r["command"]["focus_lab_A"], focus)
    assert r["command"]["focus_site_id"] is None and r["nominal_beam_keV"] == 60
    assert r["exposure"]["physical_beam_on_s"] == pytest.approx(.00135)
    assert r["recoils"] == [] and e.exposure == pytest.approx(1.35)
    before = e.md["positions"].copy()
    _, _, _, _, info = e.step(BeamSetting((0, 0), .002).action(c))
    assert info["event"] == "invalid" and info["action_receipt"]["exposure"]["charged"] == 0
    np.testing.assert_array_equal(before, e.md["positions"])
    assert e.exposure == pytest.approx(1.35)
    path = tmp_path / "episode.npz"
    e.action_space.sample()
    e.save(path)
    with AtomicFabricationEnv.load(path) as restored:
        sample = e.action_space.sample()
        for k, v in restored.action_space.sample().items():
            np.testing.assert_array_equal(v, sample[k])
        last = BeamSetting((0, 0), .00165).action(c)
        for env in (e, restored):
            assert env.step(last)[3]
        np.testing.assert_array_equal(e.md["positions"], restored.md["positions"])


def test_gym_and_legacy_spaces():
    with AtomicFabricationEnv(config()) as env:
        check_env(env, skip_render_check=True)
    with AtomicFabricationEnv(replace(config(), relative_beam=None)) as legacy:
        assert isinstance(legacy.action_space, gym.spaces.MultiDiscrete)
    with pytest.raises(ValueError):
        replace(config(), mode="guided_motion")
    with pytest.raises(ValueError):
        replace(config(), motion=MotionConfig(recoil_eV=12))


def test_paired_scan_denominators_and_zero_current():
    cfg = config(record=False)
    with AtomicFabricationEnv(cfg) as env:
        env.reset(seed=11)
        pair = select_pair(env)
    points = [BeamSetting((0, 0), .001), BeamSetting((.5, .1), .002, beam_keV=61, fwhm_A=1.2)]
    a,b = run_beam_scan(cfg, points, realizations=2, seed=11, pair=pair)
    assert [r["seed"] for r in a["trials"]] == [r["seed"] for r in b["trials"]]
    assert len({r["seed"] for r in a["trials"]}) == 2
    assert all(r["incident_electrons"] == 0 and not r["recoils"] for r in b["trials"])
    for p in (a,b):
        for key in ("exchange","damage"):
            assert p[key]["classified"] == 2 and p[key]["events"] == 0
            assert p[key]["wilson95"][1] > .5
    assert b["beam_keV"] == 61 and b["fwhm_A"] == 1.2
    assert probability_summary([None])["probability"] is None
    assert probability_summary([False,None,True])["sample_bounds"] == [1/3,2/3]


def test_geometry_places_off_pair_anchor_at_the_commanded_focus():
    from matplotlib import pyplot as plt
    from fabrication_gym.visualization.beam_plots import geometry

    with AtomicFabricationEnv(config()) as env:
        env.reset(seed=42)
        pair = select_pair(env)
        anchor = next(int(i) for i in np.flatnonzero(env.species == 6) if i != pair[1])
        action = BeamSetting((.25, -.1), .001).action(anchor)
        figure = geometry(env, pair, action["offset_A"], anchor_id=anchor)
        try:
            info = env.step(action)[-1]
            focus = np.array(info["action_receipt"]["command"]["focus_lab_A"])
            center = env.lattice.delta(focus - env.initial["positions"][pair[1]])[:2]
            np.testing.assert_allclose(figure.axes[0].patches[0].center, center)
        finally:
            plt.close(figure)


def test_real_recoil_ledger_and_unresolved_damage():
    from fabrication_gym.physics.units import FS
    from fabrication_gym.evaluation.beam_experiment import pair_exposure
    from fabrication_gym.physics.beam_model import ELEMENTARY_CHARGE_C
    cfg = replace(config(), probe=ScanningProbe(current_pA=35.))
    with AtomicFabricationEnv(cfg) as e:
        e.reset(seed=42)
        pair = select_pair(e)
        _, _, _, _, info = e.step(BeamSetting((0, 0), .008).action(pair[1]))
        row = pair_exposure(info, pair)
        assert row["recoils"]
        assert row["incident_electrons"] == pytest.approx(35e-12*.008/ELEMENTARY_CHARGE_C)
        for hit in row["recoils"]:
            p0 = np.array(hit["momentum_before_amu_A_fs"])
            p1 = np.array(hit["momentum_after_amu_A_fs"])
            dp = np.array(hit["transferred_momentum_amu_A_fs"])
            np.testing.assert_allclose(p1-p0, dp, atol=1e-14)
            assert hit["energy_eV"] == pytest.approx((p1@p1 - p0@p0)*FS**2/(2*hit["mass_u"]))
            assert hit["impulse_only_energy_eV"] == pytest.approx(dp@dp*FS**2/(2*hit["mass_u"]))
        assert not np.stack([f["guiding_forces"] for f in e.frames]).any()
        r = dict(info["action_receipt"], topology_valid=False, persistent_structural_damage=False)
        unresolved = pair_exposure(dict(info, action_receipt=r), pair)
        assert unresolved["exchange"] is None and unresolved["persistent_damage"] is False
        r["persistent_structural_damage"] = None
        assert pair_exposure(dict(info, action_receipt=r), pair)["persistent_damage"] is None


def test_protected_focus_cannot_be_reached_from_an_unprotected_anchor():
    from fabrication_gym.environments.research import FabricationGoal
    with AtomicFabricationEnv(config(), FabricationGoal(si_sites=(4,), protected_atoms=(6,))) as e:
        _, info = e.reset(seed=6)
        assert not info["anchor_mask"][6]
        offset = e.lattice.delta(e.md["positions"][6] - e.md["positions"][5])[:2]
        malformed = dict(atom_id=4, offset_A=np.array([np.nan, 0.]), dwell_s=np.array(.001))
        for action in [BeamSetting(offset, .001).action(5), malformed]:
            _, _, _, _, info = e.step(action)
            assert info["event"] == "invalid" and info["time_fs"] == e.exposure == 0
