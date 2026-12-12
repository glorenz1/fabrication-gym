import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from dataclasses import replace
import numpy as np
import pytest

from atomfab_gym.environments.research import AtomicFabricationEnv, FabricationConfig, RelativeBeam
from atomfab_gym.physics.atomic_motion import MotionConfig
from atomfab_gym.evaluation.beam_experiment import BeamSetting, probability_summary, run_beam_scan, select_pair
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.evaluation.benchmarks import controller
from atomfab_gym.environments.research import FabricationGoal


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
    from atomfab_gym.environments import atomistic as research_env
    from atomfab_gym.physics.impact_motion import recoil_schedule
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
    from atomfab_gym.visualization.beam_plots import geometry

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
    from atomfab_gym.physics.units import FS
    from atomfab_gym.evaluation.beam_experiment import pair_exposure
    from atomfab_gym.physics.beam_model import ELEMENTARY_CHARGE_C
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
    from atomfab_gym.environments.research import FabricationGoal
    with AtomicFabricationEnv(config(), FabricationGoal(si_sites=(4,), protected_atoms=(6,))) as e:
        _, info = e.reset(seed=6)
        assert not info["anchor_mask"][6]
        offset = e.lattice.delta(e.md["positions"][6] - e.md["positions"][5])[:2]
        malformed = dict(atom_id=4, offset_A=np.array([np.nan, 0.]), dwell_s=np.array(.001))
        for action in [BeamSetting(offset, .001).action(5), malformed]:
            _, _, _, _, info = e.step(action)
            assert info["event"] == "invalid" and info["time_fs"] == e.exposure == 0


def test_prepared_scans_hold_microstate_fixed_and_exclude_illegal_settings():
    from atomfab_gym.evaluation.beam_experiment import prepare_impact
    cfg = config()
    cfg = replace(cfg, motion=replace(cfg.motion, temperature_K=300.))
    goal = FabricationGoal(si_sites=(4,))
    prepared = prepare_impact(cfg, seed=17, goals=goal)
    assert cfg.specimen.relax and not prepared.specimen.relax
    with AtomicFabricationEnv(prepared, goal) as env:
        env.reset(seed=1)
        pair = select_pair(env, 5, 4)
        start = env.initial
        env.reset(seed=2)
        for k in ("unwrapped", "velocities"):
            np.testing.assert_array_equal(start[k], env.initial[k])
        assert np.any(start["velocities"])
    valid, illegal = run_beam_scan(prepared, [BeamSetting((0, 0), .001), BeamSetting((9, 0), .001)],
                                   realizations=2, seed=11, pair=pair, goals=goal)
    assert valid["progress"] == dict(mean=0., se=0., classified=2)
    assert valid["unchanged"]["events"] == 2
    assert valid["toward"]["events"] == valid["unintended"]["events"] == 0
    assert all(t["status"] == "unsupported" for t in illegal["trials"])
    assert illegal["damage"]["unknown"] == illegal["unchanged"]["unknown"] == 2
    assert illegal["progress"]["mean"] is illegal["dwell_s"]["mean"] is None


def test_pair_classification_keeps_unverified_and_unstable_events_separate():
    from atomfab_gym.evaluation.beam_experiment import pair_exposure
    with AtomicFabricationEnv(config()) as env:
        _, start = env.reset(seed=21)
        pair = select_pair(env)
        info = env.step(BeamSetting((0, 0), .001).action(pair[1]))[-1]
    info["changes"]["exchanges"] = [[5, 6]]
    receipt = info["action_receipt"]
    receipt["structural_types"] = ["verified_exchange"]
    other = pair_exposure(info, (5, 4), initial_info=start)
    assert other["unintended"] and not other["exchange"] and not other["unchanged"]
    receipt["structural_types"] = ["unverified_reciprocal_swap"]
    unknown = pair_exposure(info, pair, initial_info=start)
    assert unknown["status"] == "unresolved" and unknown["progress"] is unknown["exchange"] is None
    failed = pair_exposure(dict(info, event="unstable"), pair, initial_info=start)
    assert failed["status"] == "unstable" and failed["persistent_damage"] is failed["toward"] is None


def test_fixed_thermal_scan_reproduces_collision_records():
    from atomfab_gym.evaluation.beam_experiment import prepare_impact
    cfg = config()
    cfg = replace(cfg, motion=replace(cfg.motion, temperature_K=300.),
                  probe=ScanningProbe(current_pA=35.))
    frozen = prepare_impact(cfg, seed=42)
    setting = BeamSetting((.1, -.1), .008)
    options = dict(realizations=2, seed=123, pair=(5, 4))
    point, = run_beam_scan(frozen, [setting], **options)
    assert point["pair_ids"] == [5, 4]
    assert point["trials"][0]["recoils"]
    assert point["trials"][0]["recoils"] != point["trials"][1]["recoils"]
    assert run_beam_scan(frozen, [setting], **options) == [point]


@pytest.mark.parametrize("control", [False, True])
def test_reference_recoil_tracks_prescribed_motion_without_electron_dose(control):
    from atomfab_gym.evaluation.beam_experiment import pair_exposure
    from atomfab_gym.evaluation.recoil_library import reference_recoil

    cfg, goal, action = reference_recoil("tersoff", control=control)
    with AtomicFabricationEnv(cfg, goal) as env:
        _, start = env.reset(seed=0)
        assert select_pair(env, 31, 32) == (31, 32)
        info = env.step(action)[-1]
        trial = pair_exposure(info, (31, 32), initial_info=start)
        assert trial["model"] == "prescribed impulse"
        assert trial["requested_dwell_s"] is trial["dwell_s"] is trial["incident_electrons"] is None
        assert trial["structural_types"] == info["action_receipt"]["structural_types"]
        assert trial["md_time_fs"] == 160 and trial["hold_samples"] == 16
        assert trial["exchange"] is False and trial["persistent_damage"] is False
        kick = trial["recoils"][0]
        assert kick["atom"] == 32
        assert kick["energy_eV"] == pytest.approx(0 if control else 14.560226125018628)
        expected = np.array([-.23640510855266214, .17274869374113905, 1.585892655463481])
        np.testing.assert_allclose(kick["transferred_momentum_amu_A_fs"], expected * (not control))
        np.testing.assert_array_equal(env.frames[-1]["site_of_atom"][[31, 32]], [31, 32])
