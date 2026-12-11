from dataclasses import replace

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from fabrication_gym.environments.research import AtomicFabricationEnv, CompactBeamActions, FabricationConfig, FabricationGoal, Specimen
from fabrication_gym.physics.probe import beam_orientations
from fabrication_gym.physics.atomic_motion import MotionConfig
from fabrication_gym.physics.probe import ElasticCollisions, ScanningProbe
from fabrication_gym.evaluation.structural_analysis import analyze, changes, classify_endpoint, defect_atoms
from fabrication_gym.environments.lattice import Lattice
from fabrication_gym.simulation.training_transitions import ExchangeRates
from fabrication_gym.physics.units import FS


@pytest.mark.parametrize("cell", [(4, 3), (6, 4)])
def test_compact_mask_mapping_and_move(cell):
    cfg = FabricationConfig(
        mode="fast", specimen=Specimen(*cell, (5, 21)), rates=ExchangeRates(), exposure_budget=7
    )
    goal = FabricationGoal(si_sites=(4, 22), protected_sites=(6,))
    with CompactBeamActions(AtomicFabricationEnv(cfg, goal), si_slots=3) as env:
        obs, info = env.reset(seed=71)
        assert isinstance(env.action_space, gym.spaces.Discrete) and env.action_space.n == 27
        for a in np.flatnonzero(info["action_mask"]):
            full = env.action(a)
            assert full[1] != 6 and env.unwrapped.legal_action_mask()[tuple(full)]
        assert not info["action_mask"].reshape(3, 3, 3)[2].any()
        original = obs["atoms"].copy()
        obs, r, t, tr, info = env.step(26)
        np.testing.assert_array_equal(original, obs["atoms"])
        assert info["event"] == "invalid" and r < 0 and not (t or tr) and info["exposure"] == 0
        a = next(a for a in np.flatnonzero(env.action_masks()) if list(env.action(a)) == [5, 4, 0, 0])
        obs, _, _, _, info = env.step(a)
        assert (
            obs["atoms"][5, 3] == 4
            and not info["exchange_success"]
            and info["structural_event"]["source"] == "synthetic"
        )
        for a in np.flatnonzero(info["action_mask"]):
            atom, site, level, index = env.action(a)
            assert site in env.unwrapped.lattice.neighbors[int(obs["atoms"][atom, 3])]
            assert env.unwrapped.legal_action_mask()[atom, site, level, index]


def test_compact_checker_rng_budget_and_restart(tmp_path):
    cfg = FabricationConfig(mode="fast", exposure_budget=3)
    with CompactBeamActions(AtomicFabricationEnv(cfg), si_slots=2) as env:
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=7)
        env.step(17)  # masked empty slot
        env.action_space.sample()
        env.save(tmp_path / "compact.npz")
        with CompactBeamActions.load(tmp_path / "compact.npz") as copy:
            np.testing.assert_array_equal(copy.legal_action_mask(), env.legal_action_mask())
            mask = env.legal_action_mask().astype(np.int8)
            a = env.action_space.sample(mask=mask)
            assert a == copy.action_space.sample(mask=mask)
            o, r, t, tr, i = env.step(a)
            p, q, u, v, j = copy.step(a)
            np.testing.assert_array_equal(o["atoms"], p["atoms"])
            assert (r, t, tr, i["structural_event"]) == (q, u, v, j["structural_event"])
            for index in np.flatnonzero(i["action_mask"]):
                assert cfg.dose_levels[env.action(index)[2]] <= o["budget"][1]
    # Existing full-action checkpoints can also be resumed under a separately constructed wrapper.


@pytest.mark.parametrize(
    "reference,cell,verified",
    [
        ("sheet", (4, 3), True),
        ("sheet", (6, 4), False),
        ("local_plane", (4, 3), True),
        ("local_plane", (6, 4), True),
    ],
)
def test_matched_guided_fixture(reference, cell, verified):
    cfg = FabricationConfig(
        specimen=Specimen(*cell), motion=MotionConfig(guide_reference=reference, stride=8)
    )
    with AtomicFabricationEnv(cfg) as env:
        env.reset(seed=72)
        obs, r, t, tr, i = env.step([5, 4, 0, 0])
        assert i["exchange_success"] == i["goal_complete"] == verified
        assert i["topology_valid"] == verified and i["structural_damage"] != verified
        assert i["numerically_stable"] and env.observation_space.contains(obs)
        assert (i["reward_components"]["exchange"] > 0) == verified
        assert (i["reward_components"]["completion"] > 0) == verified
        assert ("verified_exchange" in i["structural_event"]["types"]) == verified
        assert t and not tr
        hold = [f for f in env.frames if f["phase"] == "Force-off NVE hold"]
        assert hold and all(not np.any(f["guiding_forces"]) for f in hold)
        if verified:
            assert all(f["site_of_atom"][5] == 4 and f["coordination"][5] == 3 for f in hold)


def test_structural_events_use_coordinates_and_bonds():
    l = Lattice()
    z = np.where(l.ids == 5, 14, 6)
    x = l.positions.copy()
    before = analyze(l, x, z)

    def classify(y, peak=None):
        after = analyze(l, y, z)
        delta = changes(before, after, z, x, y, l)
        state = lambda q, t: dict(
            unwrapped=q,
            velocities=np.zeros_like(q),
            time_fs=t,
            potential_eV=0.0,
            kinetic_eV=0.0,
            guiding_eV=0.0,
        )
        return classify_endpoint(
            l,
            z,
            l.ids,
            before,
            after,
            state(x, 0),
            state(y, 1),
            delta,
            defect_atoms(l, after, l.ids),
            peak_displacement=peak,
        )

    y = x.copy()
    y[20, 2] += 3
    event = classify(y)
    assert {"bond_breaking", "coordination_defect", "detached_atom", "vacancy_candidate"} <= set(
        event["types"]
    )
    assert event["structural_damage"] and not event["exchange_success"]
    y[[5, 4]] = y[[4, 5]]
    event = classify(y)
    assert "unverified_reciprocal_swap" in event["types"] and not event["topology_valid"]
    assert not event["exchange_success"] and not event["synthetic_damage"]
    y = x.copy()
    y[5, :2] += 0.5 * l.delta(x[4] - x[5])[:2]
    y[5, 0] += 0.23
    event = classify(y)
    assert 5 in event["atoms_by_type"]["invalid_site_assignment"] and not event["goal_complete"]
    event = classify(x, np.where(l.ids == 4, 0.2, 0.0))
    assert (
        event["types"] == ["reversible_displacement"]
        and event["topology_valid"]
        and not event["structural_damage"]
    )


def test_angle_physics_and_compact_impact():
    axes = beam_orientations([0, 10, 20], [0, 90, 180, 270, 360])
    assert len(axes) == 9 and axes[0] == (0, 0, 1)
    with pytest.raises(ValueError):
        beam_orientations([np.nan], [0])
    energy = []
    direction = []
    for axis in (axes[0], axes[5]):
        mass = np.array([12.011])
        axis = np.array(axis)
        collision = ElasticCollisions(60.0, axis, mass, np.array([6]), np.zeros((1, 3)))
        dv = collision.impulse(0, 1.0, 0.2)
        from fabrication_gym.physics.beam_model import ELECTRON_REST_EV, LIGHT_SPEED_A_FS

        q = dv * collision.mass_eV[0] / LIGHT_SPEED_A_FS
        outgoing = collision.electron_p * axis - q
        recoil = (q @ q) / (np.hypot(collision.mass_eV[0], np.linalg.norm(q)) + collision.mass_eV[0])
        assert collision.electron_E - np.hypot(ELECTRON_REST_EV, np.linalg.norm(outgoing)) == pytest.approx(
            recoil, abs=1e-8
        )
        energy.append(float(0.5 * mass[0] * FS**2 * (dv @ dv)))
        direction.append(dv / np.linalg.norm(dv))
        np.testing.assert_allclose(direction[-1], axis, atol=1e-12)
    assert np.isclose(*energy) and not np.allclose(*direction)
    cfg = FabricationConfig(
        mode="impact_motion",
        motion=MotionConfig(directions=axes, impact_steps=3, hold_steps=2),
        probe=ScanningProbe(current_pA=0),
    )
    for fixed, n in ((None, 81), (5, 9)):
        with CompactBeamActions(AtomicFabricationEnv(cfg), si_slots=1, angle_index=fixed) as env:
            _, i = env.reset(seed=7)
            assert env.action_space.n == n
            for a in np.flatnonzero(i["action_mask"]):
                cmd = env.action(a)
                assert env.unwrapped.species[cmd[0]] == 6
                assert env.unwrapped.legal_action_mask()[tuple(cmd)]
            a = next(a for a in np.flatnonzero(i["action_mask"]) if env.action(a)[3] == 5)
            *_, i = env.step(a)
            assert i["selected_action"]["direction"] == 5 and i["selected_action"]["impulses"] == []
            assert not i["exchange_success"] and i["topology_valid"]




def test_compact_masks_protected_si_and_face_absent_neighbor():
    cfg = FabricationConfig(
        mode="fast", specimen=Specimen(si_sites=(5, 21)), motion=MotionConfig(pbc=(False, True, False))
    )
    with CompactBeamActions(
        AtomicFabricationEnv(cfg, FabricationGoal(si_sites=(4, 21), protected_atoms=(21,))), si_slots=1
    ) as env:
        _, i = env.reset(seed=71)
        for a in np.flatnonzero(i["action_mask"]):
            assert env.action(a)[0] == 5
        assert i["action_mask"].sum() == 3 * len(env.unwrapped.lattice.neighbors[5])


def test_compact_vector_env_mixed_legal_and_invalid_actions():
    def make():
        return CompactBeamActions(AtomicFabricationEnv(FabricationConfig(mode="fast")), si_slots=2)

    batch = gym.vector.SyncVectorEnv([make, make])
    try:
        _, info = batch.reset(seed=[71, 72])
        good = np.flatnonzero(info["action_mask"][1])[0]
        obs, _, _, _, info = batch.step([17, good])
        assert batch.observation_space.contains(obs)
        assert info["event"][0] == "invalid" and info["selected_action"]["_atom"].tolist() == [False, True]
    finally:
        batch.close()
