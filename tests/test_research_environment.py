from dataclasses import replace

from ase import Atoms
from ase.calculators.tersoff import Tersoff as ASETersoff
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from fabrication_gym.physics.potentials import PARAM_FILE
from fabrication_gym.physics.units import FS
from fabrication_gym.physics.atomic_motion import AtomicMotion, MotionConfig
from fabrication_gym.evaluation.benchmarks import tasks, controller
from fabrication_gym.environments.goals import FabricationGoal, save_goals, load_goals
from fabrication_gym.environments.research_config import FabricationConfig, Specimen
from fabrication_gym.environments.atomistic import AtomicFabricationEnv
from fabrication_gym.environments.episode_io import read_episode
from fabrication_gym.evaluation.structural_analysis import analyze, changes
from fabrication_gym.environments.lattice import Lattice
from fabrication_gym.simulation.training_transitions import ExchangeRates

FAST = FabricationConfig(mode="fast", rates=ExchangeRates())


@pytest.mark.parametrize("kind", ["full", "local", "graph", "image"])
def test_external_gym_and_observation_modalities(kind):
    e = gym.make(
        "fabrication_gym/AtomicFabrication-v0", config=replace(FAST, observation=kind, neighborhood=60)
    )
    check_env(e.unwrapped, skip_render_check=True)
    initial, info = e.reset(seed=7)
    o, r, t, tr, i = e.step([5, 4, 0, 0])
    assert e.observation_space.contains(o) and t and not tr and i["success"]
    assert r == pytest.approx(sum(e.unwrapped.commands[-1]["components"].values()))
    if kind == "image":
        assert not {"goal_metrics", "feasible", "changes", "reward_components"} & i.keys()
        with pytest.raises(ValueError):
            e.unwrapped.legal_action_mask()
    if kind == "local":
        assert o["neighbor_mask"].sum() == 48
    again, _ = e.reset(seed=7)
    for k in again:
        np.testing.assert_array_equal(again[k], initial[k])
    e.close()


def test_noncanonical_coordinates_index_species_and_random_configuration():
    l = Lattice(3, 2)
    ids = l.ids[::-1]
    e = AtomicFabricationEnv(
        replace(FAST, specimen=Specimen(3, 2, (5,), coordinates=l.positions[ids], relax=False))
    )
    e.reset(seed=1)
    np.testing.assert_array_equal(e.structure.site, ids)
    si = int(np.where(ids == 5)[0][0])
    assert e.mass[si] == 28.085 and e.legal_action_mask()[si, 4, 0, 0]
    e.step([si, 4, 0, 0])
    assert e.structure.site[si] == 4 and e.species[si] == 14
    seeded = AtomicFabricationEnv(replace(FAST, specimen=Specimen(random_si_count=3)))
    seeded.reset(seed=17)
    species = seeded.species.copy()
    seeded.reset(seed=17)
    np.testing.assert_array_equal(seeded.species, species)
    assert sum(species == 14) == 3


def test_goals_assignment_protection_partial_and_persistence(tmp_path):
    cfg = replace(FAST, specimen=Specimen(si_sites=(5, 21)))
    g = FabricationGoal(
        si_sites=(21, 4),
        protected_atoms=(21,),
        occupancy=((4, 14),),
        required_bonds=((5, 4),),
        coordination=((5, 3),),
    )
    e = AtomicFabricationEnv(cfg, [g, replace(g, si_sites=(21, 6), occupancy=())])
    _, i = e.reset(seed=2)
    assert i["feasible"][0]["minimum_exchanges"] == 1
    save_goals(tmp_path / "goal.json", e.goals, e.lattice)
    assert load_goals(tmp_path / "goal.json", e.lattice) == e.goals
    assert not e.legal_action_mask()[21].any()
    _, _, t, _, i = e.step([5, 4, 0, 0])
    assert (
        t and i["success"] and i["changes"]["synthetic_swaps"] == [[5, 4]] and not i["changes"]["exchanges"]
    )
    for impossible in (
        FabricationGoal(si_sites=(4,)),
        FabricationGoal(occupancy=((1, 14), (2, 14), (3, 14))),
        FabricationGoal(si_sites=(4, 21), protected_sites=(5,)),
        FabricationGoal(si_sites=(4, 21), forbidden_bonds=((1, 1),)),
    ):
        with pytest.raises(ValueError):
            e.reset(seed=1, options={"goals": impossible})


def test_invalid_actions_no_corruption_limits_and_synthetic_damage():
    e = AtomicFabricationEnv(replace(FAST, episode_steps=2, exposure_budget=1))
    e.reset(seed=3)
    x = e.md["unwrapped"].copy()
    _, r, t, tr, info = e.step([5, 4, 0.5, 0])
    assert r == -FAST.rewards.invalid and not t and not tr and info["exposure"] == 0
    np.testing.assert_array_equal(e.md["unwrapped"], x)
    _, _, t, tr, _ = e.step([6, 7, 0, 0])
    assert tr and not t and not e.legal_action_mask().any()
    with pytest.raises(gym.error.ResetNeeded):
        e.step([5, 4, 0, 0])
    damage_table = ExchangeRates((0.0,) * 3, (1.0,) * 3)
    e = AtomicFabricationEnv(replace(FAST, rates=damage_table))
    e.reset(seed=5)
    _, _, t, _, i = e.step([5, 4, 0, 0])
    assert t and not i["success"] and i["damage_events"] == 0 and i["synthetic_damage_events"] == 1
    assert i["changes"]["vacancy_candidates"] == [] and i["reward_components"]["damage"] < 0
    np.testing.assert_array_equal(e.md["unwrapped"], x)


def test_unbiased_units_ase_forces_pbc_neighbor_capacity():
    l = Lattice(3, 2)
    z = np.where(l.ids == 5, 14, 6)
    x = l.positions + np.random.default_rng(42).normal(0, 0.015, l.positions.shape)
    x[5, 2] += 0.4
    e = AtomicMotion(x, z, l.box)
    a = Atoms(numbers=z, positions=x, cell=l.box, pbc=l.pbc)
    a.calc = ASETersoff.from_lammps(PARAM_FILE)
    assert abs(a.get_potential_energy() - e.energy) < 1e-9
    np.testing.assert_allclose(a.get_forces(), e.physical_force, atol=1e-9)
    energy = e.kick(5, [0, 0, 0.01])
    assert energy == pytest.approx(0.5 * 28.085 * (0.01 * FS) ** 2)
    np.testing.assert_allclose(e.snapshot()["velocities"][5], [0, 0, 0.01])
    shifted = x.copy()
    shifted[2] += l.box * [1, -1, 0]
    assert AtomicMotion(shifted, z, l.box).energy == pytest.approx(e.energy, abs=1e-9)
    with pytest.raises(OverflowError):
        AtomicMotion(x, z, l.box, MotionConfig(neighbor_capacity=1))
    edge = Lattice(3, 2, pbc=(False, True, False))
    assert edge.adj.sum() < l.adj.sum()
    assert (edge.delta(edge.box) == edge.box * [1, 0, 1]).all()
    o = AtomicFabricationEnv(
        replace(FAST, specimen=Specimen(3, 2, (5,)), motion=MotionConfig(pbc=edge.pbc))
    )
    o.reset(seed=1)
    assert o.structure.intact


def test_site_and_defect_diagnostics_require_geometry_and_bonds():
    l = Lattice()
    z = np.where(l.ids == 5, 14, 6)
    x = l.positions.copy()
    start = analyze(l, x, z)
    moved = x.copy()
    moved[[4, 5]] = moved[[5, 4]]
    end = analyze(l, moved, z, start.graph)
    assert changes(start, end, z, x, moved, l)["exchanges"] == [[5, 4]]
    moved[4, 2] += 7
    escaped = analyze(l, moved, z, start.graph)
    assert escaped.site[4] == -1 and 4 in escaped.detached and not escaped.intact and escaped.stretched
    diff = changes(end, escaped, z, x, moved, l)
    assert not diff["exchanges"] and diff["vacancy_candidates"] == [5]
    moved[4] = moved[5]
    assert analyze(l, moved, z).collision


def test_long_passive_rollout_restart_and_energy(tmp_path):
    cfg = FabricationConfig(
        mode="unbiased_md", episode_steps=80, md_steps=5, motion=MotionConfig(temperature_K=300, stride=3)
    )
    e = AtomicFabricationEnv(cfg, FabricationGoal(min_time_fs=200, maintain=True))
    e.reset(seed=21)
    for _ in range(12):
        assert not e.step(0)[2]
    e.save(tmp_path / "restart.npz")
    replay = AtomicFabricationEnv.load(tmp_path / "restart.npz")
    for _ in range(68):
        obs, _, t, tr, info = e.step(0)
        o2, _, _, _, i2 = replay.step(0)
    assert t and not tr and info["success"] and i2["success"]
    np.testing.assert_allclose(obs["atoms"], o2["atoms"], atol=3e-8)
    energies = np.array([f["potential_eV"] + f["kinetic_eV"] for f in e.frames])
    assert np.ptp(energies) / len(e.species) < 0.0005
    assert np.isfinite(obs["atoms"]).all() and not e.damage and e.work == 0
    md, a = read_episode(tmp_path / "restart.npz")
    assert a["positions"].shape[1:] == (48, 3) and md["schema"] == "atomic-fabrication-1"


def test_stochastic_resume_and_camera_do_not_change_events(tmp_path):
    cfg = replace(
        FAST, observation="image", rates=ExchangeRates((0.4,) * 3), specimen=Specimen(si_sites=(5,))
    )
    g = FabricationGoal(si_sites=(23,))
    e = AtomicFabricationEnv(cfg, g)
    e.reset(seed=20)
    e.step([5, 4, 0, 0])
    e.save(tmp_path / "rng.npz")
    other = AtomicFabricationEnv.load(tmp_path / "rng.npz")
    truth = AtomicFabricationEnv(replace(cfg, observation="graph"), g)
    truth.reset(seed=20)
    truth.step([5, 4, 0, 0])
    for _ in range(3):
        action = np.argwhere(truth.legal_action_mask())[0]
        obs, *_ = e.step(action)
        o2, *_ = other.step(action)
        truth.step(action)
        np.testing.assert_array_equal(obs["image"], o2["image"])
        assert e.last_event == other.last_event == truth.last_event


def test_guided_and_direct_frames_are_continuous_and_hold_valid():
    cfg, g = tasks()["guided"]
    e = AtomicFabricationEnv(replace(cfg, motion=replace(cfg.motion, stride=1)), g)
    e.reset(seed=3)
    _, r, t, tr, i = e.step([5, 4, 0, 0])
    assert i["success"] and t and not tr and i["changes"]["exchanges"] == [[5, 4]] and r > 0
    x = np.stack([f["unwrapped"] for f in e.frames])
    assert np.max(np.linalg.norm(np.diff(x, axis=0), axis=2)) < 0.2
    assert np.max(abs(x[-1, 10] - x[0, 10])) > 1e-4
    assert np.all(e.frames[-1]["guiding_forces"] == 0) and max(f["guiding_eV"] for f in e.frames) > 0
    assert np.all([not np.any(f["control_forces"]) for f in e.frames])
    assert e.frames[-1]["site_of_atom"][5] == 4 and e.mass[5] == 28.085
    cfg, g = tasks()["displacement"]
    d = AtomicFabricationEnv(cfg, g)
    d.reset(seed=3)
    d.step(controller(d, np.random.default_rng(1)))
    assert d.work > 0 and any(np.any(f["control_forces"]) for f in d.frames)
    assert all(not np.any(f["guiding_forces"]) for f in d.frames)


def test_impact_nominal_target_and_impulse_archive(tmp_path):
    cfg = FabricationConfig(
        mode="impact_motion",
        motion=MotionConfig(recoil_eV=0.8, impact_steps=6, hold_steps=4),
        aim_points=((1.0, 1.0, 15.0),),
    )
    e = AtomicFabricationEnv(cfg)
    e.reset(seed=7)
    assert e.legal_action_mask()[:, 48, 0, 0].sum() == 1
    _, _, _, _, i = e.step([4, 4, 1, 0])
    cmd = e.commands[-1]["command"]
    kicks = [f for f in e.frames if f["phase"] == "controlled recoil"]
    assert len(kicks) == 2 and len(kicks[0]["command"]["impulses"]) == 1 and len(cmd["impulses"]) == 2
    assert e.frames[0]["command"] is None and cmd["impulses"][0]["energy_eV"] == pytest.approx(0.8)
    assert not i["success"] and not i["changes"]["exchanges"] and e.work == 0
    e.save(tmp_path / "impact.npz")
    assert read_episode(tmp_path / "impact.npz")[0]["commands"][0]["event"] == e.last_event


def test_workbench_target_and_offline_replay(tmp_path):
    from fabrication_gym.visualization.environment_editor import EnvironmentWorkbench

    panel = EnvironmentWorkbench(tmp_path)
    panel.mode.value = "fast"
    panel.layer.value = "Protect"
    panel.select(16)
    panel.save_goal()
    panel.select(17)
    panel.load_goal()
    assert panel.goals()[0].protected_sites == (16,)
    env = panel.prepare()
    env.step([5, 4, 0, 0])
    fig = env.render()
    assert len(fig.frames) == len(env.frames) and len(fig.layout.sliders[0].steps) == len(fig.frames)
    assert {"Velocity", "Direct force", "Guiding force", "Target sites"} <= set(
        t.name for t in fig.data
    )
    panel.export()
    assert (tmp_path / "custom_episode.npz").exists() and (
        tmp_path / "custom_episode.html"
    ).stat().st_size > 1000


def test_user_specified_distorted_state_and_preexisting_damage(tmp_path):
    lattice = Lattice(3, 2)
    x = lattice.positions.copy()
    x[5, 2] += 4.5
    cfg = FabricationConfig(mode="unbiased_md", md_steps=2, specimen=Specimen(3, 2, (5,), relax=False))
    e = AtomicFabricationEnv(cfg)
    with pytest.raises(ValueError):
        e.reset(seed=2, options={"coordinates": x})
    e.reset(seed=2, options={"coordinates": x, "reference_sites": lattice.ids})
    assert e.species[5] == 14 and e.structure.site[5] == -1 and not e.structure.intact
    e.step(0)
    assert not e.damage and e.structure.detached == (5,)
    e.save(tmp_path / "distorted.npz")
    restored = AtomicFabricationEnv.load(tmp_path / "distorted.npz")
    assert restored.structure.site[5] == -1 and restored.damaged == e.damaged


def test_first_failed_tick_saved_and_finite():
    lattice = Lattice()
    velocity = np.zeros_like(lattice.positions)
    # Send one carbon toward its neighbor, imposing a collision within a compiled block.
    velocity[4] = lattice.delta(lattice.positions[5] - lattice.positions[4]) * 0.95
    e = AtomicFabricationEnv(
        FabricationConfig(
            mode="unbiased_md",
            md_steps=24,
            specimen=Specimen(si_sites=(), relax=False, velocities=velocity),
        )
    )
    e.reset(seed=1)
    observation, reward, t, tr, info = e.step(0)
    assert t and not tr and info["event"] == "unstable" and info["failure"] == "collision"
    assert info["time_fs"] < 12 and not info["success"] and reward < 0
    assert e.engine.time_fs == info["time_fs"] == e.frames[-1]["time_fs"]
    assert np.isfinite(observation["atoms"]).all() and e.structure.collision
    assert info["numerically_stable"] and not info["topology_valid"] and info["structural_damage"]
    assert "collision" in info["structural_event"]["atoms_by_type"]


def test_thermostat_noise_restarts_without_recording(tmp_path):
    cfg = FabricationConfig(
        mode="unbiased_md",
        ensemble="langevin",
        record=False,
        motion=MotionConfig(temperature_K=300),
        md_steps=3,
    )
    e = AtomicFabricationEnv(cfg)
    e.reset(seed=12)
    e.step(0)
    e.save(tmp_path / "norecord.npz")
    r = AtomicFabricationEnv.load(tmp_path / "norecord.npz")
    e.step(0)
    r.step(0)
    assert not r.frames
    np.testing.assert_allclose(r.md["velocities"], e.md["velocities"], atol=1e-13)


@pytest.mark.parametrize("mode", ["direct_force", "guided_motion", "impact_motion", "unbiased_md"])
def test_md_space_seed_and_gym_contract(mode):
    config = FabricationConfig(mode=mode, md_steps=3, motion=MotionConfig(impact_steps=4, hold_steps=3))
    env = AtomicFabricationEnv(config)
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=42)
    assert obs["clock_fs"].item() == info["time_fs"] == 0
    assert obs["energies_eV"][0] == env.engine.energy


def test_plugin_potential_and_relative_image_goal():
    from fabrication_gym.physics.potentials import Tersoff, register_potential

    register_potential("test_tersoff_alias", Tersoff)
    with pytest.raises(ValueError):
        register_potential("test_tersoff_alias", Tersoff)
    goal = FabricationGoal(offsets=((5, 0, 0, 0.3),))
    env = AtomicFabricationEnv(
        FabricationConfig(
            mode="direct_force", observation="image", motion=MotionConfig(potential="test_tersoff_alias")
        ),
        goal,
    )
    o, i = env.reset(seed=9)
    np.testing.assert_array_equal(o["goal_atoms"][0, 5, :4], [0, 0, 0.3, 2])
    assert "energies_eV" not in o and "goal_metrics" not in i
    assert env.engine.config.potential == "test_tersoff_alias" and np.isfinite(env.engine.energy)


def test_periodic_positional_target_and_alternative_assignment():
    env = AtomicFabricationEnv(FAST, FabricationGoal(si_sites=(4,)))
    env.reset(seed=1)
    from fabrication_gym.environments.goals import goal_metrics

    atom = 5
    point = env.md["unwrapped"][atom] + [env.lattice.box[0], 0, 0.08]
    goal = FabricationGoal(positions=((atom, *point),), tolerance_A=0.1)
    m = goal_metrics(
        goal, env.lattice, env.species, env.initial_sites, env.initial["unwrapped"], env.structure, env.md
    )
    assert m["geometry"] == pytest.approx(0.08) and m["satisfied"]
    env.reset(seed=2, options={"goals": [FabricationGoal(si_sites=(6,)), FabricationGoal(si_sites=(4,))]})
    info = env.step([5, 4, 0, 0])[-1]
    assert (
        info["success"]
        and not info["goal_metrics"][0]["satisfied"]
        and info["goal_metrics"][1]["satisfied"]
    )


def test_extxyz_public_units_and_identity(tmp_path):
    from ase.io import read
    from fabrication_gym.environments.episode_io import write_extxyz

    e = AtomicFabricationEnv(FAST)
    e.reset(seed=1)
    e.step([5, 4, 0, 0])
    path = tmp_path / "fixture.extxyz"
    write_extxyz(e, path)
    start, end = read(path, index=":")
    np.testing.assert_array_equal(start.numbers, end.numbers)
    np.testing.assert_array_equal(end.arrays["atom_id"], e.lattice.ids)
    np.testing.assert_allclose(end.get_forces(), e.md["forces"], atol=1e-7)
    assert end.arrays["site_of_atom"][5] == 4 and end.pbc.tolist() == [True, True, False]
