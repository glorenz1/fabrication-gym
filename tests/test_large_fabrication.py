"""Regression checks for lazy graph storage, exact starts and release metrics."""
import numpy as np
import pytest
from scipy.sparse.csgraph import shortest_path

from fabrication_gym import FabricationEnv, RunSettings, StructureDesign
from fabrication_gym.environments.design import episode_target
from fabrication_gym.agents.participants import baseline
from fabrication_gym.environments.lattice import Lattice, matching_distance
from fabrication_gym.simulation.training_transitions import identify


@pytest.mark.parametrize("nx,ny,pbc", [(2, 1, (True, True, False)), (8, 6, (True, True, False)),
                                        (5, 4, (False, True, False))])
def test_sparse_geometry_and_filtered_costs_match_dense_reference(nx, ny, pbc):
    lattice = Lattice(nx, ny, pbc=pbc)
    delta = lattice.delta(lattice.positions[:, None] - lattice.positions[None, :])
    dense = np.isclose(np.linalg.norm(delta, axis=2), lattice.bond)
    np.testing.assert_array_equal(lattice.edges, np.column_stack(np.where(np.triu(dense, 1))))
    for i in lattice.ids:
        np.testing.assert_array_equal(lattice.neighbors[i], np.flatnonzero(dense[i]))
    editable = tuple(range(1, len(dense)))
    sites = (1, 4)
    dense[0] = False
    dense[:, 0] = False
    costs = lattice.target_distances(editable, sites)
    np.testing.assert_equal(costs, shortest_path(dense, directed=False, unweighted=True)[:, sites])
    assert costs is lattice.target_distances(editable, sites)
    assert not {"adj", "hops"}.intersection(vars(lattice))
    assert not np.array_equal(costs, lattice.target_distances(lattice.ids, sites))


def test_exact_start_backtracks_out_of_dead_end():
    lattice = Lattice(4, 3)
    # 0 -> 1 dead-ends. The other arm is 0 -> 11 -> 10.
    editable = {0, 1, 10, 11}
    d = StructureDesign("Fork", 4, 3, (0,), protected=tuple(set(lattice.ids) - editable))
    task = episode_target(d, RunSettings(displacement=2), 0, lattice=lattice)
    assert task.initial == (10,)
    with pytest.raises(ValueError, match="displacement"):
        episode_target(d, RunSettings(displacement=3), 0, lattice=lattice)


@pytest.mark.parametrize("name,nx,ny,target,count,settings", [
    ("Fused hexagons", 6, 4, (38, 39, 40, 41, 42, 53, 54, 55, 56, 57), 10, RunSettings(5, 20, 35)),
    ("Letter H", 10, 5, (21, 24, 25, 28, 29, 32, 33, 48, 68, 88, 108, 128, 148, 161, 164, 165,
             168, 169, 172, 173), 20, RunSettings(9, 36, 63)),
    ("Silicon macrocycle", 8, 6, (34, 35, 55, 56, 57, 60, 61, 62, 63, 79, 80, 88, 89, 90, 103, 104, 111, 112,
            113, 128, 129, 130, 131, 134, 135, 136, 156, 157), 28, RunSettings(14, 56, 98)),
    ("UTK lettering", 26, 6, (29, 32, 33, 36, 37, 40, 41, 52, 76, 100, 125, 128, 129, 132, 133, 136, 137,
             209, 233, 257, 281, 292, 293, 296, 297, 300, 301, 304, 305, 329, 353, 377, 401,
             460, 461, 464, 465, 468, 469, 472, 473, 489, 492, 512, 513, 517, 533, 544, 556,
             569), 50, RunSettings(20, 80, 140)),
], ids=["fused-rings-10", "letter-h-20", "ring-28", "utk-50"])
def test_large_design_roundtrip_and_distances(name, nx, ny, target, count, settings, tmp_path):
    design = StructureDesign(name, nx, ny, target, protected=(0, 1), sensitive=(4, 5, 6))
    path = tmp_path / "structure.json"
    design.save(path)
    assert StructureDesign.load(path) == design
    assert len(design.target) == count
    with FabricationEnv(design, settings) as env:
        obs, info = env.reset(seed=31)
        assert obs["si_at_site"].sum() == count and info["initial_distance"] == settings.displacement
        before = obs["si_at_site"].copy()
        for controller in ("greedy", "planner"):
            assert obs["action_mask"][baseline(controller)(obs)]
        obs, _, _, _, info = env.step(baseline("greedy")(obs))
        assert info["distance"] == matching_distance(env.sim.target_costs, np.flatnonzero(obs["si_at_site"]))
        np.testing.assert_array_equal(before, env.reset(seed=31)[0]["si_at_site"])
        assert not {"adj", "hops"}.intersection(vars(env.lattice))


def test_full_endpoint_verification_across_block_boundary():
    lattice = Lattice(8, 4)
    permutation = np.random.default_rng(8).permutation(lattice.ids)
    positions = lattice.positions[permutation].copy()
    species = np.where(permutation % 4 == 1, 14, 6)
    np.testing.assert_array_equal(identify(lattice, positions, species), permutation)
    positions[65] = positions[3]
    with pytest.raises(ValueError, match="Ambiguous"):
        identify(lattice, positions, species)
    assert "adj" not in vars(lattice)
