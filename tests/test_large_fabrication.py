"""Regression checks for lazy graph storage, exact starts and release metrics."""
from pathlib import Path
import json

import numpy as np
import pytest
from scipy.sparse.csgraph import shortest_path

from graphene_rl import CustomFabricationEnv, RunSettings, StructureDesign
from graphene_rl.design import episode_target
from graphene_rl.participants import baseline
from graphene_rl.target_generator import Lattice, matching_distance
from graphene_rl.training_transitions import identify

ROOT = Path(__file__).resolve().parents[1]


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


@pytest.mark.parametrize("name,count", [("fused-rings", 10), ("letter-h", 20), ("ring", 28), ("utk", 50)])
def test_large_design_roundtrip_and_distances(name, count):
    folder = ROOT / "examples" / "large" / name
    design = StructureDesign.load(folder / "structure.json")
    settings = RunSettings(**json.loads((folder / "declaration.json").read_text())["settings"])
    assert len(design.target) == count
    with CustomFabricationEnv(design, settings) as env:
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
