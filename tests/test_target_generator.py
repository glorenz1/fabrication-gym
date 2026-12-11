from dataclasses import replace
import numpy as np
import pytest
from fabrication_gym.environments.lattice import Lattice, generate_target, match, split_for, TargetStructure


def test_seeded_targets_holdout_and_exact_pattern_shapes():
    lat = Lattice()
    for level in range(1,6):
        for split in ("train","test"):
            for i in range(6):
                pattern = ("line","L")[i%2] if level >= 4 else None
                t = generate_target(lat, level, i, split, pattern)
                assert t == generate_target(lat, level, i, split, pattern)
                assert split_for(t.sites) == split and t.occupancy(lat).sum() == len(t.initial)
                assert set(t.initial) != set(t.sites)
                assert TargetStructure.from_dict(t.as_dict()) == t
                lat.validate(t)
                if pattern:
                    p = t.positions(lat)
                    angles = [np.dot(lat.delta(p[j-1]-p[j]),lat.delta(p[(j+1)%3]-p[j])) for j in range(3)]
                    if pattern == "L":
                        assert np.min(np.abs(angles)) < 1e-10
                    else:
                        # Test the middle site. The two ends can be half a periodic cell apart.
                        assert any(np.allclose(lat.delta(p[j-1]-p[j]), -lat.delta(p[(j+1)%3]-p[j]))
                                   for j in range(3))


def test_assignment_permutation_region_and_constraints():
    lat = Lattice()
    t = generate_target(lat, 4, 1)
    assert match(lat.hops,t.sites[::-1],t.sites)[0] == 0
    assert match(lat.hops,t.initial,t.sites)[0] == match(lat.hops,t.initial[::-1],t.sites)[0]
    t = generate_target(lat, 1, 2)
    with pytest.raises(ValueError):
        lat.validate(replace(t, initial=t.sites))
    with pytest.raises(ValueError, match="unreachable"):
        lat.validate(replace(t, initial=(0,), sites=(10,), editable=(0,10)))
    with pytest.raises(ValueError, match="Bond constraints"):
        lat.validate(replace(t, forbidden_bonds=((0,int(lat.neighbors[0,0])),)))
