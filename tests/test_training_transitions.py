import numpy as np
import pytest

from fabrication_gym.physics.geometry import masses
from fabrication_gym.environments.lattice import Lattice, generate_target
from fabrication_gym.simulation.training_transitions import ExchangeRates, Transitions, identify


def test_exclusive_outcomes_and_clash_check():
    rng = np.random.default_rng(21)
    rates = ExchangeRates((0,1,0), (1,0,0))
    assert [rates.draw(rng, i) for i in range(3)] == ["damage","exchange","miss"]
    with pytest.raises(ValueError):
        ExchangeRates((.9,1,1),(.2,0,0))
    lat = Lattice()
    bad = lat.positions.copy()
    bad[1] = bad[0]
    with pytest.raises(ValueError):
        identify(lat,bad)


def test_hybrid_atom_ids_masses_forces_and_short_md():
    lattice = Lattice()
    t = generate_target(lattice, seed=9)
    rng = np.random.default_rng(1)
    tr = Transitions(lattice,"hybrid",3)
    tr.reset(t,rng,12)
    si = 0
    c, = np.flatnonzero(tr.site_of_atom == t.sites[0])
    expected = tr.site_of_atom.copy()
    expected[[si,c]] = expected[[c,si]]
    tr.apply(si,t.sites[0],0,rng,ExchangeRates())
    assert tr.verify() and tr.last_relaxation_fs == .75
    np.testing.assert_array_equal(tr.site_of_atom, expected)
    np.testing.assert_array_equal(tr.sim.state.mass[:,0], masses(tr.species))
    np.testing.assert_allclose(tr.forces,tr.sim.model.checked(tr.positions)[1],atol=1e-8)
    assert np.isfinite(tr.forces).all()
    assert not np.array_equal(tr.positions,lattice.positions[expected])




def test_physical_preparation_recognizes_relaxed_si_si_bond():
    lattice = Lattice()
    t = generate_target(lattice, 3, 16000, "test", "pair")
    tr = Transitions(lattice, "physical")
    tr.reset(t,np.random.default_rng(1),12)
    assert set(tr.site_of_atom[:2]) == set(t.initial)
    length = np.linalg.norm(lattice.delta(tr.positions[1] - tr.positions[0]))
    assert length > lattice.bond*(1+np.sqrt(3))/2
    np.testing.assert_array_equal(identify(lattice,tr.positions,tr.species), tr.site_of_atom)
    tr.close()
