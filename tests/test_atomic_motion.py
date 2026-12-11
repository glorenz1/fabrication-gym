import numpy as np
import pytest
from scipy.constants import atomic_mass, electron_volt
from fabrication_gym.physics.atomic_motion import AtomicMotion, MotionConfig, FS
from fabrication_gym.environments.lattice import Lattice


def specimen(**kwargs):
    l = Lattice()
    z = np.where(l.ids == 5, 14, 6)
    x = l.positions.copy()
    x[5, 2] += 0.6
    return AtomicMotion(x, z, l.box, MotionConfig(**kwargs), seed=31, relax=True)


def test_units_identity_force_gradient_and_kick():
    e = specimen()
    assert FS == pytest.approx(1e5 * np.sqrt(atomic_mass / electron_volt), rel=1e-7)
    assert e.mass_u[0] == 12.011 and e.mass_u[5] == 28.085
    x = e.snapshot()["unwrapped"].copy()
    idx = (5, 2)
    x[idx] += 0.05
    u, f = e.model.checked(x)
    eps = 1e-5
    x[idx] += eps
    plus = e.model.checked(x)[0]
    x[idx] -= 2 * eps
    assert f[idx] == pytest.approx(-(plus - e.model.checked(x)[0]) / (2 * eps), abs=1e-6)
    dv = np.array([0.01, 0.02, -0.03])
    snapshot = e.snapshot()
    assert e.kick(5, dv) == pytest.approx(0.5 * e.mass_u[5] * FS**2 * (dv @ dv))
    np.testing.assert_array_equal(snapshot["positions"], e.snapshot()["positions"])
    np.testing.assert_allclose(e.snapshot()["velocities"][5], dv)
    assert np.count_nonzero(e.snapshot()["velocities"]) == 3


def test_nve_energy_neighbors_unwrapped_and_restart(tmp_path):
    e = specimen(stride=1, dt_fs=0.25)
    e.kick(2, [0.0, 0.0, 0.025])
    z = e.species.copy()
    frames = [e.snapshot(), *e.advance(160)]
    total = np.array([f["kinetic_eV"] + f["potential_eV"] for f in frames])
    assert np.ptp(total) < 0.0005
    assert np.isfinite([f["forces"] for f in frames]).all()
    np.testing.assert_array_equal(z, e.species)
    fresh_e, fresh = e.model.checked(e.snapshot()["positions"])
    assert fresh_e == pytest.approx(e.energy, abs=1e-8)
    np.testing.assert_allclose(fresh, e.physical_force, atol=1e-8)
    e.advance(9, damping_fs=10, temperature=300)
    e.save(tmp_path / "state.npz")
    other = AtomicMotion.load(tmp_path / "state.npz")
    a = e.advance(15, damping_fs=10, temperature=300)[-1]
    b = other.advance(15, damping_fs=10, temperature=300)[-1]
    np.testing.assert_allclose(a["unwrapped"], b["unwrapped"], atol=1e-12)
    np.testing.assert_allclose(a["velocities"], b["velocities"], atol=1e-13)
    assert a["time_fs"] == b["time_fs"]


def test_open_height_and_continuous_periodic_image():
    l = Lattice()
    x = l.positions.copy()
    x[:, 0] += l.box[0] - x[0, 0] - 0.001
    x[:, 2] += l.box[2]
    velocities = np.tile([0.02, 0, 0], (len(x), 1))
    e = AtomicMotion(x, np.full(len(x), 6), l.box, velocities=velocities)
    before = e.snapshot()
    end = e.advance(4)[-1]
    assert end["positions"][0, 0] < 0.1 and before["positions"][0, 0] > l.box[0] - 1
    assert end["unwrapped"][0, 0] - before["unwrapped"][0, 0] == pytest.approx(0.04)
    assert end["positions"][0, 2] > l.box[2] and len(end["positions"]) == len(x)
    np.testing.assert_allclose(e.model.checked(x)[1], e.model.checked(x + l.box * [1, 1, 0])[1], atol=1e-9)


def test_restraint_gradient_updates_neighbors_without_moving_coordinates_directly(tmp_path):
    from fabrication_gym.physics.atomic_motion import restraint
    import jax
    import jax.numpy as jnp

    e = specimen(stride=1)
    x = np.asarray(e.state.position)
    pair = np.array([5, 6])
    centers = x[pair] + np.array([0.3, 0.05, -0.2])
    gradient = jax.grad(restraint)(jnp.asarray(x), pair, centers, 40.0, e.box)
    changed = np.flatnonzero(np.linalg.norm(gradient, axis=1) > 0)
    np.testing.assert_array_equal(changed, pair)
    np.testing.assert_allclose(-gradient[pair], 40 * (centers - x[pair]), atol=1e-12)
    old_reference = np.asarray(e.neighbors.reference)
    schedule = np.broadcast_to(centers, (41, 2, 3))
    e.advance(40, pair=pair, centers=schedule, springs=np.full(41, 40.0))
    assert np.max(abs(np.asarray(e.neighbors.reference) - old_reference)) > 0.1
    np.testing.assert_allclose(e.model.checked(e.snapshot()["positions"])[1], e.physical_force, atol=1e-9)
    e.save(tmp_path / "active.npz")
    with pytest.raises(ValueError, match="guidance removed"):
        AtomicMotion.load(tmp_path / "active.npz")
