"""CPU integration and fixed-cell relaxation. Public positions are Å, velocities Å/fs."""
import jax
import jax.numpy as jnp
from jax_md import simulate
import numpy as np
from scipy.optimize import minimize

from .geometry import Configuration, masses
from .potentials import Tersoff

from .units import FS, KB


def relax(configuration, force_tolerance=1e-4):
    """Optimize all 3N coordinates. Seed a nonplanar geometry before calling."""
    x, z, box = configuration
    model = Tersoff(z, box)

    def objective(flat):
        e, f = model.checked(flat.reshape(x.shape))
        return e, -f.ravel()

    opt = minimize(objective, np.ravel(x), method="L-BFGS-B", jac=True,
                   options=dict(gtol=force_tolerance/3, ftol=1e-15, maxiter=1500, maxls=40))
    if not opt.success or np.linalg.norm(opt.jac.reshape(-1, 3), axis=1).max() > force_tolerance:
        raise RuntimeError(f"Relaxation failed: {opt.message}, max component {abs(opt.jac).max()}")
    return Configuration(opt.x.reshape(x.shape) % box, z.copy(), box.copy())


class Simulation:
    """Stateful physical simulator. A failed advance leaves the last good state intact."""
    def __init__(self, ensemble="nvt", timestep_fs=0.5, temperature=300., damping_fs=100.,
                 capacity=12, pbc=(True, True, True), atom_masses_u=None):
        if ensemble not in ("nvt", "nve") or min(timestep_fs, damping_fs, temperature) <= 0:
            raise ValueError("Invalid ensemble, timestep, damping time or temperature")
        self.ensemble = ensemble
        self.timestep_fs = timestep_fs
        self.temperature = temperature
        self.damping_fs = damping_fs
        self.capacity = capacity
        self.atom_masses_u = atom_masses_u
        self.pbc = pbc

    def reset(self, seed, configuration, velocities=None):
        x, z, box = configuration
        self.species = np.array(z, copy=True)
        if np.shape(x) != (len(z), 3) or len(z) < 2:
            raise ValueError("Expected positions of at least two atoms")
        self.model = Tersoff(z, box, self.capacity, pbc=self.pbc)

        def shift(position, displacement, **kwargs):
            return self.model.wrap(position + displacement)

        def force(position, neighbor):
            current = self.model.update(position, neighbor)
            _, grad = self.model.evaluate(position, current)
            return -grad

        dt = self.timestep_fs / FS
        if self.ensemble == "nvt":
            self._initialize, self._step = simulate.nvt_langevin(
                force, shift, dt, KB*self.temperature, gamma=FS/self.damping_fs)
        else:
            self._initialize, self._step = simulate.nve(force, shift, dt)
        self._run = jax.jit(self._block, static_argnums=2)
        return self.restart(seed, x, velocities)

    def restart(self, seed, positions, velocities=None):
        """Start another trajectory with the same atom types, box and integrator."""
        x = self.model.wrap(jnp.asarray(positions, dtype=float))
        if x.shape != (len(self.species), 3):
            raise ValueError("Position count differs from the prepared model")
        self.model.checked(x)
        self.neighbors = self.model.allocate(x)
        mass = jnp.asarray(masses(self.species) if self.atom_masses_u is None else self.atom_masses_u)[:, None]
        thermal_key, velocity_key = jax.random.split(jax.random.PRNGKey(seed))
        if velocities is None:
            p = jax.random.normal(velocity_key, x.shape)*jnp.sqrt(KB*self.temperature*mass)
            p -= mass*p.sum(axis=0)/mass.sum()
        else:
            if np.shape(velocities) != x.shape or not np.isfinite(velocities).all():
                raise ValueError("Invalid velocities")
            p = jnp.asarray(velocities)*mass*FS
        self.state = self._initialize(thermal_key, x, kT=KB*self.temperature, mass=mass,
                                momenta=p, neighbor=self.neighbors)
        self.elapsed_steps = 0
        return self.get_observation()

    def move_to_basin(self, atom_ids, displacement):
        """Apply a calibrated basin displacement, refreshing forces and neighbors at fixed MD time."""
        x = self.model.wrap(self.state.position.at[np.asarray(atom_ids)].add(displacement))
        _, force = self.model.checked(x)
        neighbors = self.model.allocate(x)
        self.state = self.state.set(position=x, force=jnp.asarray(force))
        self.neighbors = neighbors
        return self.get_observation()

    def apply_velocity_kick(self, atom, delta_v_A_fs):
        """Add an impulse at fixed position and return the kinetic-energy change (eV)."""
        dv = np.asarray(delta_v_A_fs, dtype=float)
        if dv.shape != (3,) or not np.isfinite(dv).all():
            raise ValueError("Expected a finite three-component velocity in Å/fs")
        mass = float(self.state.mass[atom, 0])
        momentum = self.state.momentum
        dp = mass * FS * dv
        delta_ke = np.dot(np.asarray(momentum[atom]) + 0.5 * dp, dp) / mass
        self.state = self.state.set(momentum=momentum.at[atom].add(dp))
        return float(delta_ke)

    def _block(self, state, neighbors, count):
        def one_step(carry, _):
            state, nbr = carry
            state = self._step(state, neighbor=nbr)
            nbr = self.model.update(state.position, nbr)
            finite = (jnp.isfinite(state.position).all() & jnp.isfinite(state.momentum).all()
                      & jnp.isfinite(state.force).all())
            total = None
            if self.ensemble == "nve":
                total = self.model.energy(state.position, nbr) + jnp.sum(state.momentum**2/state.mass)/2
                finite &= jnp.isfinite(total)
            return (state, nbr), (nbr.overflow, finite, total)
        return jax.lax.scan(one_step, (state, neighbors), None, length=count)

    def advance_md(self, num_steps):
        if not isinstance(num_steps, (int, np.integer)) or num_steps < 0:
            raise ValueError("num_steps must be a nonnegative integer")
        if num_steps:
            (state, nbr), (overflow, finite, total) = self._run(self.state, self.neighbors, num_steps)
            if np.any(overflow):
                raise OverflowError("Neighbor list overflow during MD")
            if not np.all(finite):
                raise FloatingPointError("Nonfinite MD state")
            self.last_energies = None if total is None else np.asarray(total)
            self.state, self.neighbors = state, nbr
            self.elapsed_steps += num_steps
        return self.get_observation()

    def get_positions(self):
        return np.array(self.state.position)

    def get_species(self):
        return self.species.copy()

    def get_forces(self):
        return np.array(self.state.force)

    def get_potential_energy(self):
        return float(self.model.evaluate(self.state.position, self.neighbors)[0])

    def get_observation(self):
        s = self.state
        p = s.momentum - s.mass*s.momentum.sum(axis=0)/s.mass.sum()
        return dict(positions=self.get_positions(), species=self.get_species(),
                    velocities=np.asarray(s.momentum/s.mass/FS), forces=self.get_forces(),
                    time_fs=self.elapsed_steps*self.timestep_fs,
                    potential_eV=self.get_potential_energy(),
                    kinetic_eV=float(jnp.sum(s.momentum**2/s.mass)/2),
                    temperature_K=float(jnp.sum(p**2/s.mass)/((3*len(p)-3)*KB)))
