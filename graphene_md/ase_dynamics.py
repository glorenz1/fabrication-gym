"""ASE force calculators in the same Å, fs and eV interface as the JAX simulator."""
import numpy as np
from ase import Atoms, units
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet


class ASEDynamics:
    def __init__(self, calculator, timestep_fs, pbc, temperature=300., ensemble="nvt", damping_fs=100., atom_masses_u=None):
        if ensemble not in {"nvt", "nve"} or min(timestep_fs, temperature, damping_fs) <= 0:
            raise ValueError("Invalid MD settings")
        self.template = None
        self.calculator = calculator
        self.atom_masses_u = atom_masses_u
        self.timestep_fs = timestep_fs
        self.pbc = pbc
        self.temperature = temperature
        self.ensemble = ensemble
        self.damping_fs = damping_fs

    def reset(self, seed, configuration, velocities=None):
        positions, species, box = configuration
        if self.template is None:
            self.atoms = Atoms(numbers=species, positions=positions, cell=box, pbc=self.pbc, masses=self.atom_masses_u)
        else:
            self.atoms = self.template.copy()
            self.atoms.set_pbc(self.pbc)
            self.atoms.set_masses(self.atom_masses_u)
        self.atoms.calc = self.calculator
        return self.restart(seed, positions, velocities)

    def restart(self, seed, positions, velocities=None):
        self.atoms.set_positions(positions)
        rng = np.random.default_rng(seed)
        m = self.atoms.get_masses()[:, None]
        if velocities is None:
            momentum = rng.normal(size=positions.shape) * np.sqrt(m * units.kB * self.temperature)
            self.atoms.set_momenta(momentum - m * momentum.sum(axis=0) / m.sum())
        else:
            self.atoms.set_velocities(np.asarray(velocities) / units.fs)
        dt = self.timestep_fs * units.fs
        if self.ensemble == "nve":
            self.integrator = VelocityVerlet(self.atoms, dt)
        else:
            self.integrator = Langevin(self.atoms, dt, temperature_K=self.temperature,
                friction=1 / (self.damping_fs * units.fs), fixcm=False, rng=rng)
        return self.get_observation()

    def get_observation(self):
        a = self.atoms
        forces = a.get_forces()
        energy = a.get_potential_energy()
        if not np.isfinite(energy) or not np.isfinite(forces).all():
            raise FloatingPointError("Calculator returned nonfinite energy or forces")
        return dict(positions=a.get_positions(wrap=True), species=a.numbers.copy(),
                    velocities=a.get_velocities() * units.fs, forces=forces,
                    potential_eV=energy, kinetic_eV=a.get_kinetic_energy(),
                    time_fs=self.integrator.nsteps * self.timestep_fs, temperature_K=a.get_temperature())

    def advance_md(self, num_steps):
        self.integrator.run(num_steps)
        return self.get_observation()

    def apply_velocity_kick(self, atom, delta_v_A_fs):
        p = self.atoms.get_momenta()
        m = self.atoms.get_masses()[atom]
        dp = m * np.asarray(delta_v_A_fs) / units.fs
        before = self.atoms.get_kinetic_energy()
        p[atom] += dp
        self.atoms.set_momenta(p)
        return float(self.atoms.get_kinetic_energy() - before)

    def move_to_basin(self, atom_ids, displacement):
        self.atoms.positions[list(atom_ids)] += displacement
        return self.get_observation()
