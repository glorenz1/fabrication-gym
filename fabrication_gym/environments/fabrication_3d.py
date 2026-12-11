"""Coordinate-goal C/Si fabrication under a stationary or drifting spatial electron probe."""
from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from fabrication_gym.physics.geometry import Configuration, masses
from fabrication_gym.physics.units import FS
from fabrication_gym.physics.beam_model import BeamModel, ELEMENTARY_CHARGE_C, max_recoil_eV
from fabrication_gym.physics.probe import ElasticCollisions, ScanningProbe
from fabrication_gym.evaluation.rewards import RewardWeights
from .structure import StructureGoal


class Fabrication3DEnv(gym.Env):
    """Actions select a laboratory aim point, dwell level and incident direction.

    Full timing integrates each dwell to MD timestep precision. Accelerated timing
    bounds the MD work per free-flight or probe slice and reports omitted idle time.
    Goal completion requires a beam-off hold with intact target topology. If a
    ScanningProbe is supplied, it sets current, dwell, spot and angular resolution;
    BeamModel sets the electron energy. A legacy BeamModel alone uses its original
    on-axis fluence and the carbon-equivalent angular resolution. Pass an ADFCamera
    for image observations and imaging dose; omitting it gives diagnostic MD state.
    An optional ASE calculator supplies independent forces for other materials;
    supply structural bond cutoffs (Å) for each pair when using other elements.
    """

    def __init__(self, configuration, targets, *, directions=((0., 0., 1.),),
                 pbc=(True, True, False), beam=None, tolerance_A=0.35, max_steps=30,
                 md_steps=160, timestep_fs=0.5, trajectory_stride=None,
                 probe=None, aim_points_A=None, time_mode="accelerated", hold_steps=160,
                 target_coordination=None, required_bonds=(), forbidden_bonds=(), weights=None, thermal_paths=(),
                 calculator=None, bond_cutoffs=None, temperature_K=300., ensemble="nvt", camera=None,
                 atom_masses_u=None, harmonic_force_constants=None, transport=None):
        super().__init__()
        x, z, box = configuration
        x, z, box = np.array(x, float), np.array(z), np.array(box, float)
        if z.ndim != 1 or len(z) < 2 or x.shape != (len(z), 3) or not np.isfinite(x).all():
            raise ValueError("Expected finite 3D positions and matching atomic numbers")
        if z.dtype.kind not in "iu" or np.any((z < 1) | (z > 118)):
            raise ValueError("Expected integer atomic numbers from 1 to 118")
        if calculator is None:
            self.mass_u = masses(z)
        else:
            from ase.data import atomic_masses
            self.mass_u = atomic_masses[z]
        if atom_masses_u is not None:
            custom = np.asarray(atom_masses_u, dtype=float)
            if custom.shape != z.shape or not np.isfinite(custom).all() or np.any(custom <= 0):
                raise ValueError("Supply one positive isotope mass per atom")
            self.mass_u = custom.copy()
        self.hessian = None
        if harmonic_force_constants is not None:
            h = np.asarray(harmonic_force_constants, float)
            if h.shape != (x.size, x.size) or not np.isfinite(h).all() or not np.allclose(h, h.T):
                raise ValueError("Expected symmetric Cartesian force constants in eV/Å²")
            self.hessian = h.copy()
        if not np.isfinite(temperature_K) or temperature_K <= 0:
            raise ValueError("Temperature must be positive and finite")
        if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
            raise ValueError("Expected three positive finite orthorhombic box lengths")
        self.initial = Configuration(x, z.astype(np.int32), box)
        self.pbc = np.array(pbc)
        if self.pbc.shape != (3,) or self.pbc.dtype != bool:
            raise ValueError("pbc must contain three booleans")
        if not targets or any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(z) for i in targets):
            raise ValueError("Targets must map existing atom IDs to 3D coordinates")
        self.goal_ids = np.array(sorted(targets), np.int32)
        self.goals = np.array([targets[i] for i in self.goal_ids], float)
        if self.goals.shape != (len(targets), 3) or not np.isfinite(self.goals).all():
            raise ValueError("Expected one finite x, y, z goal per target")
        self.directions = np.array(directions, float)
        if self.directions.ndim != 2 or self.directions.shape[1] != 3 or not len(self.directions):
            raise ValueError("Expected a nonempty sequence of 3D beam directions")
        norms = np.linalg.norm(self.directions, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Beam directions must be finite and nonzero")
        self.directions /= norms
        for value in (max_steps, md_steps, hold_steps, trajectory_stride if trajectory_stride is not None else 1):
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError("Expected positive integer step counts")
        if not np.isfinite([tolerance_A, timestep_fs]).all() or min(tolerance_A, timestep_fs) <= 0:
            raise ValueError("Tolerance and timestep must be positive and finite")
        self.beam = BeamModel() if beam is None else beam
        self.transport = transport
        self.camera = camera
        self._imaging = False
        if camera is not None and aim_points_A is None:
            aim_points_A = camera.aim_points(box, np.median(x[:, 2]))
        self.aim_points = np.array(x if aim_points_A is None else aim_points_A, float)
        if (self.aim_points.ndim != 2 or self.aim_points.shape[1:] != (3,) or not len(self.aim_points)
                or not np.isfinite(self.aim_points).all()):
            raise ValueError("Expected a nonempty list of finite 3D probe aim points")
        if time_mode not in ("accelerated", "full"):
            raise ValueError("time_mode must be 'full' or 'accelerated'")
        self.thermal_paths = tuple(thermal_paths)
        if any(max(path.atom_ids) >= len(z) for path in self.thermal_paths):
            raise ValueError("Thermal path references a missing atom")
        self.time_mode = time_mode
        self.hold_steps = hold_steps
        self.weights = weights if weights is not None else RewardWeights()
        self.structure = StructureGoal(self.initial, self.pbc, self.goal_ids, target_coordination,
                                       required_bonds, forbidden_bonds, bond_cutoffs)
        self.probe = probe if probe is not None else ScanningProbe()
        if probe is None and beam is not None:
            # Preserve a caller's prescribed on-axis fluence. Convert the old C recoil
            # resolution to a common angular resolution, also applicable to Si.
            area = 2*np.pi*self.probe.fwhm_A**2 / (8*np.log(2))
            electrons = beam.fluence_per_unit_e_A2 * area
            xmin = min(1., beam.cutoff_eV / max_recoil_eV(beam.beam_keV, 12.))
            angle = np.rad2deg(2*np.arcsin(np.sqrt(xmin)))
            if electrons:
                dwell = electrons * ELEMENTARY_CHARGE_C / (self.probe.current_pA * 1e-12)
                self.probe = replace(self.probe, dwell_s_per_unit=dwell, min_angle_deg=angle)
            else:
                self.probe = replace(self.probe, current_pA=0., min_angle_deg=angle)
        self.tolerance_A = tolerance_A
        self.max_steps = max_steps
        self.md_steps = md_steps
        self.trajectory_stride = trajectory_stride
        if calculator is None:
            from fabrication_gym.physics.dynamics import Simulation
            self.sim = Simulation(timestep_fs=timestep_fs, pbc=self.pbc, temperature=temperature_K, ensemble=ensemble,
                                  atom_masses_u=self.mass_u)
        else:
            from fabrication_gym.physics.ase_dynamics import ASEDynamics
            self.sim = ASEDynamics(calculator, timestep_fs, self.pbc, temperature=temperature_K, ensemble=ensemble,
                                  atom_masses_u=self.mass_u)
        self.action_space = spaces.MultiDiscrete([len(self.aim_points), 3, len(norms)])
        self.observation_space = spaces.Dict({
            "positions_A": spaces.Box(-np.inf, np.inf, x.shape, dtype=np.float64),
            "velocities_A_fs": spaces.Box(-np.inf, np.inf, x.shape, dtype=np.float64),
            "forces_eV_A": spaces.Box(-np.inf, np.inf, x.shape, dtype=np.float64),
            "atomic_numbers": spaces.Box(1, 118, z.shape, dtype=np.int32),
            "goal_atom_ids": spaces.Box(0, len(z)-1, self.goal_ids.shape, dtype=np.int32),
            "goal_positions_A": spaces.Box(-np.inf, np.inf, self.goals.shape, dtype=np.float64),
            "remaining_actions": spaces.Discrete(max_steps + 1),
            "experiment_time_s": spaces.Box(0., np.inf, shape=(), dtype=np.float64),
        })
        if camera is not None:
            self.detector_sigma = camera.cross_sections(self.beam.beam_keV, self.mass_u, z)
            goal = camera.project(self.goals, z[self.goal_ids], box, self.pbc)
            self.goal_image = (goal / max(goal.max(), np.finfo(float).tiny)).astype(np.float32)
            self.observation_space = spaces.Dict({
                "adf_counts": spaces.Box(0, np.iinfo(np.int32).max, camera.pixels, dtype=np.int32),
                "goal_image": spaces.Box(0., 1., camera.pixels, dtype=np.float32),
                "remaining_actions": self.observation_space["remaining_actions"],
                "experiment_time_s": self.observation_space["experiment_time_s"],
            })
        self.last_trajectory = []
        self.last_action = None
        self._done = True

    @classmethod
    def from_atoms(cls, atoms, targets, **settings):
        """Use an ASE Atoms specimen, its boundary flags and attached force calculator."""
        if not atoms.cell.orthorhombic or np.any(np.diag(atoms.cell) <= 0):
            raise ValueError("The instrument field requires a positive axis-aligned orthorhombic cell")
        settings.setdefault("pbc", atoms.pbc.copy())
        settings.setdefault("calculator", atoms.calc)
        settings.setdefault("atom_masses_u", atoms.get_masses())
        conf = Configuration(atoms.positions.copy(), atoms.numbers.copy(), np.diag(atoms.cell).copy())
        env = cls(conf, targets, **settings)
        if settings["calculator"] is not None:
            env.sim.template = atoms.copy()
        return env

    def _distances(self, md):
        delta = md["positions"][self.goal_ids] - self.goals
        box = self.initial.box
        delta -= self.pbc * box * np.rint(delta / box)
        return np.linalg.norm(delta, axis=1)

    def _observation(self, md):
        if self.camera is not None:
            return dict(adf_counts=self.image_counts.copy(), goal_image=self.goal_image.copy(),
                        experiment_time_s=np.array(self.clock_s), remaining_actions=self.max_steps-self.steps)
        return dict(positions_A=md["positions"].copy(), velocities_A_fs=md["velocities"].copy(),
                    forces_eV_A=md["forces"].copy(), atomic_numbers=md["species"].copy(),
                    goal_atom_ids=self.goal_ids.copy(), goal_positions_A=self.goals.copy(),
                    remaining_actions=self.max_steps - self.steps,
                    experiment_time_s=np.array(self.clock_s))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        md_seed = int(self.np_random.integers(2**31))
        positions = self.initial.positions
        velocity = None
        if self.hessian is not None:
            from ase import units
            from ase.md.velocitydistribution import phonon_harmonics
            disp, speed = phonon_harmonics(self.hessian, self.mass_u, temperature_K=self.sim.temperature,
                                           quantum=True, rng=self.np_random.random)
            if not np.isfinite(disp).all() or not np.isfinite(speed).all():
                raise ValueError("Harmonic preparation requires a stable, relaxed crystal")
            positions = positions + disp
            velocity = speed * units.fs
        if hasattr(self, "md"):
            md = self.sim.restart(md_seed, positions, velocities=velocity)
        else:
            md = self.sim.reset(md_seed, self.initial._replace(positions=positions), velocities=velocity)
        self.steps = 0
        self.clock_s = 0.
        self.total_electrons = 0.
        self._remainder_fs = 0.
        self.md = md
        self.last_trajectory = []
        self.last_action = None
        self._done = False
        if self.camera is not None:
            self.camera_rng = np.random.default_rng(self.np_random.integers(2**63))
            self.aim = self.aim_points[0]
            self._acquire()
            self.last_trajectory = []
            self.distances = self._distances(self.md)
            return self._observation(self.md), self._instrument_info()
        self.distances = self._distances(md)
        return self._observation(md), dict(goal_distances_A=self.distances.copy(), md_time_fs=0.)

    def _focus(self, time_s):
        return self.aim + np.asarray(self.probe.drift_A_s) * time_s

    def _record(self, phase, hit=-1):
        if self.trajectory_stride is not None:
            self.last_trajectory.append(dict(time_fs=self.md["time_fs"], experiment_time_s=self.clock_s,
                                             phase=("imaging" if self._imaging else phase), hit_atom=hit, focus_A=self._focus(self.clock_s),
                                             positions_A=self.md["positions"].copy(),
                                             velocities_A_fs=self.md["velocities"].copy()))

    def _wait(self, seconds, *, idle=False, verification=False):
        # Carry fractions of a timestep across events; never round every gap upwards.
        start = self.clock_s
        residual = self._remainder_fs
        elapsed = seconds*1e15 + residual
        dt = self.sim.timestep_fs
        steps = int(np.floor(elapsed/dt + 1e-10))
        self._remainder_fs = max(0., elapsed - steps*dt)
        integrated = 0 if idle else steps
        stride = self.trajectory_stride or self.md_steps
        done = 0
        while done < integrated:
            block = min(stride, integrated-done)
            self.md = self.sim.advance_md(block)
            done += block
            self.clock_s = start + min(seconds, max(0., done*dt-residual)*1e-15)
            self._record("beam-off" if verification else "dynamics")
        self.clock_s = start + seconds
        return (steps-integrated) * dt * 1e-15

    def _kernel(self, axis):
        return ElasticCollisions(self.beam.beam_keV, axis, self.mass_u, self.initial.species,
                                 self.md["velocities"])

    def _instrument_info(self):
        return dict(experiment_time_s=self.clock_s, total_incident_electrons=self.total_electrons,
                    imaging_electrons=self.camera.electron_rate*self.camera.duration_s,
                    imaging_time_s=self.camera.duration_s, image_end_s=self.image_end_s)

    def _acquire(self):
        self._image_mean = np.zeros(self.camera.pixels)
        self._imaging = True
        try:
            events = self._irradiate(np.array([0., 0., 1.]), self.camera.duration_s)
        finally:
            self._imaging = False
        self.image_end_s = self.clock_s
        self.image_counts = self.camera_rng.poisson(self._image_mean).clip(0, np.iinfo(np.int32).max).astype(np.int32)
        self.total_electrons += self.camera.electron_rate*self.camera.duration_s
        return events

    def _irradiate(self, axis, duration):
        # Piecewise-constant hazard, refreshed at every impact and slice boundary.
        xmin = np.sin(np.deg2rad(self.probe.min_angle_deg)/2)**2
        loss_min = np.sin(self.probe.convergence_mrad / 2000)**2
        local_fluence = np.zeros(len(self.mass_u))
        hit_ids, energies, changes, times = [], [], [], []
        skipped = 0.
        thermal_events = []
        relaxation_s = self.md_steps*self.sim.timestep_fs*1e-15
        since_start = 0.
        start = self.clock_s
        for endpoint in np.linspace(0, duration, self.probe.slices+1)[1:]:
            relax_until = since_start + relaxation_s
            while since_start < endpoint:
                span = endpoint - since_start
                idle = self.time_mode == "accelerated" and since_start >= relax_until
                if not idle:
                    window = relaxation_s if self.time_mode == "full" else relax_until - since_start
                    span = min(span, window)
                kernel = self._kernel(axis)
                focus = self._focus(start + since_start + span/2)
                if self._imaging:
                    flux = self.camera.raster_flux(self.md["positions"], self.initial.box, self.pbc)
                elif self.transport is not None:
                    flux = self.transport.flux(self.md["positions"], self.initial.species, focus, axis,
                                               self.initial.box, self.pbc, self.beam.beam_keV, self.probe)
                else:
                    flux, _ = self.probe.flux(self.md["positions"], focus, axis, self.initial.box,
                                              self.pbc, kernel.cross_section(loss_min))
                rates = flux * kernel.cross_section(xmin)
                if idle and self.thermal_paths:
                    path_rates = [p.rate(self.md["positions"], self.initial.box, self.pbc, self.sim.temperature)
                                  for p in self.thermal_paths]
                    rates = np.concatenate((rates, path_rates))
                total = rates.sum()
                waiting = self.np_random.exponential(1/total) if total > 0 else np.inf
                gap = min(waiting, span)
                if self._imaging:
                    image = self.camera.project(self.md["positions"], self.detector_sigma, self.initial.box, self.pbc)
                    self._image_mean += image * (self.camera.electron_rate * gap / self._image_mean.size)
                local_fluence += flux * gap
                skipped += self._wait(gap, idle=idle)
                since_start += gap
                if waiting >= span:
                    continue
                atom = int(self.np_random.choice(len(rates), p=rates/total))
                relax_until = since_start + relaxation_s
                if atom >= len(self.mass_u):
                    path = self.thermal_paths[atom - len(self.mass_u)]
                    delta = np.subtract(path.final_A, path.initial_A, dtype=float)
                    delta -= self.pbc * self.initial.box * np.rint(delta / self.initial.box)
                    self.md = self.sim.move_to_basin(path.atom_ids, delta)
                    self._record("thermal-jump")
                    thermal_events.append((path.name, float(since_start)))
                    continue
                dv = self._kernel(axis).sample(self.np_random, atom, xmin)
                changes.append(self.sim.apply_velocity_kick(atom, dv))
                energies.append(float(0.5 * self.mass_u[atom] * FS**2 * np.dot(dv, dv)))
                hit_ids.append(atom)
                times.append(float(since_start))
                self.md = self.sim.get_observation()
                self._record("kick", atom)
        return dict(local_fluence_e_A2=local_fluence, skipped_idle_s=skipped, thermal_events=tuple(thermal_events),
                    applied_hits=len(hit_ids), hit_atom_ids=tuple(hit_ids), hit_times_s=tuple(times),
                    recoil_energies_eV=tuple(energies), kinetic_changes_eV=tuple(changes))

    def _assess(self):
        self.distances = self._distances(self.md)
        neighbors, damage, topology = self.structure.evaluate(self.md["positions"])
        eligible = bool(np.all(self.distances <= self.tolerance_A) and topology and not damage.any())
        return eligible, neighbors, damage

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset before taking an action")
        if not self.action_space.contains(action) or not np.issubdtype(np.asarray(action).dtype, np.integer):
            raise ValueError("Expected integer indices for aim point, dwell and direction")
        point, level, direction_id = map(int, action)
        self._done = True
        self.aim = self.aim_points[point]
        axis = self.directions[direction_id]
        units = level + 1
        duration = units*self.probe.dwell_s_per_unit
        self.last_trajectory = []
        self.last_action = None
        self._record("start")
        before = self.distances.mean()
        start_s = self.clock_s
        events = self._irradiate(axis, duration)
        self._record("dwell-end")
        imaging = self._acquire() if self.camera is not None else None
        reached, initial_neighbors, damage = self._assess()
        hold = 0
        while reached and hold < self.hold_steps:
            self._wait(self.sim.timestep_fs*1e-15, verification=True)
            hold += 1
            eligible, neighbors, damage = self._assess()
            reached = eligible and neighbors == initial_neighbors
        self.steps += 1
        truncated = self.steps >= self.max_steps and not reached
        self._done = reached or truncated
        electrons = self.probe.current_pA * 1e-12 * duration / ELEMENTARY_CHARGE_C
        self.total_electrons += electrons
        dose_cost = electrons + (self._instrument_info()["imaging_electrons"] if imaging is not None else 0.)
        terms = dict(progress=float(self.weights.progress * (before-self.distances.mean())),
                     completion=self.weights.completion * reached,
                     exposure=-self.weights.exposure * dose_cost / 1e6,
                     damage=-self.weights.damage * int(damage.sum()))
        waist2 = self.probe.fwhm_A**2/(8*np.log(2))
        info = dict(aim_index=point, aim_A=self.aim.copy(), direction=axis.copy(), beam_keV=self.beam.beam_keV,
                    exposure_units=units, fluence_e_A2=electrons/(2*np.pi*waist2) if self.transport is None else None,
                    incident_electrons=electrons,
                    total_incident_electrons=self.total_electrons, dwell_s=duration, experiment_start_s=start_s, experiment_time_s=self.clock_s,
                    md_time_fs=self.md["time_fs"], hold_steps_completed=hold, reward_terms=terms,
                    damaged_atom_ids=tuple(np.flatnonzero(damage).tolist()),
                    goal_distances_A=self.distances.copy(), reached_target=reached, **events)
        if imaging is not None:
            info.update(self._instrument_info(), imaging_events=imaging)
        self.last_action = info.copy()
        if imaging is not None:
            info = dict(**self._instrument_info(), aim_index=point, dwell_s=duration,
                        incident_electrons=electrons, beam_keV=self.beam.beam_keV)
        return self._observation(self.md), float(sum(terms.values())), reached, truncated, info
