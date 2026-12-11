"""Gymnasium control of one substitutional Si in a fixed periodic site graph."""
from functools import lru_cache

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.sparse.csgraph import shortest_path

from fabrication_gym.physics.geometry import Configuration, create_graphene, masses, minimum_image
from fabrication_gym.physics.units import FS
from fabrication_gym.physics.beam_model import BeamModel
from fabrication_gym.evaluation.rewards import RewardWeights

@lru_cache(maxsize=1)
def _relaxed_specimen():
    from fabrication_gym.physics.dynamics import relax

    positions, species, box = create_graphene(bond_length=1.460601)
    species[39] = 14
    positions[39, 2] += 0.12
    return relax(Configuration(positions, species, box))


class GrapheneBeamEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(self, *, target_hops=4, max_steps=30, damage_limit=2, md_steps=160,
                 timestep_fs=0.5, beam=None, weights=None, render_mode=None):
        from fabrication_gym.physics.potentials import load_parameters
        from fabrication_gym.physics.dynamics import Simulation
        super().__init__()
        for name, value, minimum in (("target_hops", target_hops, 1), ("max_steps", max_steps, 1),
                                     ("damage_limit", damage_limit, 0), ("md_steps", md_steps, 1)):
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"Invalid {name}")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Supported render mode is rgb_array")
        self.render_mode = render_mode
        self.target_hops, self.max_steps = target_hops, max_steps
        self.damage_limit, self.md_steps = damage_limit, md_steps
        self.beam = BeamModel() if beam is None else beam
        self.weights = RewardWeights() if weights is None else weights
        self.lattice = create_graphene(bond_length=1.460601)
        self.initial = Configuration(*(a.copy() for a in _relaxed_specimen()))
        if not np.array_equal(self.initial.box, self.lattice.box):
            raise ValueError("Checkpoint and lattice cells disagree")
        x = self.lattice.positions
        distances = np.linalg.norm(minimum_image(x[:, None] - x, self.lattice.box), axis=-1)
        graph = np.isclose(distances, 1.460601)
        if not np.all(graph.sum(axis=1) == 3):
            raise ValueError("Expected three neighbors per site")
        self.neighbors = np.where(graph)[1].reshape(-1, 3)
        paths = shortest_path(graph, directed=False, unweighted=True)
        if not np.isfinite(paths).all():
            raise ValueError("Disconnected graphene graph")
        self.hops = paths.astype(int)
        self._si_atom, = np.flatnonzero(self.initial.species == 14)
        if not np.any(self.hops[self._si_atom] == target_hops):
            raise ValueError("Target separation is outside the graph")
        # The outer pair cutoff of the same Tersoff potential used in MD.
        types = (self.initial.species == 14).astype(int)
        pair = load_parameters()[types[:, None], types[None, :], types[None, :]]
        self.bond_cutoffs = pair[..., 10] + pair[..., 11]
        self.sim = Simulation(timestep_fs=timestep_fs)
        self.action_space = spaces.Discrete(9)
        diameter = int(self.hops.max())
        # Current and target site, current hops, hops via each neighbor, steps, dose, damage.
        high = [95, 95, diameter, diameter, diameter, diameter, max_steps, 3*max_steps, max_steps]
        self.observation_space = spaces.Box(np.zeros(9, np.int32), np.array(high, np.int32), dtype=np.int32)
        self._initialized = False
        self._done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = {} if options is None else options
        eligible = np.flatnonzero(self.hops[self._si_atom] == self.target_hops)
        target = options.get("target_site")
        if target is None:
            target = self.np_random.choice(eligible)
        if not isinstance(target, (int, np.integer)) or target not in eligible:
            raise ValueError("target_site must have the configured start distance")
        if seed is not None:
            self.action_space.seed(seed)
        md_seed = int(self.np_random.integers(2**31))
        if self._initialized:
            self.sim.restart(md_seed, self.initial.positions)
        else:
            self.sim.reset(md_seed, self.initial)
            self._initialized = True
        self.atom_at_site = np.arange(len(self.initial.species))
        self.undercoordinated = self.coordination(self.initial.positions) < 3
        self.site_xy = self.lattice.positions[:, :2].copy()
        self.si_site, self.target_site = int(self._si_atom), int(target)
        self.steps = self.total_exposure = self.damage_events = 0
        self.selected_site = self.selected_carbon_atom = None
        self._done = False
        self._check_state()
        return self._observation(), self._info()

    @property
    def positions(self):
        return self.sim.get_positions()[self.atom_at_site]

    @property
    def forces(self):
        return self.sim.get_forces()[self.atom_at_site]

    @property
    def species(self):
        return self.sim.get_species()[self.atom_at_site]

    @property
    def site_masses(self):
        return np.asarray(self.sim.state.mass).ravel()[self.atom_at_site]

    @property
    def distance(self):
        return int(self.hops[self.si_site, self.target_site])

    def _check_state(self):
        if (not np.array_equal(np.sort(self.atom_at_site), np.arange(96))
                or not np.array_equal(np.flatnonzero(self.species == 14), [self.si_site])
                or not np.array_equal(self.site_masses, masses(self.species))):
            raise RuntimeError("Inconsistent lattice occupancy or nuclear masses")
        if self.sim.neighbors.overflow:
            raise OverflowError("Neighbor-list overflow")
        self.potential_eV = self.sim.get_potential_energy()
        if not (np.isfinite(self.potential_eV) and np.isfinite(self.forces).all()
                and np.isfinite(self.positions).all()):
            raise FloatingPointError("Nonfinite atomistic state")

    def _observation(self):
        return np.array([self.si_site, self.target_site, self.distance,
                         *self.hops[self.neighbors[self.si_site], self.target_site],
                         self.steps, self.total_exposure, self.damage_events], dtype=np.int32)

    def _info(self):
        return dict(si_site=self.si_site, target_site=self.target_site, distance=self.distance,
                    selected_site=self.selected_site, exposures=self.steps, exposure_units=self.total_exposure,
                    damage_events=self.damage_events, potential_eV=self.potential_eV,
                    md_steps=self.sim.elapsed_steps, neighbor_overflow=bool(self.sim.neighbors.overflow))

    def coordination(self, positions, box=None):
        delta = minimum_image(positions[:, None] - positions, self.initial.box if box is None else box)
        bonded = np.sum(delta ** 2, axis=-1) < self.bond_cutoffs ** 2
        np.fill_diagonal(bonded, False)
        return bonded.sum(axis=1)

    def projected_sites(self, positions, previous_occupancy):
        """Project atom coordinates onto periodic sites after correcting sheet drift."""
        xy = positions[:, :2]
        reference = self.lattice.positions[:, :2]
        box = self.initial.box[:2]
        # Follow translation of the sheet using the previous site assignment.
        drift = np.median(minimum_image(xy[previous_occupancy] - reference, box), axis=0)
        site_xy = (reference + drift) % box
        delta = minimum_image(xy[:, None] - site_xy, box)
        site_of_atom = np.argmin(np.sum(delta ** 2, axis=-1), axis=1)
        return site_xy, site_of_atom

    def _read_lattice(self):
        """Update site identities only if each lattice site has one projected nucleus."""
        positions = self.sim.get_positions()
        coord = self.coordination(positions)
        undercoordinated = coord < 3
        damaged = bool(np.any(undercoordinated & ~self.undercoordinated))
        self.undercoordinated = undercoordinated
        detached = bool(np.any(coord == 0))

        self.site_xy, site_of_atom = self.projected_sites(positions, self.atom_at_site)
        resolved = not detached and len(np.unique(site_of_atom)) == len(positions)
        if resolved:
            self.atom_at_site = np.argsort(site_of_atom)
            self.si_site = int(site_of_atom[self._si_atom])
        return resolved, damaged, detached

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset before taking an action")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid beam action {action}")
        slot, level = divmod(int(action), 3)
        before = self.distance
        selected = int(self.neighbors[self.si_site, slot])
        atom = int(self.atom_at_site[selected])
        if self.sim.species[atom] != 6:
            raise RuntimeError("Selected neighbor must be carbon")
        mass = float(self.sim.state.mass[atom, 0])
        units = level + 1
        requested_fluence = units * self.beam.fluence_per_unit_e_A2
        delivered_fluence = requested_fluence
        kicks = self.beam.sample(self.np_random, units, mass, int(self.sim.species[atom]))
        self._done = True  # A failed atomic update requires reset.
        self.selected_site, self.selected_carbon_atom = selected, atom
        start_site = self.si_site
        recoil_energies = []
        kinetic_changes = []
        # One flight/relaxation interval per hit, or one thermal interval on a miss.
        interval_kicks = kicks if len(kicks) else (None,)
        for dv in interval_kicks:
            if dv is not None:
                kinetic_changes.append(self.sim.apply_velocity_kick(atom, dv))
                recoil_energies.append(float(0.5 * mass * FS**2 * np.dot(dv, dv)))
            self.sim.advance_md(self.md_steps)
            resolved, damaged, detached = self._read_lattice()
            if not resolved or damaged or self.atom_at_site[selected] != atom or self.si_site != start_site:
                if dv is not None:
                    # Conditional on n Poisson hits, the kth arrival fraction is Beta(k, n+1-k).
                    k = len(recoil_energies)
                    delivered_fluence *= self.np_random.beta(k, len(kicks) + 1 - k)
                break  # Reassess beam placement at the next action.
        exchanged = bool(resolved and self.si_site == selected and self.atom_at_site[start_site] == atom)
        self._check_state()
        self.steps += 1
        self.total_exposure += units
        self.damage_events += int(damaged)
        terms = self.weights.components(before, self.distance, units, damaged)
        reached = resolved and self.distance == 0
        damaged_out = self.damage_events > self.damage_limit
        terminated = reached or damaged_out or detached
        truncated = (self.steps >= self.max_steps or not resolved) and not terminated
        self._done = terminated or truncated
        info = self._info()
        info.update(exchanged=exchanged, damaged=damaged, selected_carbon_atom=atom,
                    lattice_resolved=resolved, detached=detached,
                    requested_fluence_e_A2=requested_fluence, delivered_fluence_e_A2=delivered_fluence,
                    sampled_hits=len(kicks), applied_hits=len(recoil_energies),
                    recoil_energies_eV=tuple(recoil_energies), kinetic_changes_eV=tuple(kinetic_changes),
                    reached_target=reached, damage_exceeded=damaged_out, reward_terms=terms)
        return self._observation(), float(sum(terms.values())), terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array" and self._initialized:
            from fabrication_gym.visualization.rendering import render_frame
            return render_frame(self)
        return None

    def close(self):
        self._done = True
