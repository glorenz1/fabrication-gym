"""Gymnasium entry point for participant-designed synthetic fabrication episodes."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .design import RunSettings, StructureDesign, episode_target
from .assembly import GrapheneStructureEnv
from .lattice import Lattice, matching_distance
from fabrication_gym.simulation.training_transitions import FABRICATION_RATES, STOCHASTIC


class _ParticipantSiteSimulator(GrapheneStructureEnv):
    """Use the existing transition/reward implementation with public compact observations."""

    def _validate_target(self, target):
        # The generator just traversed a legal route, or explicitly constructed
        # a witness for a manual start. Check the supplied state and its bound
        # without searching for that route a second time.
        self.lattice.validate(target, max_dopants=self.si_slots)
        costs = self.lattice.target_distances(target.editable, target.sites)
        distance = matching_distance(costs, target.initial)
        if distance > min(self.budget, target.dose_limit):
            raise ValueError("The starting configuration exceeds an episode budget")

    def _prepare_distances(self, target):
        self.target_costs = self.lattice.target_distances(target.editable, target.sites)

    def _refresh(self):
        si = self.transitions.site_of_atom[:self.transitions.count]
        self.slots = np.arange(len(si))
        self.current = np.isin(self.lattice.ids, si)
        self.occupied = int(self.target_mask[si].sum())
        self.distance = matching_distance(self.target_costs, si)
        neighbors = self.lattice.neighbors[si]
        self.legal = self.editable[neighbors] & ~self.current[neighbors]

    def _observation(self):
        # The enclosing Gym environment encodes its own observation directly.
        return None


class CustomFabricationEnv(gym.Env):
    """A fixed-size policy interface with freely chosen targets at episode boundaries.

    A training sampler takes a NumPy generator and returns a StructureDesign.
    A list of designs is sampled uniformly. Reserve si_slots for the largest design.
    A single fixed design needs neither a sampler nor explicit slots.
    """

    def __init__(self, design, settings=RunSettings(), *, targets=None, si_slots=None, manual=False):
        super().__init__()
        self.design, self.settings, self.manual = design, settings, manual
        self.targets = targets if callable(targets) or targets is None else tuple(targets)
        if isinstance(self.targets, tuple) and not self.targets:
            raise ValueError("A training target list must contain a design")
        self.lattice = Lattice(design.nx, design.ny)
        sizes = [len(design.target)]
        if isinstance(self.targets, tuple):
            sizes.extend(len(d.target) for d in self.targets)
        self.si_slots = max(sizes) if si_slots is None else si_slots
        if type(self.si_slots) is not int or not max(sizes) <= self.si_slots <= len(self.lattice.ids):
            raise ValueError("Reserve enough silicon slots for the selected targets")
        if isinstance(self.targets, tuple):
            for d in self.targets:
                self._check_design(d)
        rates = FABRICATION_RATES if settings.scenario == "fabrication" else STOCHASTIC
        self.sim = _ParticipantSiteSimulator(mode="fast", lattice=self.lattice, stochastic=True,
                                       budget=settings.actions, rates=rates, si_slots=self.si_slots)
        self.action_space = spaces.Discrete(9 * self.si_slots)
        n = len(self.lattice.ids)
        self.observation_space = spaces.Dict(dict(
            si_at_site=spaces.MultiBinary(n), target_si=spaces.MultiBinary((1, n)),
            protected=spaces.MultiBinary(n), atom_at_site=spaces.Box(0, n-1, (n,), np.int32),
            neighbors=spaces.Box(0, n-1, (n, 3), np.int32),
            budget=spaces.Box(0, max(settings.actions, settings.exposure), (2,), np.int32),
            site_rates=spaces.Box(0., 1., (n, 3, 4), np.float32),
            action_mask=spaces.MultiBinary(int(self.action_space.n)),
        ))

    def _check_design(self, design):
        if not isinstance(design, StructureDesign) or (design.nx, design.ny) != (
                self.design.nx, self.design.ny) or len(design.target) > self.si_slots:
            raise ValueError("Training targets must fit the configured lattice and silicon slots")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Declare targets and episode settings when constructing the environment")
        start_seed, scenario_seed = map(int, self.np_random.integers(2**63, size=2, dtype=np.uint64))
        rng = np.random.default_rng(start_seed)
        design = self.design
        if callable(self.targets):
            design = self.targets(rng)
        elif self.targets:
            design = self.targets[rng.integers(len(self.targets))]
        self._check_design(design)
        self._scenario_seed = scenario_seed
        target = episode_target(design, self.settings, rng, manual=self.manual, lattice=self.lattice)
        _, info = self.sim.reset(seed=scenario_seed, options={"target": target})
        self._rates = np.empty((len(self.lattice.ids), 3, 4), dtype=np.float32)
        for mask, law in ((~self.sim.sensitive, self.sim.rates),
                          (self.sim.sensitive, self.sim.sensitive_rates)):
            rates = np.column_stack((law.exchange, law.unintended, law.damage))
            self._rates[mask] = np.column_stack((rates, 1 - rates.sum(axis=1)))
        return self._observe(), info

    def action_masks(self):
        sim = self.sim
        mask = np.zeros((self.si_slots, 3, 3), dtype=bool)
        if not sim._done:
            available = np.arange(1, 4) <= self.settings.exposure - sim.exposure
            mask[sim.slots] = sim.legal[:len(sim.slots), :, None] & available
        return mask.ravel()

    def _observe(self):
        sim = self.sim
        return dict(si_at_site=sim.current.astype(np.int8), target_si=sim.target_mask[None].astype(np.int8),
                    protected=(~sim.editable).astype(np.int8),
                    atom_at_site=np.argsort(sim.transitions.site_of_atom).astype(np.int32),
                    neighbors=self.lattice.neighbors.astype(np.int32),
                    budget=np.array([sim.budget-sim.steps, sim.dose_limit-sim.exposure], np.int32),
                    site_rates=self._rates.copy(), action_mask=self.action_masks().astype(np.int8))

    def step(self, action):
        sim = self.sim
        if sim._done:
            raise gym.error.ResetNeeded("Reset before taking another action")
        command = [-1, -1, -1]
        protected_attempt = False
        if self.action_space.contains(action) and not isinstance(action, (bool, np.bool_)):
            slot, direction, level = np.unravel_index(int(action), (self.si_slots, 3, 3))
            if slot < len(sim.slots):
                command = [slot, direction, level]
                site = sim.transitions.site_of_atom[slot]
                protected_attempt = not sim.editable[self.lattice.neighbors[site, direction]]
        # Per-action streams keep later stochastic scenarios paired even when a
        # previous policy action consumed an extra draw for an unintended landing.
        sim.np_random = np.random.default_rng(np.random.SeedSequence(self._scenario_seed, spawn_key=(sim.steps,)))
        _, reward, terminated, truncated, info = sim.step(command)
        return self._observe(), reward, terminated, truncated, dict(info, protected_attempt=protected_attempt)

    def close(self):
        self.sim.close()


FabricationEnv = CustomFabricationEnv
