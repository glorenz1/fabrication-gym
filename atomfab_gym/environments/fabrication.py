"""Gymnasium entry point for user-designed synthetic fabrication episodes."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from atomfab_gym.evaluation.structure_rewards import StructureRewards, custom_terms
from atomfab_gym.simulation.training_transitions import FABRICATION_RATES, STOCHASTIC
from .actions import decode_action
from .assembly import GrapheneStructureEnv
from .design import RunSettings, StructureDesign, episode_target
from .lattice import Lattice, matching_distance


class _SiteSimulator(GrapheneStructureEnv):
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


class FabricationEnv(gym.Env):
    """A fixed-size policy interface with freely chosen targets at episode boundaries.

    A training sampler takes a NumPy generator and returns a StructureDesign.
    A list of designs is sampled uniformly. Reserve si_slots for the largest design.
    A single fixed design needs neither a sampler nor explicit slots.

    Set manual=True to use each design's explicit initial sites. Otherwise starts
    are sampled at the configured displacement. Supply either reward_weights
    (StructureRewards) or reward_fn(RewardTransition) returning a finite scalar
    or named, signed components. Neither changes the transition law.
    """

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 3}

    def __init__(self, design: StructureDesign, settings: RunSettings = RunSettings(), *,
                 targets=None, si_slots=None, manual=False, reward_weights: StructureRewards | None = None,
                 reward_fn=None, render_mode=None):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError("Choose ansi or rgb_array rendering")
        if reward_weights is not None and not isinstance(reward_weights, StructureRewards):
            raise TypeError("reward_weights must be StructureRewards")
        if reward_fn is not None and (not callable(reward_fn) or reward_weights is not None):
            raise ValueError("Supply either a callable reward_fn or reward_weights")
        self.render_mode = render_mode
        self.reward_fn = reward_fn
        self.design, self.settings, self.manual = design, settings, manual
        self.targets = targets if callable(targets) or targets is None else tuple(targets)
        if isinstance(self.targets, tuple) and not self.targets:
            raise ValueError("A training target list must contain a design")
        self.lattice = Lattice(design.nx, design.ny)
        sizes = [design.dopant_count]
        if isinstance(self.targets, tuple):
            sizes.extend(d.dopant_count for d in self.targets)
        self.si_slots = max(sizes) if si_slots is None else si_slots
        if type(self.si_slots) is not int or not max(sizes) <= self.si_slots <= len(self.lattice.ids):
            raise ValueError("Reserve enough silicon slots for the selected targets")
        if isinstance(self.targets, tuple):
            for d in self.targets:
                self._check_design(d)
        rates = FABRICATION_RATES if settings.scenario == "fabrication" else STOCHASTIC
        self.sim = _SiteSimulator(mode="fast", lattice=self.lattice, stochastic=True,
                                  budget=settings.actions, rates=rates, si_slots=self.si_slots,
                                  weights=reward_weights)
        xyz = self.lattice.positions
        self._offsets = self.lattice.delta(xyz[self.lattice.neighbors] - xyz[:, None])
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
                self.design.nx, self.design.ny) or design.dopant_count > self.si_slots:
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
        target = episode_target(design, self.settings, rng, manual=self.manual, lattice=self.lattice)
        _, info = self.sim.reset(seed=scenario_seed, options={"target": target})
        self._scenario_seed = scenario_seed
        self._exchanges = 0
        self._rates = np.empty((len(self.lattice.ids), 3, 4), dtype=np.float32)
        for mask, law in ((~self.sim.sensitive, self.sim.rates),
                          (self.sim.sensitive, self.sim.sensitive_rates)):
            rates = np.column_stack((law.exchange, law.unintended, law.damage))
            self._rates[mask] = np.column_stack((rates, 1 - rates.sum(axis=1)))
        obs = self._observe()
        self._diagnostics(obs, info)
        return obs, info

    def _diagnostics(self, obs, info):
        # The synthetic table covers every legal action. Research backends
        # can have a narrower domain, independent of the structural mask.
        info.update(backend="fast", scenario=self.settings.scenario, synthetic_exchanges=self._exchanges,
                    applicability="synthetic substitutional exchanges on fixed lattice sites",
                    model_applicability_mask=obs["action_mask"].copy(),
                    remaining_actions=int(obs["budget"][0]), physical_fabrication_s=None)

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
        previous = self._observe() if self.reward_fn is not None else None
        distance, occupied, exposure = sim.distance, sim.occupied, sim.exposure
        command = [-1, -1, -1]
        slot = direction = requested = site = focus = None
        protected_attempt = False
        if self.action_space.contains(action) and not isinstance(action, (bool, np.bool_)):
            slot, direction, requested = decode_action(int(action))
            if slot < len(sim.slots):
                command = [slot, direction, requested - 1]
                site = int(sim.transitions.site_of_atom[slot])
                focus = int(self.lattice.neighbors[site, direction])
                protected_attempt = not sim.editable[focus]
        # Per-action streams keep later stochastic scenarios paired even when a
        # previous policy action consumed an extra draw for an unintended landing.
        sim.np_random = np.random.default_rng(np.random.SeedSequence(self._scenario_seed, spawn_key=(sim.steps,)))
        _, reward, terminated, truncated, info = sim.step(command)
        self._exchanges += int(info["actual_site"] is not None)
        obs = self._observe()
        self._diagnostics(obs, info)
        intended = realized = None
        if info["selected_site"] is not None:
            intended = tuple(self._offsets[site, direction].tolist())
            if info["actual_site"] is None:
                realized = (0., 0., 0.)
            elif info["actual_site"] == focus:
                realized = intended
            else:
                other = self.lattice.neighbors[site].tolist().index(info["actual_site"])
                realized = tuple(self._offsets[site, other].tolist())
        info.update(silicon_slot=slot, neighbor_slot=direction, origin_site=site,
                    requested_site=focus, requested_exposure=requested, protected_attempt=protected_attempt,
                    action_legal=info["selected_site"] is not None,
                    beam_position_A=None if intended is None else tuple(self.lattice.positions[focus].tolist()),
                    step_exposure=sim.exposure - exposure,
                    intended_displacement_A=intended, realized_displacement_A=realized,
                    distance_before=distance, distance_delta=sim.distance - distance,
                    occupied_before=occupied, occupancy_delta=sim.occupied - occupied)
        if self.reward_fn is not None:
            integer = isinstance(action, (int, np.integer)) and not isinstance(action, (bool, np.bool_))
            encoded = int(action) if slot is not None or integer else None
            info["default_reward_terms"] = info.pop("reward_terms")
            info["reward_terms"] = custom_terms(self.reward_fn, previous, encoded, obs,
                                                 terminated, truncated, info)
            reward = sum(info["reward_terms"].values())
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode is None:
            return None
        if not hasattr(self.sim, "target"):
            raise gym.error.ResetNeeded("Reset before rendering")
        if self.render_mode == "ansi":
            sim = self.sim
            return (f"{sim.target.pattern} | Si {np.flatnonzero(sim.current).tolist()} "
                    f"| target {list(sim.target.sites)} | distance {sim.distance} "
                    f"| actions {sim.steps}/{sim.budget} | exposure {sim.exposure}/{sim.dose_limit}")
        from atomfab_gym.visualization.report_html import lattice_rgb
        return lattice_rgb(self.lattice, self.sim.current, self.sim.target_mask,
                           self.sim.editable, self.sim.sensitive)

    def close(self):
        self.sim.close()
