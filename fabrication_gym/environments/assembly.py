"""Gymnasium interface for learning substitutional structure assembly."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from fabrication_gym.environments.lattice import Lattice, TargetStructure, generate_target, match
from fabrication_gym.simulation.training_transitions import ExchangeRates, LABELS, PreparationError, STOCHASTIC, Transitions
from fabrication_gym.evaluation.structure_rewards import StructureRewards
from fabrication_gym.environments.fabrication_tasks import check_rate_support, exchange_witness, fabrication_target
from fabrication_gym.simulation.training_transitions import FABRICATION_RATES, SENSITIVE_RATES


class GrapheneStructureEnv(gym.Env):
    """Site assembly with three legacy slots or a configurable fast-mode capacity."""
    metadata = {"render_modes": ["plotly"], "render_fps": 3}

    def __init__(self, mode="fast", level=1, budget=12, split="train", lattice=None,
                 rates=None, weights=None, relax_steps=4, record=False, record_forces=False, render_mode=None,
                 benchmark=None, stochastic=False, sensitive_rates=None, fixed_target=None,
                 motion_config=None, motion_observation=True, motion_weights=None, si_slots=3):
        super().__init__()
        if level not in range(1, 6) or split not in ("train", "test", "any"):
            raise ValueError("Invalid curriculum level or target split")
        if not isinstance(budget, int) or budget < 1 or render_mode not in (None, "plotly"):
            raise ValueError("Choose a positive action budget and supported render mode")
        if benchmark not in (None,"open","guarded","mixed"):
            raise ValueError("Choose open, guarded or mixed fabrication tasks")
        self.benchmark, self.fixed_target = benchmark, fixed_target
        self.synthetic = stochastic or benchmark is not None
        self.sensitive_rates = sensitive_rates or SENSITIVE_RATES
        self.mode, self.level, self.budget, self.split = mode, level, budget, split
        self.lattice = lattice or Lattice()
        self.is_motion = mode in ("guided_motion", "impact_motion")
        self.motion_observation = self.is_motion and motion_observation
        if self.is_motion:
            from fabrication_gym.simulation.motion_transitions import MotionTransitions
            from fabrication_gym.evaluation.motion_rewards import MotionRewards
            self.transitions = MotionTransitions(self.lattice, mode, motion_config)
            self.motion_weights = motion_weights or MotionRewards()
        else:
            self.transitions = Transitions(self.lattice, mode, relax_steps)
        self.configured_rates, self.weights = rates, weights or StructureRewards()
        self.record = record or render_mode == "plotly"
        self.record_forces, self.render_mode = record_forces, render_mode
        self.transitions.record_md = self.record
        if type(si_slots) is not int or si_slots < 1 or (mode != "fast" and si_slots != 3):
            raise ValueError("Custom slot counts require the fast site simulator")
        self.si_slots = si_slots
        axes = [si_slots, 3, 3]
        if self.is_motion and self.transitions.config.extended_actions:
            if mode != "impact_motion":
                raise ValueError("Beam direction actions require impact_motion")
            axes.append(len(self.transitions.config.directions))
        self.action_space = spaces.MultiDiscrete(axes)
        # Site masks, one feature row per Si slot, three neighbor rows per slot, and counters.
        size = 3*len(self.lattice.ids) + si_slots*3 + si_slots*3*4 + 3
        if self.motion_observation:
            from .motion_observations import EXTRA_SIZE
            size += EXTRA_SIZE
        self.observation_space = spaces.Box(-1., 1., (size,), dtype=np.float32)
        self._done = True
        self.frames = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        options = options or {}
        target = options.get("target", self.fixed_target)
        if target is None and self.benchmark:
            condition = self.benchmark
            if condition == "mixed":
                condition = str(self.np_random.choice(["open","guarded"]))
            target = fabrication_target(self.lattice, self.np_random, condition, self.split, action_limit=self.budget)
        if target is None:
            target = generate_target(self.lattice, self.level, self.np_random, self.split, options.get("pattern"))
        if isinstance(target, dict):
            target = TargetStructure.from_dict(target)
        if not isinstance(target, TargetStructure):
            raise ValueError("Use a TargetStructure or its serialized dictionary")
        self._validate_target(target)
        self.episode_context = {"seed":seed}
        self.target = target
        self.planning_cost = None
        self.target_mask = target.occupancy(self.lattice)
        self.editable = np.isin(self.lattice.ids, target.editable)
        self.sensitive = np.isin(self.lattice.ids, target.sensitive)
        self.dose_limit = target.dose_limit if target.dose_limit is not None else 3*self.budget
        self._prepare_distances(target)
        self.rates = self.configured_rates or (FABRICATION_RATES if self.synthetic else STOCHASTIC if self.level == 5 else ExchangeRates())
        if self.synthetic and self.mode != "physical" and (self.rates.exchange[0] == 0
                or (target.sensitive and self.sensitive_rates.exchange[0] == 0)):
            check_rate_support(self.lattice,target,self.budget,self.rates,self.sensitive_rates)
        self.steps = self.exposure = self.damage = self.invalid_count = 0
        self.total_reward = 0.
        self.success = self._done = False
        self.frames = []
        try:
            self.transitions.reset(target, self.np_random, self.budget)
        except (ValueError, FloatingPointError, OverflowError, RuntimeError) as err:
            self._done = True
            raise PreparationError(f"{self.mode} starting specimen rejected: {err}") from err
        self._refresh()
        self.initial_distance = self.distance
        if self.is_motion:
            from .motion_observations import metrics
            from fabrication_gym.simulation.motion_transitions import record_frame
            self.motion_metrics = metrics(self)
            if self.record:
                record_frame(self, dict(**self.transitions.engine.snapshot(), phase="Relaxed specimen"),
                             self._info("initial"), 0., endpoint=True, validation="valid")
        else:
            self._snapshot(None, 0., "initial", phase="initial")
        return self._observation(), self._info("initial")

    @property
    def positions(self):
        return self.transitions.positions.copy()

    @property
    def forces(self):
        return self.transitions.forces

    @property
    def energy_eV(self):
        return self.transitions.energy_eV

    @property
    def motion_state(self):
        """Atom-ID ordered coordinates, velocities, separate forces and energies."""
        if not self.is_motion:
            raise AttributeError("motion_state is available in the continuous dynamics modes")
        return self.transitions.engine.snapshot()

    @property
    def velocities(self):
        """Å/fs, in the same atom order as positions."""
        return self.motion_state["velocities"]

    def _validate_target(self, target):
        if target.dose_limit is not None or self.synthetic or self.fixed_target is not None:
            exchange_witness(self.lattice, target, self.budget, max_dopants=self.si_slots)
        else:
            self.lattice.validate(target, max_dopants=self.si_slots)

    def _prepare_distances(self, target):
        self.hops = self.lattice.graph(target.editable)
        self.norm_distance = max(1, self.hops[np.isfinite(self.hops)].max())

    def _refresh(self):
        n = self.transitions.count
        si = self.transitions.site_of_atom[:n]
        self.distance, _, costs = match(self.hops, si, self.target.sites)
        self.slots = np.lexsort((si, -costs))
        self.current = np.isin(self.lattice.ids, si)
        self.occupied = int(self.target_mask[si].sum())
        self.dopant_features = np.zeros((self.si_slots, 3), np.float32)
        self.neighbor_features = np.zeros((self.si_slots, 3, 4), np.float32)
        self.legal = np.zeros((self.si_slots, 3), bool)
        self.gains = np.full((self.si_slots, 3), -2, dtype=int)
        for slot, atom in enumerate(self.slots):
            site = si[atom]
            self.dopant_features[slot] = (1, costs[atom]/self.norm_distance, self.target_mask[site])
            for direction, neighbor in enumerate(self.lattice.neighbors[site]):
                legal = self.editable[neighbor] and not self.current[neighbor]
                self.legal[slot, direction] = legal
                gain = 0
                if legal:
                    moved = si.copy()
                    moved[atom] = neighbor
                    gain = self.distance-match(self.hops, moved, self.target.sites)[0]
                    self.gains[slot, direction] = gain
                self.neighbor_features[slot,direction] = (float(legal) * (.5 if self.sensitive[neighbor] else 1.), self.current[neighbor], self.target_mask[neighbor], gain)

    def _observation(self):
        counters = ((self.budget-self.steps)/self.budget, self.exposure/self.dose_limit, self.damage/self.budget)
        obs = np.concatenate((self.current, self.target_mask, self.editable - .5*self.sensitive, self.dopant_features.ravel(),
                               self.neighbor_features.ravel(), counters)).astype(np.float32)

        if self.motion_observation:
            from .motion_observations import features
            obs = np.concatenate((obs, features(self)))
        return obs

    def _info(self, event):
        return dict(mode=self.mode, transition_model=LABELS[self.mode], level=self.level, event=event,
                    success=bool(self.success), initial_distance=self.initial_distance, distance=self.distance, occupied=self.occupied,
                    exposure=self.exposure, damage=self.damage, invalid_count=self.invalid_count,
                    remaining_dose=self.dose_limit-self.exposure, dose_limit=self.dose_limit,
                    exchange_law=("restraint-driven MD" if self.mode=="guided_motion" else "momentum-driven MD" if self.mode=="impact_motion" else "scattering" if self.mode == "physical" else "synthetic" if self.synthetic else "legacy"),
                    steps=self.steps, observed_exchanges=self.transitions.observed_exchanges)

    def _snapshot(self, selected, reward, event, *, phase, level=None, actual_site=None, md=None, sites=None):
        if not self.record:
            return
        energy = self.transitions._energy
        if md is None and (self.record_forces or self.synthetic):
            energy = self.transitions.energy_eV
        frame = dict(positions=self.positions if md is None else md["positions"].copy(),
                     site_of_atom=self.transitions.site_of_atom.copy() if sites is None else sites.copy(),
                     forces=None, energy_eV=energy if md is None else float(md["potential_eV"]),
                     md_time_fs=None if md is None else float(md["time_fs"]), phase=phase,
                     exposure_level=level, actual_site=actual_site, selected=selected, reward=reward, accepted_endpoint=True, **self._info(event))
        if self.record_forces:
            frame["forces"] = self.forces if md is None else md["forces"].copy()
        self.frames.append(frame)

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset before taking another action")
        if self.is_motion:
            from fabrication_gym.simulation.motion_transitions import motion_step
            return motion_step(self, action)
        action = np.asarray(action)
        valid = (np.issubdtype(action.dtype, np.integer) and self.action_space.contains(action)
                 and self.legal[action[0], action[1]] and action[2]+1 <= self.dose_limit-self.exposure)
        before, occupied = self.distance, self.occupied
        dose, damage, selected, event = 0, 0, None, "invalid"
        failure = None
        self.transitions.trace = []
        self.transitions.exchange_site = None
        level = None
        if valid:
            slot, direction, level = map(int, action)
            atom = self.slots[slot]
            selected = int(self.lattice.neighbors[self.transitions.site_of_atom[atom], direction])
            dose = level+1
            try:
                rates = self.sensitive_rates if self.synthetic and self.sensitive[selected] else self.rates
                event = self.transitions.apply(atom, selected, level, self.np_random, rates)
                damage = int(event == "damage")
                self._refresh()
                self.success = bool(not damage and self.distance == 0 and self.transitions.verify())
            except (FloatingPointError, ValueError, OverflowError) as err:
                self.transitions.trace = []
                event, failure = "unstable", str(err)
                damage = int(bool(self.transitions.last_physical.get("damaged_atoms")))
                self.success = False
                self._refresh()
        self.steps += 1
        self.exposure += dose
        self.damage += damage
        self.invalid_count += int(not valid)
        terms = self.weights.terms(before, self.distance, occupied, self.occupied, self.success, dose, damage, not valid or failure is not None)
        reward = sum(terms.values())
        self.total_reward += reward
        terminated = bool(self.success or damage or failure is not None)
        beam_finished = self.mode == "physical" and self.transitions.last_physical.get("ended", False)
        truncated = bool(not terminated and (self.steps >= self.budget or self.exposure >= self.dose_limit or beam_finished))
        self._done = terminated or truncated
        trace = self.transitions.trace
        actual = self.transitions.exchange_site
        if trace:
            for k, (phase, md, sites) in enumerate(trace):
                self._snapshot(selected, reward, event, phase=phase, md=md, sites=sites, level=level, actual_site=actual)
                if k < len(trace)-1:
                    # Rewards and geometric completion are credited only at the accepted endpoint.
                    self.frames[-1].update(reward=0., success=False, accepted_endpoint=False)
        else:
            phase = ("physical MD endpoint" if self.mode == "physical" and valid and failure is None
                     else "prescribed swap" if actual is not None else "last accepted structure" if failure else event)
            self._snapshot(selected, reward, event, phase=phase, level=level, actual_site=actual)
        info = dict(**self._info(event), reward_terms=terms, failure=failure, selected_site=selected, actual_site=actual,
                    relaxation_fs=self.transitions.last_relaxation_fs if valid else 0.)
        if self.mode == "physical" and valid:
            info["beam"] = self.transitions.last_physical.copy()
        return self._observation(), reward, terminated, truncated, info

    def render(self):
        from fabrication_gym.visualization.rendering import structure_episode_figure
        if not self.frames:
            raise ValueError("Use record=True or render_mode='plotly' before starting the episode")
        return structure_episode_figure(self)

    def close(self):
        self._done = True
        self.transitions.close()
