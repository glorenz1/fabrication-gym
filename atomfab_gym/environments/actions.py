"""Beam commands and continuous actuator decoding with persistent atom indices."""
from atomfab_gym.evaluation.provenance import RATE_MODES
import json
import gymnasium as gym
import numpy as np


def encode_action(silicon_slot, neighbor_slot, exposure):
    """Pack zero-based Si and neighbor slots and 1–3 synthetic units into a discrete action."""
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
           for x in (silicon_slot, neighbor_slot, exposure)):
        raise ValueError("Beam commands require integer slots and exposure")
    if silicon_slot < 0 or not 0 <= neighbor_slot < 3 or not 1 <= exposure <= 3:
        raise ValueError("Choose a nonnegative Si slot, neighbor 0–2 and exposure 1–3")
    return 9 * int(silicon_slot) + 3 * int(neighbor_slot) + int(exposure) - 1


def decode_action(action):
    """Unpack an action into (silicon_slot, neighbor_slot, exposure in units)."""
    if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or action < 0:
        raise ValueError("Expected a nonnegative integer beam command")
    slot, pair = divmod(int(action), 9)
    neighbor, level = divmod(pair, 3)
    return slot, neighbor, level + 1


def legal_actions(observation):
    """Return the affordable joint commands at a public observation, including detours."""
    return np.flatnonzero(observation["action_mask"])


def silicon_sites(observation):
    """Return occupied site IDs in persistent Si slot order for a FabricationEnv observation."""
    sites = np.flatnonzero(observation["si_at_site"])
    return tuple(map(int, sites[np.argsort(observation["atom_at_site"][sites])]))


def decode_force(action, eligible, max_force, durations):
    if np.asarray(action).dtype.kind not in "iuf":
        raise ValueError("Control channels must be numeric")
    a = np.asarray(action, float)
    if a.shape != (6,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1):
        raise ValueError("A control action must be six finite numbers in [-1,1]")
    atom = int(eligible[min(len(eligible) - 1, int((a[0] + 1) * 0.5 * len(eligible)))])
    length = np.linalg.norm(a[1:4])
    vector = np.zeros(3) if length < 1e-10 else max_force * ((a[4] + 1) / 2) * a[1:4] / length
    steps = durations[min(len(durations) - 1, int((a[5] + 1) * 0.5 * len(durations)))]
    return atom, vector, steps


class FixedNormalBeamActions(gym.ActionWrapper, gym.utils.RecordConstructorArgs):
    """Expose atom, focus and dose for a beam fixed along the graphene normal."""

    def __init__(self, env):
        gym.utils.RecordConstructorArgs.__init__(self)
        gym.ActionWrapper.__init__(self, env)
        base = env.unwrapped
        axes = np.asarray(base.config.motion.directions, dtype=float)
        if base.config.relative_beam is not None:
            raise ValueError("Relative beam actions already use fixed normal incidence")
        if (base.mode not in ("guided_motion", "impact_motion", "fast", "beam_surrogate", "experimental_stem", "putting_dune", *RATE_MODES) or axes.shape != (1, 3)
                or np.any(axes[0, :2] != 0) or axes[0, 2] <= 0):
            raise ValueError("The fixed-normal interface requires a single +z beam")
        self.action_space = gym.spaces.MultiDiscrete(base.action_space.nvec[:3])

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.action_space.seed(seed)
        return self.env.reset(seed=seed, options=options)

    def legal_action_mask(self):
        return self.unwrapped.legal_action_mask()[..., 0]

    def action(self, action):
        command = np.asarray(action)
        if command.dtype.kind not in "iu" or not self.action_space.contains(command):
            return np.full(4, -1, dtype=np.int64)
        return np.append(command.astype(np.int64), 0)


class CompactBeamActions(gym.ActionWrapper, gym.utils.RecordConstructorArgs):
    """Flat (persistent Si slot, neighbor slot, dose index, optional incidence) commands."""

    def __init__(self, env, *, si_slots=3, angle_index=None):
        gym.utils.RecordConstructorArgs.__init__(self, si_slots=si_slots, angle_index=angle_index)
        gym.ActionWrapper.__init__(self, env)
        base = env.unwrapped
        if base.config.relative_beam is not None:
            raise ValueError("Compact site commands require the discrete beam interface")
        if base.mode not in ("guided_motion", "fast", "impact_motion", "beam_surrogate", "experimental_stem", "putting_dune", *RATE_MODES) or base.config.observation == "image":
            raise ValueError("Compact beam actions require a beam mode with observable site identities")
        if type(si_slots) is not int or si_slots < 1:
            raise ValueError("si_slots must be a positive integer")
        nd = int(base.action_space.nvec[3])
        if angle_index is not None and (type(angle_index) is not int or not 0 <= angle_index < nd):
            raise ValueError("Fixed incidence index is outside the configured directions")
        self.si_slots = si_slots
        self.angle_index = angle_index
        self.angles = range(nd) if angle_index is None else (angle_index,)
        self.dimensions = (si_slots, 3, len(base.config.dose_levels), len(self.angles))
        self.action_space = gym.spaces.Discrete(int(np.prod(self.dimensions)))

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self.action_space.seed(seed)
        if np.count_nonzero((self.unwrapped.species == 14) & ~self.unwrapped.locked) > self.si_slots:
            self.unwrapped.close()
            raise ValueError("Increase si_slots to address all unprotected Si atoms")
        return obs, self._mask_info(info, -1)

    def _mask_info(self, info, index):
        structural = self.legal_action_mask()
        applicable = structural.copy()
        info = dict(info)
        if self.unwrapped.mode in RATE_MODES:
            applicable &= info["literature_applicability_reason"] is None
        elif self.unwrapped.mode == "putting_dune":
            from atomfab_gym.simulation.putting_dune_backend import applicability
            reason = applicability(self.unwrapped)
            applicable &= reason is None
            info["putting_dune_applicability_reason"] = reason
            info["putting_dune_action_mask"] = applicable.astype(np.int8)
        elif self.unwrapped.mode == "experimental_stem":
            from atomfab_gym.simulation.experimental_stem_backend import experimental_action_mask
            applicable &= experimental_action_mask(self).astype(bool)
            info["experimental_action_mask"] = applicable.astype(np.int8)
        elif self.unwrapped.mode == "beam_surrogate":
            # No released calibrated action domain. A no-collision dwell can still run.
            applicable[:] = False
        return dict(info, action_mask=structural.astype(np.int8), compact_action=index,
                    structural_action_mask=structural.astype(np.int8),
                    model_applicability_mask=applicable.astype(np.int8))

    def _commands(self):
        e = self.unwrapped
        table = np.full((*self.dimensions, 4), -1, dtype=np.int64)
        if e._done:
            return table.reshape(-1, 4)
        # In the rate modes, the compact table already checks site adjacency,
        # atom identity and protection. Avoid building an N × N dense mask.
        rates = e.mode in RATE_MODES
        if rates and not e.structure.intact:
            return table.reshape(-1,4)
        affordable = np.flatnonzero(np.asarray(e.config.dose_levels) <= e.config.exposure_budget-e.exposure)
        allowed = None if rates else e.legal_action_mask()
        owners = {site: atom for atom, site in enumerate(e.structure.site) if site >= 0}
        for slot, si in enumerate(np.flatnonzero((e.species == 14) & ~e.locked)):
            site = e.structure.site[si]
            if site < 0:
                continue
            # Never compress out a protected, Si-occupied or unassigned neighbor.
            for direction, target in enumerate(e.lattice.neighbors[site]):
                carbon = owners.get(target)
                if carbon is None or e.species[carbon] != 6 or e.locked[carbon] or not e.structure.graph[si, carbon]:
                    continue
                nominal = carbon if e.mode == "impact_motion" else si
                for j, angle in enumerate(self.angles):
                    for dose in (affordable if rates else np.flatnonzero(allowed[nominal, target, :, angle])):
                        table[slot, direction, dose, j] = (nominal, target, dose, angle)
        return table.reshape(-1, 4)

    def legal_action_mask(self):
        return self._commands()[:, 0] >= 0

    def action_masks(self):
        """Mask convention used by common masked discrete policies."""
        return self.legal_action_mask()

    def action(self, action):
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            return np.full(4, -1, dtype=np.int64)
        return self._commands()[int(action)]

    def step(self, action):
        command = self.action(action)
        e = self.unwrapped
        valid_index = self.action_space.contains(action) and not isinstance(action, (bool, np.bool_))
        index = int(action) if valid_index else -1
        if command[0] >= 0:
            slot = np.unravel_index(index, self.dimensions)[0]
            e._compact_si = int(np.flatnonzero((e.species == 14) & ~e.locked)[slot])
        if valid_index and command[0] < 0:
            # Preserve the requested level while keeping the sentinel command illegal.
            command = command.copy()
            command[2] = np.unravel_index(index, self.dimensions)[2]
        try:
            obs, reward, terminated, truncated, info = self.env.step(command)
        finally:
            e._compact_si = None
        return obs, reward, terminated, truncated, self._mask_info(info, index)

    def save(self, path):
        from .episode_io import save_episode
        save_episode(self.unwrapped, path, compact_interface=dict(
            si_slots=self.si_slots, angle_index=self.angle_index, rng=self.action_space.np_random.bit_generator.state))

    @classmethod
    def load(cls, path):
        from .atomistic import AtomicFabricationEnv
        with np.load(path, allow_pickle=False) as archive:
            spec = json.loads(archive["metadata"].item()).get("compact_interface")
        if spec is None:
            raise ValueError("Use AtomicFabricationEnv.load for a full-action checkpoint")
        wrapper = cls(AtomicFabricationEnv.load(path), si_slots=spec["si_slots"], angle_index=spec["angle_index"])
        wrapper.action_space.np_random.bit_generator.state = spec["rng"]
        return wrapper
