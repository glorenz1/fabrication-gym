"""Weights for the site-assembly objective, separate from the physical beam model."""
from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import isfinite
from numbers import Real
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class StructureRewards:
    distance: float = 1.0
    occupancy: float = 0.5
    completion: float = 6.0
    exposure: float = 0.08
    damage: float = 4.0
    invalid: float = 1.0
    action: float = 0.0

    def __post_init__(self):
        values = [getattr(self, f.name) for f in fields(self)]
        if not np.all(np.isfinite(values)) or min(values) < 0:
            raise ValueError("Reward weights must be finite and nonnegative")

    def terms(self, before, after, occupied_before, occupied_after, success, dose, damage, invalid):
        valid = not (damage or invalid)
        terms = dict(
            distance=float(self.distance * (before - after) * valid),
            occupancy=float(self.occupancy * (occupied_after - occupied_before) * valid),
            completion=float(self.completion * bool(success and valid)),
            exposure=float(-self.exposure * dose),
            damage=float(-self.damage * damage),
            invalid=float(-self.invalid * invalid),
        )
        if self.action:
            terms["action"] = -float(self.action)
        return terms


def _readonly(values):
    """Detach all arrays, even their backing buffers, from the simulator and caller."""
    def freeze(value):
        if isinstance(value, np.ndarray):
            return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
        if isinstance(value, Mapping):
            return _readonly(value)
        return value  # Remaining diagnostics are scalars, strings, None or numeric tuples.
    return MappingProxyType({key: freeze(value) for key, value in values.items()})


@dataclass(frozen=True, slots=True)
class RewardTransition:
    """One completed fast-model transition, with read-only public observations and diagnostics."""

    previous: Mapping[str, np.ndarray]
    action: int | None
    current: Mapping[str, np.ndarray]
    terminated: bool
    truncated: bool
    info: Mapping[str, object]


def custom_terms(reward_fn, previous, action, current, terminated, truncated, info):
    """Call a training objective after physics, verification and stopping decisions."""
    transition = RewardTransition(_readonly(previous), action, _readonly(current),
                                  terminated, truncated, _readonly(info))
    result = reward_fn(transition)
    if not isinstance(result, Mapping):
        result = {"custom": result}
    if not result or any(not isinstance(k, str) or not k or not isinstance(v, Real)
                         or not isfinite(v) for k, v in result.items()):
        raise ValueError("Return a finite real reward or a nonempty mapping of names to finite numbers")
    terms = {str(k): float(v) for k, v in result.items()}
    if not isfinite(sum(terms.values())):
        raise ValueError("Total reward must be finite")
    return terms
