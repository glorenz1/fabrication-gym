"""Weights for the site-assembly objective, separate from the physical beam model."""
from dataclasses import dataclass, fields
import numpy as np


@dataclass(frozen=True)
class StructureRewards:
    distance: float = 1.0
    occupancy: float = 0.5
    completion: float = 6.0
    exposure: float = 0.08
    damage: float = 4.0
    invalid: float = 1.0

    def __post_init__(self):
        values = [getattr(self, f.name) for f in fields(self)]
        if not np.all(np.isfinite(values)) or min(values) < 0:
            raise ValueError("Reward weights must be finite and nonnegative")

    def terms(self, before, after, occupied_before, occupied_after, success, dose, damage, invalid):
        valid = not (damage or invalid)
        return dict(distance=float(self.distance * (before-after) * valid),
                    occupancy=float(self.occupancy * (occupied_after-occupied_before) * valid),
                    completion=float(self.completion * bool(success and valid)),
                    exposure=float(-self.exposure*dose), damage=float(-self.damage*damage),
                    invalid=float(-self.invalid*invalid))
