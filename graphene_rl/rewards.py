from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardWeights:
    progress: float = 1.0
    completion: float = 10.0
    exposure: float = 0.12
    damage: float = 2.0

    def __post_init__(self):
        values = np.array([self.progress, self.completion, self.exposure, self.damage])
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Reward weights must be finite and nonnegative")

    def components(self, before, after, dose, damaged):
        return dict(progress=self.progress * (before - after),
                    completion=self.completion * (after == 0),
                    exposure=-self.exposure * dose,
                    damage=-self.damage * damaged)


@dataclass(frozen=True)
class FabricationRewards:
    geometry: float = 2.0
    hops: float = 1.0
    occupancy: float = 0.5
    bonds: float = 0.4
    buckling: float = 1.0
    exchange: float = 0.15
    completion: float = 6.0
    stability: float = 0.4
    instability: float = 2.0
    exposure: float = 0.08
    damage: float = 3.0
    invalid: float = 1.0
    effort: float = 0.02

    def __post_init__(self):
        from dataclasses import astuple

        if not np.isfinite(astuple(self)).all() or min(astuple(self)) < 0:
            raise ValueError("Reward weights must be finite and nonnegative")

    def loss(self, m):
        return (
            self.geometry * m["geometry"]
            + self.hops * m["hops"]
            + self.occupancy * m["occupancy"]
            + self.bonds * m["bond_errors"]
            + self.buckling * m["height_error"]
        )

    def components(
        self,
        old,
        new,
        *,
        valid,
        complete,
        exchanges,
        unstable,
        dose,
        damage,
        invalid,
        effort,
        restored=False,
    ):
        credit = valid and not unstable and not damage and not invalid
        return dict(
            geometry=float(self.geometry * (old["geometry"] - new["geometry"]) * credit),
            hops=float(self.hops * (old["hops"] - new["hops"]) * credit),
            occupancy=float(self.occupancy * (old["occupancy"] - new["occupancy"]) * credit),
            bonds=float(self.bonds * (old["bond_errors"] - new["bond_errors"]) * credit),
            buckling=float(self.buckling * (old["height_error"] - new["height_error"]) * credit),
            exchange=float(self.exchange * exchanges * credit),
            completion=float(self.completion * complete * credit),
            stability=float(self.stability * restored * credit),
            instability=float(-self.instability * unstable),
            exposure=float(-self.exposure * dose),
            damage=float(-self.damage * damage),
            invalid=float(-self.invalid * invalid),
            effort=float(-self.effort * effort),
        )

    def participant_components(self, anchor, distance, *, accepted, complete, exposure, damage, invalid):
        """Only verified endpoints change the matching-distance potential."""
        return dict(target_progress=float(self.hops * (anchor - distance)) if accepted else 0.,
                    target_completion_bonus=float(self.completion * (accepted and complete)),
                    exposure_cost=-float(self.exposure * exposure),
                    damage_cost=-float(self.damage * damage),
                    invalid_action_cost=-float(self.invalid * invalid))
