"""Collision-response interface. The pilot has no independently calibrated release cells."""

from dataclasses import dataclass

import numpy as np

EVENTS = (
    "correct_exchange",
    "no_change",
    "rearrangement",
    "buckling_inversion",
    "bond_damage",
    "ejection",
)


@dataclass(frozen=True)
class CollisionContext:
    cell_atoms: int
    silicon_id: int
    silicon_site: int
    focus_carbon: int
    struck_atom: int
    struck_species: int
    si_coordination: int
    si_height_A: float
    si_struck_distance_A: float
    work_eV: float
    recoil_direction: tuple
    incoming_velocity_A_fs: tuple
    energy_keV: float
    focus_offset_A: tuple
    initial_temperature_K: float


@dataclass(frozen=True)
class Prediction:
    probabilities: tuple | None
    reason: str
    intervals: tuple | None = None

    def __post_init__(self):
        if self.probabilities is None:
            return
        p = np.asarray(self.probabilities)
        if (
            p.shape != (len(EVENTS),)
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or abs(p.sum() - 1) > 1e-12
        ):
            raise ValueError(
                "Expected a normalized nonnegative probability for each outcome"
            )
        if self.intervals is not None:
            ci = np.asarray(self.intervals)
            if (
                ci.shape != (len(p), 2)
                or not np.isfinite(ci).all()
                or np.any(ci[:, 0] < 0)
                or np.any(ci[:, 1] > 1)
                or np.any(ci[:, 0] > p)
                or np.any(ci[:, 1] < p)
            ):
                raise ValueError("Invalid probability intervals")

    @property
    def supported(self):
        return self.probabilities is not None


class BeamTransitionModel:
    """Replace this predictor only with an independently evaluated collision kernel."""

    version = "gfn1-pilot-abstain-v1"

    def predict(self, ctx):
        if ctx.energy_keV != 60:
            return Prediction(None, "outside the 60 keV pilot")
        if (
            ctx.struck_atom != ctx.focus_carbon
            or ctx.struck_species != 6
            or ctx.cell_atoms not in (48, 96)
        ):
            return Prediction(
                None, "off-target species, atom or cell outside the sampled design"
            )
        return Prediction(
            None, "insufficient independent collision and product evidence"
        )

    def product(self, context, outcome):
        """Optional release artifact: an identity-ordered, held GFN1 response NPZ."""
        return None
