"""Four competing endpoint probabilities. Inference is conditional on a retained image pair."""

from dataclasses import dataclass
import numpy as np
from scipy.constants import elementary_charge


def electrons(current_pA, seconds):
    if not np.isfinite([current_pA, seconds]).all() or min(current_pA, seconds) < 0:
        raise ValueError("Invalid exposure")
    return float(current_pA * 1e-12 * seconds / elementary_charge)


def competing(rates, seconds):
    rate = np.asarray(rates, float)
    t = np.asarray(seconds, float)
    if (
        rate.shape[-1] != 3
        or not np.isfinite(rate).all()
        or np.any(rate < 0)
        or not np.isfinite(t).all()
        or np.any(t < 0)
    ):
        raise ValueError("Invalid rates or dwell")
    total = rate.sum(-1)
    hazard = total * t
    frac = np.divide(
        rate, total[..., None], out=np.zeros_like(rate), where=total[..., None] > 0
    )
    return np.concatenate(
        (np.exp(-hazard)[..., None], (-np.expm1(-hazard))[..., None] * frac), axis=-1
    )


def descriptors(beam, neighbors, width):
    x = np.asarray(beam, float)
    n = np.asarray(neighbors, float)
    if (
        n.shape[-2:] != (3, 2)
        or x.shape[-1] != 2
        or not np.isfinite(x).all()
        or not np.isfinite(n).all()
    ):
        raise ValueError("Finite projected geometries required")
    dist2 = np.sum((x[..., None, :] - n) ** 2, axis=-1)
    radial = np.broadcast_to(np.exp(-np.sum(x * x, -1)[..., None] / 2), dist2.shape)
    return np.stack(
        (np.ones_like(dist2), np.exp(-dist2 / (2 * width**2)), radial), axis=-1
    )


@dataclass(frozen=True)
class EndpointModel:
    coefficient: tuple
    width_A: float

    def predict(self, beam, neighbors, seconds):
        f = descriptors(beam, neighbors, self.width_A)
        return competing(np.exp(np.clip(f @ self.coefficient, -30, 15)), seconds)
