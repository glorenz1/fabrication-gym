"""Frozen-coordinate minimizer evaluations for the distributed Tersoff89 table.

No Verlet list is carried between optimizer trials. Recompute all minimum images
and test both the original list capacity and the actual force cutoff each time.
"""
from functools import lru_cache
import jax
import jax.numpy as jnp
import numpy as np

from .potentials import cutoff, load_parameters


@lru_cache(maxsize=1)
def _compiled():
    params = load_parameters()
    # These identities hold for the distributed 1989 C/Si table. Refuse a
    # different parameterization before simplifying the triplet calculation.
    if (np.any(params[..., 1] != 1) or np.any(params[..., 2] != 0)
            or np.any(params[..., 3:6] != params[:, :1, :1, 3:6])
            or np.any(params[..., 10:12] != params[:, :1, :, 10:12])):
        raise ValueError("Compact objective requires the distributed Tersoff89 parameter identities")
    table = jnp.asarray(params)
    pair_table = table[:, (0, 1), (0, 1), :]
    cuts = pair_table[..., 10] + pair_table[..., 11]

    def energy(x, types, box, periodic, indices, valid):
        other = types[indices]
        dr = x[indices] - x[:, None]
        dr = dr - periodic * box * jnp.rint(dr / box)
        dr = jnp.where(valid[..., None], dr, jnp.array([1., 0., 0.]))
        r = jnp.linalg.norm(dr, axis=-1)
        unit = dr / r[..., None]
        cos = jnp.einsum('ija,ika->ijk', unit, unit)
        pair = pair_table[types[:, None], other]
        c, d, h = (table[types, 0, 0, k][:, None, None] for k in (3, 4, 5))
        diff = (h - cos)**2
        angular = 1 + (c/d)**2 * diff / (d**2 + diff)
        fc = cutoff(r, pair[..., 10], pair[..., 11])
        terms = angular * fc[:, None, :]
        mask = valid[:, None, :] & ~jnp.eye(indices.shape[1], dtype=bool)
        zeta = jnp.sum(jnp.where(mask, terms, 0.), axis=-1)
        n, beta, lam2, B, lam1, A = (pair[..., k] for k in (6, 7, 8, 9, 12, 13))
        positive = zeta > 0
        base = jnp.where(positive, beta*zeta, 1.)
        order = jnp.where(positive, (1 + base**n)**(-0.5/n), 1.)
        pair_energy = fc * (A*jnp.exp(-lam1*r) - order*B*jnp.exp(-lam2*r))
        return .5*jnp.sum(jnp.where(valid, pair_energy, 0.))

    @jax.jit
    def evaluate(x, types, box, periodic):
        dr = x[:, None] - x[None, :]
        dr = dr - periodic * box * jnp.rint(dr / box)
        rsq = jnp.sum(dr**2, axis=-1)
        rsq = jnp.where(jnp.eye(len(x), dtype=bool), jnp.inf, rsq)
        radius = cuts[types[:, None], types[None, :]]
        active = rsq < radius**2
        scores, indices = jax.lax.top_k(jnp.where(active, -rsq, -jnp.inf), min(4, len(x)))
        result = jax.value_and_grad(energy)(x, types, box, periodic, indices, jnp.isfinite(scores))
        return result, active.sum(1).max(), (rsq < (radius + .35)**2).sum(1).max()
    return evaluate


def checked(model, positions):
    if model.skin != .35:
        return model.checked(positions)
    (energy, grad), active, buffered = jax.device_get(_compiled()(
        positions, model.types, model.box, model.pbc))
    if buffered > model.capacity:
        raise OverflowError("Neighbor capacity exceeded")
    if active > 4:
        return model.checked(positions)
    if not np.isfinite(energy) or not np.isfinite(grad).all():
        raise FloatingPointError("Nonfinite energy or forces")
    return float(energy), -grad
