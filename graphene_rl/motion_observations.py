"""Geometry diagnostics and normalized features for a fixed three-dopant policy."""

import numpy as np
from ase.data import covalent_radii
from scipy.optimize import linear_sum_assignment

EXTRA_SIZE = 3 * 11 + 4


def bonds(lattice, x, species):
    d = lattice.delta(x[:, None] - x[None, :])
    radii = covalent_radii[species]
    threshold = np.maximum(lattice.bond * (1 + np.sqrt(3)) / 2, 1.10 * (radii[:, None] + radii[None, :]))
    return (np.sum(d * d, axis=2) < threshold**2) & ~np.eye(len(x), dtype=bool)


def heights(x, adj):
    """Signed height relative to the mean z of the currently bonded neighbors."""
    return x[:, 2] - (adj @ x[:, 2]) / np.maximum(1, adj.sum(axis=1))


def metrics(env):
    tr = env.transitions
    md = tr.engine.snapshot()
    x = md["positions"]
    adj = bonds(env.lattice, x, tr.species)
    diff = env.lattice.delta(x[: tr.count, None] - env.target.positions(env.lattice))
    # Lateral distance for substitutional targets; signed buckling is a separate goal.
    dist = np.linalg.norm(diff[:, :, :2], axis=-1)
    rows, cols = linear_sum_assignment(dist)
    return md, adj, heights(x, adj), float(dist[rows, cols].sum())


def features(env):
    md, adj, h, _ = env.motion_metrics
    rows = np.zeros((3, 11))
    for j, i in enumerate(env.slots):
        ds = env.lattice.delta(md["positions"][i] - env.lattice.positions[env.transitions.site_of_atom[i]])
        rows[j] = [
            *np.tanh(ds),
            *np.tanh(md["velocities"][i] / 0.05),
            *np.tanh(md["forces"][i] / 4),
            np.tanh(h[i]),
            min(adj[i].sum() / 6, 1),
        ]
    summary = [
        np.tanh(md["kinetic_eV"] / len(adj)),
        np.tanh(np.max(np.abs(h)) / 2),
        np.mean(adj.sum(1) != 3),
        float(env.transitions.valid),
    ]
    return np.r_[rows.ravel(), summary].astype(np.float32)
