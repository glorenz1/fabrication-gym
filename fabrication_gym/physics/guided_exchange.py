"""Approximate tilted exchange driven by a moving harmonic restraint on two nuclei."""

import numpy as np


def local_basis(engine, lattice, sites, si, carbon):
    x = np.asarray(engine.state.position)
    ring = np.argsort(sites)[lattice.neighbors[sites[si]]]
    near = lattice.delta(x[ring] - x[si])
    normal = np.cross(near[1] - near[0], near[2] - near[0])
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        normal *= -1
    bond = lattice.delta(x[carbon] - x[si])
    along = bond - normal * (normal @ bond)
    along /= np.linalg.norm(along)
    return normal, np.cross(normal, along), -near.mean(axis=0) @ normal


def tilted_path(engine, lattice, sites, si, carbon):
    cfg = engine.config
    normal, side, height = local_basis(engine, lattice, sites, si, carbon)
    sign = 1 if height >= 0 else -1
    x = np.asarray(engine.state.position)
    a = x[si]
    c = a + lattice.delta(x[carbon] - a)
    plane = a[2] + np.median(lattice.delta(x - a)[:, 2])
    end = a + lattice.delta(lattice.positions[sites[[carbon, si]]] - a)
    end[:, 2] = plane + sign * np.array([-0.85, -0.15])
    if cfg.guide_reference == "local_plane":
        # Place the two reference-site projections on the measured plane of
        # the Si neighbors. Retain the original signed product heights and spring.
        if not np.all(np.isfinite(normal)) or normal[2] < 1e-6:
            raise ValueError("Neighbor plane cannot be projected onto graphene reference sites")
        center = a - height * normal
        end[:, 2] = center[2] - (end[:, :2] - center[:2]) @ normal[:2] / normal[2]
        end += (sign * np.array([-0.85, -0.15]))[:, None] * normal
    start = np.stack((a, c))
    # First invert Si while C rises to the side, then advance laterally.
    t = np.linspace(0, 1, cfg.guide_steps + 1)

    def smooth(v):
        v = np.clip(v, 0, 1)
        return v * v * (3 - 2 * v)

    progress = smooth((t - 0.18) / 0.68)
    arch = np.sin(np.pi * smooth(t / 0.92))
    centers = start + (end - start) * progress[:, None, None]
    centers[:, 0] += arch[:, None] * (-1.55 * sign * normal - 0.27 * side)
    centers[:, 1] += arch[:, None] * (1.30 * sign * normal + 0.60 * side)
    strength = cfg.spring * (1 - smooth((t - 0.88) / 0.12))
    return centers, strength
