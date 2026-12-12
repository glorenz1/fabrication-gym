"""Original Tersoff energy, with ordered i,j,k parameters from LAMMPS metal units."""
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .geometry import masses

jax.config.update("jax_enable_x64", True)

PARAM_FILE = Path(__file__).resolve().parents[1] / "data" / "SiC.tersoff"
SOURCE = "https://raw.githubusercontent.com/lammps/lammps/stable_22Jul2025/potentials/SiC.tersoff"
FIELDS = "m gamma lambda3 c d h n beta lambda2 B R D lambda1 A".split()


def load_parameters(path=PARAM_FILE):
    tokens = " ".join(line.split("#")[0] for line in Path(path).read_text().splitlines()).split()
    if len(tokens) != 8 * 17:
        raise ValueError("Expected eight 17-field C/Si triplets")
    table = np.full((2, 2, 2, 14), np.nan)
    for offset in range(0, len(tokens), 17):
        row = tokens[offset:offset+17]
        ijk = tuple(("C", "Si").index(symbol) for symbol in row[:3])
        table[ijk] = list(map(float, row[3:]))
    if not np.isfinite(table).all():
        raise ValueError("Missing, duplicate or nonfinite C/Si parameters")
    return table


class Neighbors(NamedTuple):
    reference: jax.Array
    index: jax.Array
    overflow: jax.Array


def cutoff(r, radius, width):
    phase = jnp.clip((r-radius)/width, -1.0, 1.0)
    return 0.5 * (1.0 - jnp.sin(0.5*jnp.pi*phase))


class Tersoff:
    """Verlet lists for orthorhombic cells, rebuilt at half the skin."""
    def __init__(self, species, box, capacity=12, skin=0.35, pbc=(True, True, True), *, parameter_file=PARAM_FILE):
        masses(species)
        self.box = jnp.asarray(box, dtype=float)
        periodic = np.asarray(pbc)
        if periodic.shape != (3,) or periodic.dtype != bool:
            raise ValueError("pbc must contain three booleans")
        self.pbc = jnp.asarray(periodic)
        table = load_parameters(parameter_file)
        cuts = table[..., 10] + table[..., 11]
        if self.box.shape != (3,) or not np.isfinite(box).all() or np.any(np.asarray(box) <= 0):
            raise ValueError("Expected three positive finite box lengths")
        if np.any(np.asarray(box)[periodic] <= 2 * cuts.max()):
            raise ValueError("Each repeat distance must exceed twice the maximum cutoff")
        self.types = jnp.asarray(np.asarray(species) == 14, dtype=jnp.int32)
        self.table = jnp.asarray(table)
        # Include k whenever any j can use i,j,k, including the i,k,k pair.
        bound = cuts.max(axis=1)
        self.skin = float(skin)
        if capacity < 1 or skin <= 0:
            raise ValueError("Positive neighbor capacity and skin required")
        self.capacity = min(capacity, len(species))
        self.list_radii = jnp.asarray(bound + skin)
        self.bin_width = float(bound.max() + skin)
        self.evaluate = jax.jit(jax.value_and_grad(self.energy))

    def minimum_image(self, delta):
        return delta - self.pbc * self.box * jnp.rint(delta / self.box)

    def wrap(self, positions):
        return jnp.where(self.pbc, positions % self.box, positions)

    @partial(jax.jit, static_argnums=0)
    def allocate(self, x):
        if len(x) > 128:
            return self._cell_neighbors(x)
        delta = x[:, None] - x[None, :]
        delta = self.minimum_image(delta)
        rsq = jnp.sum(delta**2, axis=-1)
        mask = (rsq < self.list_radii[self.types[:, None], self.types[None, :]]**2) & ~jnp.eye(len(x), dtype=bool)
        scores, index = jax.lax.top_k(jnp.where(mask, -rsq, -jnp.inf), self.capacity)
        return Neighbors(x, jnp.where(jnp.isfinite(scores), index, len(x)),
                         jnp.any(mask.sum(axis=1) > self.capacity))

    def _cell_neighbors(self, x):
        # Bin open coordinates over the occupied extent, even if an atom has escaped.
        # Sort occupied cells only. An empty vacuum region consumes no bin storage.
        n = len(x)
        periodic_bins = jnp.maximum(1, jnp.floor(self.box / self.bin_width).astype(int))
        width = jnp.where(self.pbc, self.box / periodic_bins, self.bin_width)
        relative = jnp.where(self.pbc, x % self.box, x - jnp.min(x, axis=0))
        cells = jnp.floor(relative / width).astype(int)
        cells = jnp.where(self.pbc, cells % periodic_bins, cells)
        shape = jnp.where(self.pbc, periodic_bins, cells.max(axis=0)+1)

        def keys(coords):
            return (coords[:, 0]*shape[1] + coords[:, 1])*shape[2] + coords[:, 2]

        cell_keys = keys(cells)
        order = jnp.argsort(cell_keys)
        sorted_keys = cell_keys[order]
        rows = jnp.arange(n)
        offsets = jnp.array(list(product((-1,0,1), repeat=3)))
        def inspect_cell(k, carry):
            offset = offsets[k]
            target = cells + offset
            valid = ((self.pbc | ((target >= 0) & (target < shape))).all(axis=1)
                     & (~self.pbc | (shape > 2) | (offset == 0)
                        | ((shape == 2) & (offset == -1))).all())
            target = jnp.where(self.pbc, target % shape, target)
            target_keys = keys(target)
            left = jnp.searchsorted(sorted_keys, target_keys, side="left")
            right = jnp.searchsorted(sorted_keys, target_keys, side="right")
            size = jnp.where(valid, right-left, 0)
            def inspect_atom(j, carry):
                neighbors, counts = carry
                other = order[jnp.minimum(left+j, n-1)]
                delta = self.minimum_image(x[other] - x)
                within = jnp.sum(delta**2, axis=1) < self.list_radii[self.types, self.types[other]]**2
                include = (j < size) & (other != rows) & within
                # Out-of-bounds writes are dropped. Counts still flag actual overflows.
                slot = jnp.where(include, counts, self.capacity)
                neighbors = neighbors.at[rows, slot].set(other, mode="drop")
                return neighbors, counts + include.astype(int)
            return jax.lax.fori_loop(0, size.max(), inspect_atom, carry)

        empty = jnp.full((n, self.capacity), n, dtype=int)
        index, counts = jax.lax.fori_loop(0, len(offsets), inspect_cell, (empty, jnp.zeros(n, dtype=int)))
        return Neighbors(x, index, (counts > self.capacity).any())

    def update(self, x, neighbors):
        delta = x - neighbors.reference
        delta = self.minimum_image(delta)
        rebuild = jnp.max(jnp.sum(delta**2, axis=1)) >= (self.skin / 2)**2
        return jax.lax.cond(rebuild, lambda: self.allocate(x), lambda: neighbors)

    def energy(self, x, neighbors):
        """Use a current list. Padded entries have a finite dummy displacement."""
        idx = neighbors.index
        valid = idx < len(x)
        safe = jnp.minimum(idx, len(x)-1)
        dr = x[safe] - x[:, None]
        dr = self.minimum_image(dr)
        dr = jnp.where(valid[..., None], dr, jnp.array([1., 0., 0.]))
        r = jnp.linalg.norm(dr, axis=-1)
        unit = dr/r[..., None]
        cos_theta = jnp.einsum("ija,ika->ijk", unit, unit)
        i, j = self.types[:, None], self.types[safe]
        pair = self.table[i, j, j]
        trip = self.table[i[:, :, None], j[:, :, None], j[:, None, :]]
        m, gamma, lam3, c, d, h = [trip[..., t] for t in range(6)]
        # Algebraically equivalent to 1+c²/d²-c²/(d²+(h-cosθ)²).
        diff2 = (h - cos_theta)**2
        angular = gamma * (1 + (c/d)**2 * diff2/(d**2 + diff2))
        distinct = ~jnp.eye(idx.shape[1], dtype=bool)
        mask = valid[:, None, :] & distinct
        rik = r[:, None, :]
        distance_factor = jnp.exp(jnp.power(lam3*(r[:, :, None]-rik), m.astype(int)))
        terms = cutoff(rik, trip[..., 10], trip[..., 11]) * angular * distance_factor
        zeta = jnp.sum(jnp.where(mask, terms, 0.), axis=-1)
        n, beta, lam2, B, radius, width, lam1, A = [pair[..., t] for t in range(6, 14)]
        # Avoid the fractional-power derivative at zero for isolated pairs/padding.
        positive = zeta > 0
        base = jnp.where(positive, beta*zeta, 1.)
        order = jnp.where(positive, (1+base**n)**(-0.5/n), 1.)
        pair_energy = cutoff(r, radius, width) * (A*jnp.exp(-lam1*r) - order*B*jnp.exp(-lam2*r))
        return 0.5*jnp.sum(jnp.where(valid, pair_energy, 0.))

    def checked(self, positions):
        x = jnp.asarray(positions, dtype=float)
        nbr = self.allocate(x)
        if bool(nbr.overflow):
            raise OverflowError("Neighbor capacity exceeded")
        e, grad = self.evaluate(x, nbr)
        if not np.isfinite(e) or not np.isfinite(grad).all():
            raise FloatingPointError("Nonfinite energy or forces")
        return float(e), -np.asarray(grad)


# Names also identify the force model in portable checkpoints. Factories take
# (species, box, capacity=..., pbc=...) and implement the Tersoff model protocol.
POTENTIALS = {
    "tersoff": Tersoff,
    "erhart-albe": partial(Tersoff, parameter_file=PARAM_FILE.with_name("SiC_Erhart-Albe.tersoff")),
}


def register_potential(name, factory):
    if not isinstance(name, str) or not name.strip() or not callable(factory) or name in POTENTIALS:
        raise ValueError("Use a new potential name and a callable model factory")
    POTENTIALS[name] = factory
