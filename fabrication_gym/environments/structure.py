"""Sparse bond topology for orthorhombic cells with mixed boundary conditions."""
from itertools import combinations_with_replacement

import numpy as np
from scipy.spatial import cKDTree


class StructureGoal:
    def __init__(self, initial, pbc, goal_ids, coordination, required, forbidden, bond_cutoffs=None):
        self.goal_ids = goal_ids
        self.editable = set(goal_ids)
        self.box = initial.box
        self.pbc = pbc
        elements, self.types = np.unique(initial.species, return_inverse=True)
        if bond_cutoffs is None:
            if not set(elements) <= {6, 14}:
                raise ValueError("Specify bond_cutoffs in Å for each element pair in this material")
            from fabrication_gym.physics.potentials import load_parameters
            table = load_parameters()
            bond_cutoffs = {(i,j): sum(table[int(i==14), int(j==14), int(j==14), 10:12])
                            for i,j in combinations_with_replacement(elements, 2)}
        cuts = {tuple(sorted(pair)): r for pair, r in bond_cutoffs.items()}
        if any(pair not in cuts or not np.isfinite(cuts[pair]) or cuts[pair] <= 0
               for pair in combinations_with_replacement(elements, 2)):
            raise ValueError("Each element pair needs a finite positive bond cutoff in Å")
        self.cutoffs = np.array([[cuts[tuple(sorted((i,j)))] for j in elements] for i in elements])
        self.required = self._edges(required, len(self.types))
        self.forbidden = self._edges(forbidden, len(self.types))
        if self.required & self.forbidden:
            raise ValueError("A bond cannot be both required and forbidden")
        original = self.bonds(initial.positions)
        self.original_coord = self._coordination(original)
        self.expected = self.original_coord.copy()
        self.expected[goal_ids] = np.maximum(1, self.expected[goal_ids])
        for i, count in (coordination or {}).items():
            if i not in self.editable or not isinstance(count, (int, np.integer)) or not 0 <= count < len(self.types):
                raise ValueError("Expected a valid coordination number for a goal atom")
            self.expected[i] = count
        self.original_scaffold = self._scaffold(original)

    @staticmethod
    def _edges(pairs, count):
        edges = set()
        for i, j in pairs:
            if not all(isinstance(v, (int, np.integer)) and 0 <= v < count for v in (i, j)) or i == j:
                raise ValueError("Expected pairs of distinct atom IDs")
            edges.add(tuple(sorted((i, j))))
        return edges

    def bonds(self, positions):
        points = np.where(self.pbc, np.mod(positions, self.box), positions)
        tree = cKDTree(points, boxsize=self.box * self.pbc)
        pairs = tree.query_pairs(self.cutoffs.max(), output_type="ndarray")
        i, j = pairs.T
        delta = points[i] - points[j]
        delta -= self.pbc * self.box * np.rint(delta / self.box)
        allowed = np.sum(delta**2, axis=1) < self.cutoffs[self.types[i], self.types[j]]**2
        return set(map(tuple, pairs[allowed].tolist()))

    def _coordination(self, bonds):
        return np.bincount(np.asarray(list(bonds), dtype=int).ravel(), minlength=len(self.types))

    def _scaffold(self, bonds):
        return {edge for edge in bonds - self.required - self.forbidden if self.editable.isdisjoint(edge)}

    def evaluate(self, positions):
        bonds = self.bonds(positions)
        coord = self._coordination(bonds)
        damaged = (coord < np.minimum(self.original_coord, self.expected)) | (coord > np.maximum(self.original_coord, self.expected))
        for i, j in self.original_scaffold ^ self._scaffold(bonds):
            damaged[i] = damaged[j] = True
        topology = (np.array_equal(coord[self.goal_ids], self.expected[self.goal_ids])
                    and self.required <= bonds and self.forbidden.isdisjoint(bonds))
        return {edge for edge in bonds if not self.editable.isdisjoint(edge)}, damaged, bool(topology)
