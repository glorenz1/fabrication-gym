"""Reachable substitutional targets on the periodic honeycomb site graph."""
from dataclasses import dataclass, asdict
from functools import cached_property, lru_cache
from hashlib import sha256
from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from fabrication_gym.physics.geometry import create_graphene


@dataclass(frozen=True)
class TargetStructure:
    initial: tuple
    sites: tuple
    pattern: str
    editable: tuple
    required_bonds: tuple = ()
    forbidden_bonds: tuple = ()
    coordination: int = 3
    sensitive: tuple = ()
    dose_limit: int | None = None

    def occupancy(self, lattice):
        return np.isin(lattice.ids, self.sites)

    def positions(self, lattice):
        return lattice.positions[list(self.sites)].copy()

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        values = dict(data)
        for key in ("initial", "sites", "editable"):
            values[key] = tuple(values[key])
        values["sensitive"] = tuple(values.get("sensitive", ()))
        for key in ("required_bonds", "forbidden_bonds"):
            values[key] = tuple(tuple(pair) for pair in values.get(key, ()))
        return cls(**values)


class Lattice:
    def __init__(self, nx=4, ny=3, *, pbc=(True,True,False), bond=1.460601, vacuum=30.):
        self.nx, self.ny = nx, ny
        self.bond = bond
        self.pbc = tuple(pbc)
        if np.shape(pbc)!=(3,) or np.asarray(pbc).dtype!=bool:
            raise ValueError("Expected three boolean boundary flags")
        self.positions, _, self.box = create_graphene(nx, ny, bond_length=self.bond, vacuum=vacuum)
        self.ids = np.arange(len(self.positions))
        if all(self.pbc[:2]):
            # The reference sheet is planar. Query local pairs in its periodic xy box.
            tree = cKDTree(self.positions[:, :2] % self.box[:2], boxsize=self.box[:2])
            pairs = tree.query_pairs(self.bond * (1 + 1e-5) + 1e-8, output_type="ndarray")
            delta = self.delta(self.positions[pairs[:, 0]] - self.positions[pairs[:, 1]])
            pairs = pairs[np.isclose(np.linalg.norm(delta, axis=1), self.bond)]
            self.edges = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        else:
            delta = self.delta(self.positions[None, :] - self.positions[:, None])
            adj = np.isclose(np.linalg.norm(delta, axis=-1), self.bond)
            self.edges = np.column_stack(np.where(np.triu(adj, 1)))
        i, j = self.edges.T
        self.topology = csr_matrix((np.ones(2*len(i), bool), (np.r_[i, j], np.r_[j, i])),
                                   shape=(len(self.ids), len(self.ids)))
        degrees = np.diff(self.topology.indptr)
        if all(self.pbc[:2]) and not np.all(degrees == 3):
            raise ValueError("Each graphene site must have three distinct neighbors")
        self.neighbors = (self.topology.indices.reshape(-1, 3) if np.all(degrees == 3)
                          else tuple(np.split(self.topology.indices, self.topology.indptr[1:-1])))
        self._distance_key = None

    @cached_property
    def adj(self):
        return self.topology.toarray()

    @cached_property
    def hops(self):
        return shortest_path(self.topology, directed=False, unweighted=True).astype(int)

    @cached_property
    def diameter(self):
        return self.hops.max()

    def target_distances(self, editable, sites):
        """N by K exact distances to this target, cached for the current drawing."""
        key = tuple(editable), tuple(sites)
        if key != self._distance_key:
            allowed = np.zeros(len(self.ids), dtype=bool)
            allowed[list(editable)] = True
            graph = self.topology
            if not allowed.all():
                graph = graph.multiply(allowed[:, None]).multiply(allowed).tocsr()
                graph.eliminate_zeros()
            distances = shortest_path(graph, directed=False, unweighted=True, indices=list(sites)).T
            distances.flags.writeable = False
            self._distances, self._distance_key = distances, key
        return self._distances

    def delta(self, vector):
        return vector - np.rint(vector / self.box) * self.box * self.pbc

    def graph(self, editable):
        if len(editable) == len(self.ids):
            return self.hops
        adj = self.adj.copy()
        locked = ~np.isin(self.ids, editable)
        adj[locked, :] = adj[:, locked] = False
        return shortest_path(adj, directed=False, unweighted=True)

    def validate(self, target, *, max_dopants=3):
        initial, sites, region = map(tuple, (target.initial, target.sites, target.editable))
        for group in (region, initial, sites):
            if not group or len(set(group)) != len(group) or any(
                not isinstance(i, (int, np.integer)) or not 0 <= i < len(self.ids) for i in group
            ):
                raise ValueError("Supply distinct, in-range integer sites")
        if not 1 <= len(sites) == len(initial) <= max_dopants or set(initial) == set(sites):
            raise ValueError(f"Supply 1–{max_dopants} dopants and a distinct target")
        if not set(initial + sites) <= set(region):
            raise ValueError("Initial and target dopants must lie in the editable region")
        _, labels = connected_components(self.topology[list(region)][:, list(region)], directed=False)
        components = dict(zip(region, labels))
        if sorted(components[i] for i in initial) != sorted(components[i] for i in sites):
            raise ValueError("Target is unreachable within the editable region")
        if (len(set(target.sensitive)) != len(target.sensitive)
                or any(not isinstance(i, (int, np.integer)) or i not in region for i in target.sensitive)):
            raise ValueError("Sensitive sites must be distinct editable site IDs")
        if target.dose_limit is not None and (type(target.dose_limit) is not int or target.dose_limit < 1):
            raise ValueError("Dose limit must be a positive integer")
        if target.coordination != 3:
            raise ValueError("Substitutional targets require threefold coordination")
        for bonds, expected in ((target.required_bonds, True), (target.forbidden_bonds, False)):
            for i, j in bonds:
                if any(not isinstance(k, (int, np.integer)) or k not in self.ids for k in (i,j)) or i == j:
                    raise ValueError("Invalid site bond")
                if (j in self.neighbors[i]) != expected:
                    raise ValueError("Bond constraints conflict with substitutional lattice topology")


@lru_cache(maxsize=3)
def assignments(count):
    return np.array(list(permutations(range(count))))


def match(hops, current, target):
    """Minimum total graph hops, with one assignment per indistinguishable dopant."""
    current, target = np.asarray(current), np.asarray(target)
    if len(current) > 3:
        costs = hops[np.ix_(current, target)]
        rows, cols = linear_sum_assignment(costs)
        distances = costs[rows, cols]
        return int(distances.sum()), target[cols], distances
    choices = assignments(len(current))
    distances = hops[current[:, None], target[choices].T].T
    best = np.argmin(distances.sum(axis=1))
    return int(distances[best].sum()), target[choices[best]], distances[best]


def matching_distance(target_costs, occupied):
    costs = target_costs[np.asarray(occupied)]
    return int(costs[linear_sum_assignment(costs)].sum())


def split_for(sites):
    key = ",".join(str(i) for i in sorted(sites)).encode("ascii")
    return "test" if int.from_bytes(sha256(key).digest()[:4], "big") % 4 == 0 else "train"


def generate_target(lattice, level=1, seed=0, split="train", pattern=None):
    """Scramble a product via legal reverse exchanges. The reverse path is a witness."""
    if level not in range(1, 6) or split not in ("train", "test", "any"):
        raise ValueError("Use curriculum level 1–5 and split train, test or any")
    rng = np.random.default_rng(seed)
    patterns = {1: ("single",), 2: ("single",), 3: ("pair",), 4: ("line", "L"), 5: ("line", "L")}
    if pattern is not None and pattern not in patterns[level]:
        raise ValueError("Pattern is unavailable at this level")
    region = tuple(map(int, lattice.ids))
    for _ in range(4096):
        kind = pattern or str(rng.choice(patterns[level]))
        center = int(rng.choice(lattice.ids))
        left = lattice.positions[center] - [np.sqrt(3)*lattice.bond, 0, 0]
        right = 2*lattice.positions[center] - left
        def nearest(point):
            return int(np.argmin(np.linalg.norm(lattice.delta(lattice.positions-point), axis=1)))
        vertical = min(lattice.neighbors[center], key=lambda j: abs(lattice.delta(lattice.positions[j]-lattice.positions[center])[0]))
        sites = {"single": (center,), "pair": (center, int(rng.choice(lattice.neighbors[center]))),
                 "line": (nearest(left), center, nearest(right)), "L": (nearest(left), center, int(vertical))}[kind]
        sites = tuple(sorted(sites))
        if len(set(sites)) != len(sites) or (split != "any" and split_for(sites) != split):
            continue
        current = list(sites)
        steps = 1 if level == 1 else int(rng.integers(2, 5 if level == 2 else 7))
        for _ in range(steps):
            moves = [(i, int(j)) for i, s in enumerate(current) for j in lattice.neighbors[s] if j not in current]
            i, dest = moves[rng.integers(len(moves))]
            current[i] = dest
        distance = match(lattice.hops, current, sites)[0]
        if distance < (1 if level == 1 else 2):
            continue
        required = tuple((i,j) for i in sites for j in sites if i < j and lattice.adj[i,j])
        return TargetStructure(tuple(sorted(current)), sites, kind, region, required)
    raise ValueError("No reachable target found for this lattice, pattern and split")
