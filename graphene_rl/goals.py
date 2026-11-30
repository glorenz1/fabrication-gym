"""Portable graphene goals. Sites refer to the reference lattice; all other constraints use atom IDs."""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class FabricationGoal:
    name: str = "stable sheet"
    si_sites: tuple | None = None
    occupancy: tuple = ()  # (site, atomic number), partial constraints
    positions: tuple = ()  # (atom ID, x, y, z) in Å
    offsets: tuple = ()  # (atom ID, dx, dy, dz) from starting geometry
    required_bonds: tuple = ()
    forbidden_bonds: tuple = ()
    coordination: tuple = ()  # (atom ID, required count)
    buckling: tuple = ()  # (atom ID, sign, minimum absolute height in Å)
    protected_atoms: tuple = ()
    protected_sites: tuple = ()
    tolerance_A: float = 0.15
    min_time_fs: float = 0.0
    maintain: bool = False  # require structural constraints at every MD tick since reset

    @classmethod
    def from_dict(cls, data):
        args = dict(data)
        for key in ("si_sites", "protected_sites", "protected_atoms"):
            if args.get(key) is not None:
                args[key] = tuple(args[key])
        for key in (
            "occupancy",
            "positions",
            "offsets",
            "required_bonds",
            "forbidden_bonds",
            "coordination",
            "buckling",
        ):
            args[key] = tuple(tuple(row) for row in args.get(key, ()))
        return cls(**args)

    @classmethod
    def from_pattern(cls, pattern, lattice):
        # Legacy bonds are expressed in site IDs, already fixed by the verified
        # substitutional site graph. Their compatibility is checked here.
        lattice.validate(pattern)
        return cls(
            name=pattern.pattern,
            si_sites=pattern.sites,
            protected_sites=tuple(int(s) for s in lattice.ids if s not in pattern.editable),
        )

    def points(self, initial):
        return [(a, np.array(x)) for a, *x in self.positions] + [
            (a, initial[a] + x) for a, *x in self.offsets
        ]

    def validate(self, lattice, species, initial_sites, budget):
        n = len(species)

        def idx(a):
            if not isinstance(a, (int, np.integer)) or isinstance(a, bool) or not 0 <= a < n:
                raise ValueError("Atom and site IDs must be in-range integers")

        for group in (self.protected_atoms, self.protected_sites, self.si_sites or ()):
            for a in group:
                idx(a)
            if len(set(group)) != len(group):
                raise ValueError("Duplicate site or atom ID")
        if (
            self.tolerance_A <= 0
            or self.min_time_fs < 0
            or not np.isfinite([self.tolerance_A, self.min_time_fs]).all()
        ):
            raise ValueError("Invalid position tolerance or minimum elapsed time")
        for a, *xyz in (*self.positions, *self.offsets):
            idx(a)
            if len(xyz) != 3 or not np.isfinite(xyz).all():
                raise ValueError("Expected a finite xyz target")
        if len({r[0] for r in (*self.positions, *self.offsets)}) != len(self.positions) + len(self.offsets):
            raise ValueError("Conflicting positional goals for an atom")
        for group in (self.occupancy, self.coordination, self.buckling):
            if len({r[0] for r in group}) != len(group):
                raise ValueError("Duplicate constraint")
        for s, z in self.occupancy:
            idx(s)
            if z not in (6, 14) or (self.si_sites is not None and (s in self.si_sites) != (z == 14)):
                raise ValueError("Incompatible site species")
        for a, c in self.coordination:
            idx(a)
            if not isinstance(c, (int, np.integer)) or not 0 <= c < n:
                raise ValueError("Invalid coordination")
        for a, sign, h in self.buckling:
            idx(a)
            if sign not in (-1, 1) or not np.isfinite(h) or h <= 0:
                raise ValueError("Invalid buckling goal")
        sets = []
        for group in (self.required_bonds, self.forbidden_bonds):
            for a, b in group:
                idx(a)
                idx(b)
                if a == b:
                    raise ValueError("Self bond")
            sets.append({tuple(sorted(pair)) for pair in group})
        if sets[0] & sets[1]:
            raise ValueError("Conflicting bond constraints")
        locked = set(self.protected_sites) | set(initial_sites[list(self.protected_atoms)].tolist())
        si = set(initial_sites[species == 14].tolist())
        desired = dict(self.occupancy)
        if any((z == 14) != (s in si) for s, z in desired.items() if s in locked):
            raise ValueError("Protected site has incompatible target occupancy")
        status = dict(graph="not specified", minimum_exchanges=None, dynamical_accessibility="unverified")
        if self.si_sites is not None or desired:
            editable = tuple(int(s) for s in lattice.ids if s not in locked)
            hops = lattice.graph(editable)
            start = np.array(sorted(si - locked), int)
            if self.si_sites is not None:
                target = set(self.si_sites)
                if len(target) != len(si) or (si ^ target) & locked:
                    raise ValueError("Incompatible Si count or protected occupancy")
                costs = hops[np.ix_(start, np.array(sorted(target - locked), int))]
            else:
                # Optional sites may be assigned to dummy rows. Mandatory Si sites
                # must be reached by real dopants and carbon-only sites are excluded.
                candidates = [s for s in editable if desired.get(s) != 6]
                if len(candidates) < len(start):
                    raise ValueError("Insufficient sites for silicon")
                costs = np.zeros((len(candidates), len(candidates)))
                costs[: len(start)] = hops[np.ix_(start, np.asarray(candidates, int))]
                costs[len(start) :, [desired.get(s) == 14 for s in candidates]] = np.inf
            try:
                rows, cols = linear_sum_assignment(costs)
            except ValueError as err:
                raise ValueError("Target occupancy is unreachable in the editable graph") from err
            distance = int(costs[rows, cols].sum())
            if distance > budget:
                raise ValueError("Target exceeds action/exposure bound for unit exchanges")
            status.update(graph="reachable by ideal neighboring exchanges", minimum_exchanges=distance)
        return status


def goal_metrics(goal, lattice, species, initial_sites, initial, s, md, graph_hops=None):
    si = s.site[species == 14]
    dists = [
        np.linalg.norm(lattice.delta(md["unwrapped"][a] - target)) for a, target in goal.points(initial)
    ]
    bad = sum(not s.graph[a, b] for a, b in goal.required_bonds) + sum(
        s.graph[a, b] for a, b in goal.forbidden_bonds
    )
    bad += sum(s.coordination[a] != c for a, c in goal.coordination)
    occupancy = (
        sum(not np.any((species == z) & (s.site == i)) for i, z in goal.occupancy)
        if goal.si_sites is None
        else 0
    )
    hops = 0.0
    if goal.si_sites is not None:
        occupancy += len(set(goal.si_sites) - set(si))
        if len(si):
            distances = lattice.hops if graph_hops is None else graph_hops
            cost = distances[np.ix_(np.maximum(si, 0), goal.si_sites)].astype(float)
            cost[~np.isfinite(cost)] = len(species)
            cost[si < 0] = len(species)
            r, c = linear_sum_assignment(cost)
            hops = float(cost[r, c].sum())
    protected = list(goal.protected_atoms) + list(
        np.flatnonzero(np.isin(initial_sites, goal.protected_sites))
    )
    protected_ok = bool(np.all(s.site[protected] == initial_sites[protected]))
    height = sum(max(0.0, h - sign * s.height[a]) for a, sign, h in goal.buckling)
    geometry = float(sum(dists))
    success = bool(
        max(dists, default=0) <= goal.tolerance_A
        and occupancy == bad == 0
        and height == 0
        and protected_ok
        and s.intact
        and not s.collision
        and md["time_fs"] + 1e-10 >= goal.min_time_fs
    )
    return dict(
        geometry=geometry,
        hops=hops,
        occupancy=int(occupancy),
        bond_errors=int(bad),
        height_error=float(height),
        protected_ok=protected_ok,
        satisfied=success,
    )


def save_goals(path, goals, lattice):
    Path(path).write_text(
        json.dumps(
            dict(
                format="graphene-goals-v1",
                shape=[lattice.nx, lattice.ny],
                box=lattice.box.tolist(),
                pbc=lattice.pbc,
                goals=[asdict(g) for g in goals],
            ),
            indent=2,
            default=int,
        )
    )


def load_goals(path, lattice):
    d = json.loads(Path(path).read_text())
    if (
        d.get("format") != "graphene-goals-v1"
        or d["shape"] != [lattice.nx, lattice.ny]
        or tuple(d["pbc"]) != lattice.pbc
        or not np.allclose(d["box"], lattice.box)
    ):
        raise ValueError("Goal file does not match this cell")
    return tuple(FabricationGoal.from_dict(g) for g in d["goals"])
