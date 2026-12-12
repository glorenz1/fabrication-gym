"""User-defined substitution patterns on the periodic honeycomb graph."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .lattice import Lattice, TargetStructure, matching_distance
from .fabrication_tasks import exchange_witness


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


@dataclass(frozen=True)
class StructureDesign:
    """Si sites and constraints on a periodic sheet of 4 * nx * ny sites.

    The target count sets the conserved number of dopants. An explicit initial
    pattern is used when manual=True. Otherwise starts are generated at reset.
    """

    name: str
    nx: int
    ny: int
    target: tuple
    protected: tuple = ()
    sensitive: tuple = ()
    initial: tuple | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Give the structure a name")
        if type(self.nx) is not int or self.nx < 2 or type(self.ny) is not int or self.ny < 1:
            raise ValueError("Periodic honeycomb cells require nx >= 2 and ny >= 1")
        capacity = 4 * self.nx * self.ny
        for key in ("target", "protected", "sensitive", "initial"):
            group = getattr(self, key)
            if group is None and key == "initial":
                continue
            if not isinstance(group, (list, tuple, set, np.ndarray)) or any(
                isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                or not 0 <= i < capacity for i in group
            ) or len(set(group)) != len(group):
                raise ValueError(f"{key} must contain distinct in-range integer sites")
            object.__setattr__(self, key, tuple(sorted(map(int, group))))
        if not self.target or len(self.target) >= capacity - len(self.protected):
            raise ValueError("Choose at least one target Si and leave an editable carbon for exchange")
        if set(self.protected).intersection((*self.target, *self.sensitive, *(self.initial or ()))):
            raise ValueError("Protected sites must remain ordinary carbon")
        if self.initial is not None and (len(self.initial) != len(self.target) or self.initial == self.target):
            raise ValueError("Manual starts need the same silicon count and a distinct arrangement")

    @property
    def dopant_count(self):
        """Number of silicon atoms, conserved throughout the episode."""
        return len(self.target)

    def save(self, path):
        return write_json(path, dict(format="graphene-design-v1", structure=asdict(self)))

    @classmethod
    def load(cls, path):
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("format") != "graphene-design-v1":
            raise ValueError("Expected a graphene-design-v1 structure")
        return cls(**doc["structure"])


@dataclass(frozen=True)
class RunSettings:
    displacement: int = 2
    actions: int = 24
    exposure: int = 40
    scenario: str = "fabrication"

    def __post_init__(self):
        if any(type(i) is not int or i < 1 for i in (self.displacement, self.actions, self.exposure)):
            raise ValueError("Displacement, action limit and exposure budget must be positive integers")
        if self.displacement > min(self.actions, self.exposure):
            raise ValueError("The requested displacement exceeds an episode budget")
        if self.scenario not in ("fabrication", "stochastic"):
            raise ValueError("Choose the fabrication or stochastic synthetic rate table")


def episode_target(design, settings, rng, *, manual=False, lattice=None):
    """Generate an exact matching-distance start using legal reverse exchanges."""
    lattice = lattice if lattice is not None else Lattice(design.nx, design.ny)
    if (lattice.nx, lattice.ny) != (design.nx, design.ny):
        raise ValueError("The design and lattice dimensions differ")
    locked = set(design.protected)
    editable = tuple(int(i) for i in lattice.ids if i not in locked)

    def target(initial):
        return TargetStructure(tuple(sorted(initial)), design.target, design.name, editable,
                               sensitive=design.sensitive, dose_limit=settings.exposure)

    if manual:
        if design.initial is None:
            raise ValueError("Draw an initial configuration first")
        result = target(design.initial)
        exchange_witness(lattice, result, settings.actions, max_dopants=len(design.target))
        return result

    rng = np.random.default_rng(rng)
    costs = lattice.target_distances(editable, design.target)
    goal = design.target
    if not any(j not in locked and j not in goal for i in goal for j in lattice.neighbors[i]):
        raise ValueError("No Si has an editable neighboring carbon")
    # Each target can contribute at most its component's eccentricity.
    if settings.displacement > np.where(np.isfinite(costs), costs, 0).max(axis=0).sum():
        raise ValueError("Requested displacement exceeds the editable graph distance bound")

    visited = {goal}

    def outward(state, distance):
        current = set(state)
        moves = [(i, int(j)) for i in state for j in lattice.neighbors[i]
                 if j not in locked and j not in current]
        for index in rng.permutation(len(moves)):
            origin, dest = moves[index]
            candidate = tuple(sorted((current - {origin}) | {dest}))
            if candidate not in visited and matching_distance(costs, candidate) == distance:
                yield candidate

    # Retain alternatives at each depth instead of restarting at the target
    # when a feasible outward walk enters a cul-de-sac.
    stack = [outward(goal, 1)]
    state_limit = max(4096, 64 * settings.displacement)
    while stack:
        candidate = next(stack[-1], None)
        if candidate is None:
            stack.pop()
            continue
        if len(stack) == settings.displacement:
            return target(candidate)
        visited.add(candidate)
        if len(visited) >= state_limit:
            raise ValueError(f"Start search reached its {state_limit}-state limit at the requested displacement")
        stack.append(outward(candidate, len(stack) + 1))
    raise ValueError("No reachable start has the requested displacement on this editable graph")
