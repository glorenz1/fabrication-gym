"""Reference policies for the public site-graph observation and legal-action mask."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from .dose_planner import exposure_cost
from fabrication_gym.simulation.training_transitions import FABRICATION_RATES


@lru_cache(maxsize=4)
def _public_distances(neighbor_bytes, protected_bytes, targets, entry_bytes):
    """Static policy inputs only. Cache at most four N by K distance tables."""
    neighbors = np.frombuffer(neighbor_bytes, np.int32).reshape(-1, 3)
    protected = np.frombuffer(protected_bytes, bool)
    origins, directions = np.where(neighbors >= 0)
    destinations = neighbors[origins, directions]
    allowed = ~(protected[origins] | protected[destinations])
    origins, destinations = origins[allowed], destinations[allowed]
    weights = np.ones(len(origins)) if entry_bytes is None else np.frombuffer(entry_bytes, np.float64)[destinations]
    graph = csr_matrix((weights, (origins, destinations)), shape=(len(neighbors), len(neighbors)))
    if entry_bytes is None:
        return shortest_path(graph, directed=False, unweighted=True, indices=list(targets)).T
    # Preserve the forward accumulation order of the historical weighted planner
    # (including its deterministic tie breaks). Bound scratch space per batch.
    costs = np.empty((len(neighbors), len(targets)))
    for start in range(0, len(neighbors), 32):
        rows = np.arange(start, min(start + 32, len(neighbors)))
        costs[rows] = shortest_path(graph, directed=True, indices=rows)[:, targets]
    return costs


def public_action(task, obs, mask, rng, controller):
    """Benchmark baselines consume the same compact observation, public task law and mask."""
    legal = np.flatnonzero(mask)
    if not len(legal):
        raise ValueError("No applicable beam actions")
    if controller == "random":
        return int(rng.choice(legal))
    if controller not in ("greedy", "dose_aware", "planner"):
        raise ValueError("Unknown controller")
    distance_prior = False
    if task != "custom":
        from fabrication_gym.environments.tasks import PROFILES
        distance_prior = task in PROFILES[:2]
    sites = np.flatnonzero(obs["si_at_site"])
    sites = sites[np.argsort(obs["atom_at_site"][sites])]
    targets = np.flatnonzero(obs["target_si"][0])
    neighbors = obs["neighbors"]
    entry_bytes = None
    if controller == "planner":
        rates = obs["site_rates"]
        costs = exposure_cost(np.arange(1, 4), rates[:, :, 2], rates[:, :, 1])
        entry_cost = np.min(costs / np.maximum(rates[:, :, 0], 1e-6), axis=1)
        entry_bytes = entry_cost.astype(np.float64).tobytes()
    hops = _public_distances(neighbors.astype(np.int32, copy=False).tobytes(),
                             obs["protected"].astype(bool).tobytes(), tuple(targets), entry_bytes)

    def distance(occupied):
        costs = hops[occupied]
        rows, cols = linear_sum_assignment(costs)
        return costs[rows, cols].sum()

    distance_now = distance(sites)
    gain = {}
    commands = {}
    for action in legal:
        si, direction, level = np.unravel_index(action, (len(mask)//9, 3, 3))
        dest = neighbors[sites[si], direction]
        commands[action] = (si, dest, level)
        if (si, dest) not in gain:
            moved = sites.copy()
            moved[si] = dest
            gain[si, dest] = distance_now - distance(moved)

    neighbors_by_slot = defaultdict(list)
    for (si, dest), value in gain.items():
        neighbors_by_slot[si].append((dest, value))

    def score(action):
        si, dest, level = commands[action]
        progress = gain[si, dest]
        dose = level + 1
        if controller == "greedy":
            return progress, -dose, -action
        other = [v for d, v in neighbors_by_slot[si] if d != dest]
        if distance_prior:
            # First-hop approximation on the public, ideal 1.460601 Å honeycomb.
            # At the commanded carbon its distance rate is 1/s.
            off = 1 / (1 + 3 * (4 * 1.460601 / 1.42)**2)
            total = 1 + 2 * off
            expected = -np.expm1(-total*dose) * (progress + off*sum(other)) / total
            return expected/dose, progress, -action
        if "site_rates" in obs:
            intended, slip, damage, _ = obs["site_rates"][dest, level]
        else:
            law = FABRICATION_RATES  # v1 multi-Si task's published table
            intended, slip, damage = law.exchange[level], law.unintended[level], law.damage[level]
        expected = intended*progress + slip*(np.mean(other) if other else 0.)
        return expected/exposure_cost(dose, damage, slip), progress, -action

    return int(max(legal, key=score))
