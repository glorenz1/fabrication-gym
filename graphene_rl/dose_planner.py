"""Risk- and dose-weighted graph planning for the declared surrogate kernel."""
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import linear_sum_assignment


def exposure_cost(dose, damage, unintended):
    """Public planner tradeoff in synthetic exposure units."""
    return dose + .7 + 22 * damage + 2 * unintended


def _cost_to_goal(env):
    costs = np.zeros_like(env.lattice.adj, dtype=float)
    for i in env.target.editable:
        rates = env.sensitive_rates if env.sensitive[i] and env.synthetic else env.rates
        # Expected cost of retries plus terminal damage risk and correcting stray moves.
        unit_cost = exposure_cost(np.arange(1,4), np.array(rates.damage), np.array(rates.unintended))
        reach_cost = np.min(unit_cost / np.maximum(1e-6,rates.exchange))
        neighbors = env.lattice.neighbors[i]
        costs[neighbors[env.editable[neighbors]],i] = reach_cost
    return dijkstra(costs,directed=True)[:,env.target.sites]


def dose_action(env):
    if env.planning_cost is None:
        env.planning_cost = _cost_to_goal(env)
    costs = env.planning_cost
    si = env.transitions.site_of_atom[:env.transitions.count]
    def distance(sites):
        matrix = costs[sites]
        return float(matrix[linear_sum_assignment(matrix)].sum())

    before = distance(si)
    best = None
    for slot, atom in enumerate(env.slots):
        moves = np.flatnonzero(env.legal[slot])
        gains = []
        for direction in moves:
            moved = si.copy()
            moved[atom] = env.lattice.neighbors[si[atom],direction]
            gains.append(before-distance(moved))
        for i,direction in enumerate(moves):
            site = env.lattice.neighbors[si[atom],direction]
            rates = env.sensitive_rates if env.synthetic and env.sensitive[site] else env.rates
            stray_gain = (sum(gains)-gains[i])/(len(gains)-1) if len(gains)>1 else 0.
            for level in range(min(3,env.dose_limit-env.exposure)):
                progress = rates.exchange[level]*gains[i] + rates.unintended[level]*stray_gain
                cost = exposure_cost(level+1, rates.damage[level], rates.unintended[level])
                score = (progress/cost, progress, -level, -slot, -int(direction))
                if best is None or score > best[0]:
                    best = score, [slot,int(direction),level]
    return best[1]


def single_si_completion(env):
    """Exact first-action completion probabilities under optimal continuation for a single Si."""
    if env.transitions.count != 1 or env.mode == "physical":
        raise ValueError("The finite-horizon oracle requires one Si and a prescribed exchange model")
    g = env.lattice
    neighbors = g.neighbors
    valid = env.editable[:,None] & env.editable[neighbors]
    goal = env.target.sites[0]
    remaining = env.dose_limit-env.exposure
    value = np.zeros((remaining+1,len(g.ids)))
    value[:,goal] = 1.
    first = np.zeros((3,3))
    origin = env.transitions.site_of_atom[0]
    for _ in range(env.budget-env.steps):
        updated = np.zeros_like(value)
        for level in range(min(3,remaining)):
            cost = level+1
            old = value[:-cost]
            landing = old[:,neighbors]
            alternatives = valid.sum(axis=1,keepdims=True)-valid
            sums = (landing*valid).sum(axis=2,keepdims=True)-landing*valid
            stray = np.where(alternatives>0,sums/np.maximum(alternatives,1),old[:,:,None])
            law = env.sensitive_rates if env.synthetic else env.rates
            def probability(field):
                return np.where(env.sensitive[neighbors],getattr(law,field)[level],getattr(env.rates,field)[level])
            hit, slip, damage = (probability(k) for k in ("exchange","unintended","damage"))
            q = (hit*landing + slip*stray + (1-hit-slip-damage)*old[:,:,None])*valid
            updated[cost:] = np.maximum(updated[cost:],q.max(axis=2))
            first[:,level] = q[-1,origin]
        updated[:,goal] = 1.
        value = updated
    return first
