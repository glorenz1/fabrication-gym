"""Versioned substitutional patterns and the finite-dose fabrication task distributions."""
import json
from pathlib import Path

import numpy as np
from .target_generator import TargetStructure, match, matching_distance, split_for


def exchange_witness(lattice, target, budget, *, max_dopants=3):
    """Construct a collision-free path for indistinguishable Si within both budgets."""
    lattice.validate(target, max_dopants=max_dopants)
    costs = lattice.target_distances(target.editable, target.sites)
    current = np.array(target.initial)
    distance = matching_distance(costs, current)
    if distance > min(budget, target.dose_limit if target.dose_limit is not None else budget):
        raise ValueError(f"Target needs at least {distance} successful unit exposures")
    route = []
    while distance:
        for i, origin in enumerate(current):
            for dest in lattice.neighbors[origin]:
                if dest in current or dest not in target.editable:
                    continue
                candidate = current.copy()
                candidate[i] = dest
                if matching_distance(costs, candidate) < distance:
                    route.append((int(origin), int(dest)))
                    current = candidate
                    distance -= 1
                    break
            else:
                continue
            break
        else:
            raise ValueError("No legal path to target within the editable region")
    return route


def target_document(lattice, target, action_limit):
    path = exchange_witness(lattice, target, action_limit)
    return dict(format="graphene-substitution-v1", lattice=[lattice.nx,lattice.ny],
                action_limit=action_limit, target=target.as_dict(), unit_exchange_witness=path)


def save_target(path, lattice, target, action_limit):
    doc = target_document(lattice, target, action_limit)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2)+"\n")


def load_target(path, lattice):
    doc = json.loads(Path(path).read_text())
    if doc.get("format") != "graphene-substitution-v1" or doc.get("lattice") != [lattice.nx,lattice.ny]:
        raise ValueError("Target must use this periodic graphene lattice and the substitution-v1 format")
    budget = doc["action_limit"]
    if type(budget) is not int or budget < 1:
        raise ValueError("Invalid action limit")
    target = TargetStructure.from_dict(doc["target"])
    exchange_witness(lattice, target, budget)
    return target, budget


def fabrication_target(lattice, seed, condition, split, count=None, action_limit=22):
    """Sample mixed products and 3–9 total hops; protected regions obstruct both swaps and slips."""
    if condition not in ("open","guarded") or split not in ("train","test","any"):
        raise ValueError("Unknown fabrication condition or split")
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1,4)) if count is None else count
    if n not in (1,2,3):
        raise ValueError("Choose one to three dopants")
    ids = lattice.ids
    for _ in range(2048):
        start = int(rng.choice(ids))
        product = [start]
        while len(product) < n:
            # Interacting clusters and freely placed dopants both occur.
            pool = lattice.neighbors[rng.choice(product)] if rng.random() < .65 else ids
            site = int(rng.choice(pool))
            if site not in product:
                product.append(site)
        sites = tuple(sorted(product))
        if split != "any" and split_for(sites) != split:
            continue
        available = np.setdiff1d(ids, sites)
        blocked = rng.choice(available, 6, replace=False) if condition == "guarded" else []
        region = tuple(int(i) for i in np.setdiff1d(ids, blocked))
        initial = tuple(sorted(map(int, rng.choice(region,n,replace=False))))
        hops = lattice.graph(region)
        if not np.isfinite(hops[np.ix_(initial,sites)]).all():
            continue
        distance = match(hops,initial,sites)[0]
        if not 3 <= distance <= min(9, action_limit):
            continue
        sensitive = ()
        if condition == "guarded":
            sensitive = tuple(sorted(map(int,rng.choice(region, 11, replace=False))))
        dose = min(3*action_limit, (2*distance+4 if condition == "guarded" else 3*distance+5))
        return TargetStructure(initial, sites, f"{condition}-{n}Si", region, sensitive=sensitive, dose_limit=dose)
    raise ValueError("Could not generate a reachable fabrication task for these limits")


def check_rate_support(lattice, target, action_limit, ordinary, sensitive):
    """Check positive-probability reachability when configured success channels can vanish."""
    from heapq import heappop, heappush

    dose_limit = target.dose_limit if target.dose_limit is not None else 3*action_limit
    region, vulnerable = set(target.editable), set(target.sensitive)
    hops = lattice.graph(target.editable)
    start, goal = tuple(sorted(target.initial)), tuple(sorted(target.sites))
    frontier = [(match(hops,start,goal)[0],0,0,start)]
    costs = {}
    while frontier:
        _, spent, steps, state = heappop(frontier)
        if state == goal:
            return
        labels = costs.setdefault(state,[])
        if any(d <= spent and s <= steps for d,s in labels):
            continue
        labels[:] = [(d,s) for d,s in labels if d < spent or s < steps]
        labels.append((spent,steps))
        if steps == action_limit:
            continue
        for i, site in enumerate(state):
            neighbors = [int(j) for j in lattice.neighbors[site] if j in region and j not in state]
            for dest in neighbors:
                prices = []
                for aim in neighbors:
                    rate = sensitive if aim in vulnerable else ordinary
                    probabilities = rate.exchange if aim == dest else rate.unintended
                    prices.extend(k+1 for k,p in enumerate(probabilities) if p>0)
                if not prices:
                    continue
                moved = list(state)
                moved[i] = dest
                moved = tuple(sorted(moved))
                cost = spent + min(prices)
                remaining = match(hops,moved,goal)[0]
                if cost+remaining <= dose_limit and steps+1+remaining <= action_limit:
                    heappush(frontier,(cost+remaining,cost,steps+1,moved))
    raise ValueError("No positive-probability route fits the configured rates and budgets")
