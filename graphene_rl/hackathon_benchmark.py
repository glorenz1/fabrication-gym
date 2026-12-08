"""Paired held-out evaluation with timing inclusive of reset, policy and step."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from .dose_planner import exposure_cost
from .training_transitions import FABRICATION_RATES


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
        from .hackathon import PROFILES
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


def evaluate(seeds, *, suite="v1", split="held_out"):
    from .hackathon import PROFILES, V2_PROFILES, choose_action, make_hackathon_env, variant_count
    tasks = {"v1": PROFILES, "v2": V2_PROFILES, "all": PROFILES + V2_PROFILES}[suite]
    if split == "validation" and suite != "v2":
        raise ValueError("Only v2 defines a validation split")
    rows = []
    for task in tasks:
        for variant in range(variant_count(task, split)):
            env = make_hackathon_env(task, split=split, variant=variant)
            try:
                # Exclude first-call initialization from episode timing.
                env.reset(seed=0)
                env.step(int(np.flatnonzero(env.legal_action_mask())[0]))
                for seed in seeds:
                    for controller in ("random","greedy","dose_aware"):
                        tic = perf_counter()
                        rng = np.random.default_rng(seed + 10000)
                        obs, info = env.reset(seed=seed)
                        actions = invalid = damage = rejected = unsupported = charged = intended = unintended = 0
                        dwell = 0.
                        while True:
                            if suite == "v1":
                                action = choose_action(env, controller, rng)
                            else:
                                action = public_action(task, obs, info["model_applicability_mask"], rng, controller)
                            obs, _, done, truncated, info = env.step(action)
                            r = info["action_receipt"]
                            actions += 1
                            charged += r["exposure"]["charged"]
                            dwell += r["exposure"]["modeled_dwell_s"] or 0
                            invalid += r["backend_event"] == "invalid"
                            damage += r["synthetic_damage"]
                            rejected += r["realization_success"] is False
                            unsupported += info.get("response_supported") is False
                            if r["backend"] == "putting_dune":
                                for hop in r["sampled_events"] or []:
                                    intended += hop["to_site"] == r["command"]["focus_site_id"]
                                    unintended += hop["to_site"] != r["command"]["focus_site_id"]
                            else:
                                intended += r["backend_event"] == "synthetic exchange"
                                unintended += r["backend_event"] == "synthetic unintended"
                            if done or truncated:
                                break
                        rows.append(dict(task=task, split=split, variant=variant, seed=seed, controller=controller,
                                         backend=r["backend"], complete=r["goal_complete"], actions=actions,
                                         target_error_hops=min(g["hops"] for g in info["goal_metrics"]),
                                         termination_reason=info["termination_reason"],
                                         exposure_unit=r["exposure"]["unit"], exposure=charged,
                                         delivered_dwell_s=dwell if r["backend"]=="putting_dune" else None,
                                         synthetic_damage=damage, invalid=invalid, realization_failures=rejected,
                                         unsupported=unsupported, intended=intended, unintended=unintended,
                                         elapsed_s=perf_counter()-tic))
            finally:
                env.close()
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"],row["controller"]].append(row)
    summary = []
    for (task,controller), group in groups.items():
        total = lambda k: sum(r[k] for r in group)
        n = len(group)
        summary.append(dict(task=task, controller=controller, episodes=n, completed=total("complete"),
                            mean_exposure=total("exposure")/n, damage=total("synthetic_damage"),
                            mean_target_error_hops=total("target_error_hops")/n,
                            invalid=total("invalid"), realization_failures=total("realization_failures"),
                            unsupported=total("unsupported"), actions=total("actions"),
                            mean_episode_s=total("elapsed_s")/n, steps_s=total("actions")/total("elapsed_s")))
    return dict(seeds=seeds, split=split, suite=suite,
                policy_inputs="historical controllers" if suite == "v1" else "compact observation, applicability mask, published task law",
                scope="all split layouts; includes reset, policy and step; excludes explicit warmup",
                summary=summary, episodes=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(901,909)))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--suite", choices=("v1","v2","all"), default="v1")
    p.add_argument("--split", choices=("train","validation","held_out"), default="held_out")
    args = p.parse_args()
    results = evaluate(args.seeds, suite=args.suite, split=args.split)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
