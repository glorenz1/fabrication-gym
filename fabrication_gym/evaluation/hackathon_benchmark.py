"""Paired held-out evaluation with timing inclusive of reset, policy and step."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from fabrication_gym.agents.controllers import public_action


def evaluate(seeds, *, suite="v1", split="held_out"):
    from fabrication_gym.environments.tasks import PROFILES, V2_PROFILES, choose_action, make_hackathon_env, variant_count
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
