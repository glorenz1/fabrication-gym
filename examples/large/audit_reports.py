"""Independently verify valid-trial release demonstrations from occupancies and beam commands."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path

from graphene_md.geometry import create_graphene, minimum_image


def audit(path):
    report = json.loads(path.read_text())
    declaration = report["declaration"]
    design, settings = declaration["structure"], declaration["settings"]
    target = np.array(design["target"])
    xy, _, box = create_graphene(design["nx"], design["ny"], bond_length=1.460601)
    delta = minimum_image(xy[:, None] - xy, box)
    adjacency = np.isclose(np.linalg.norm(delta, axis=2), 1.460601)
    adjacency[design["protected"], :] = adjacency[:, design["protected"]] = False
    costs = shortest_path(adjacency, directed=False, unweighted=True, indices=target).T

    if "target_geometry" in report:
        subgraph = adjacency[np.ix_(target, target)]
        reachable = np.isfinite(shortest_path(subgraph, directed=False, unweighted=True))
        groups = np.unique(reachable, axis=0)
        assert report["target_geometry"] == dict(silicon_count=len(target), adjacent_si_pairs=int(subgraph.sum() // 2),
                                                 connected_si_groups=len(groups), largest_si_group=int(groups.sum(axis=1).max()))

    def distance(sites):
        matrix = costs[sites]
        return int(matrix[linear_sum_assignment(matrix)].sum())

    assert report["timing_model"] is None
    conditions = [(r["episode_seed"], r["initial"]) for r in report["runs"]["participant"]]
    assert len(set(seed for seed, _ in conditions)) == declaration["episodes"]
    for name, episodes in report["runs"].items():
        assert [(r["episode_seed"], r["initial"]) for r in episodes] == conditions
        for row in episodes:
            frames, m = row["frames"], row["metrics"]
            initial, final = row["initial"], row["final"]
            assert m["valid"], (path, name, m["invalid_reason"])
            assert frames[0]["sites"] == initial and frames[-1]["sites"] == final
            assert len(initial) == len(final) == m["silicon_count"] == len(target)
            start, end = distance(initial), distance(final)
            assert m["initial_distance"] == start == settings["displacement"] > 0
            assert m["final_distance"] == end
            difficulty = m["difficulty"]
            np.testing.assert_allclose([difficulty["minimum_action_fraction"], difficulty["minimum_exposure_fraction"],
                                        difficulty["initial_accuracy_pct"], m["progress"], m["accuracy_pct"]],
                                       [start/settings["actions"], start/settings["exposure"],
                                        100*len(set(initial)&set(target))/len(target), (start-end)/start,
                                        100*len(set(final)&set(target))/len(target)])
            exposure = 0
            for before, after in zip(frames, frames[1:]):
                exposure += after["action"] % 3 + 1
                assert after["exposure"] == exposure
                assert not set(after["sites"]).intersection(design["protected"])
                left = set(before["sites"]) - set(after["sites"])
                entered = set(after["sites"]) - set(before["sites"])
                if after["event"] in ("exchange", "unintended"):
                    assert len(left) == len(entered) == 1 and adjacency[left.pop(), entered.pop()]
                    assert (after["landing"] == after["focus"]) == (after["event"] == "exchange")
                else:
                    assert not left and not entered
            events = Counter(f["event"] for f in frames[1:])
            actions = len(frames)-1
            assert m["actions"] == actions <= settings["actions"]
            assert m["exposure"] == exposure <= settings["exposure"]
            assert np.isclose(m["exposure_budget_pct"], 100 * exposure / settings["exposure"])
            assert m["intended_exchanges"] == events["exchange"] and m["unintended_exchanges"] == events["unintended"]
            assert m["unsuccessful_irradiations"] == events["miss"] + events["damage"]
            assert m["damage_events"] == events["damage"] and m["protected_violations"] == 0
            assert m["exact_completion"] == (end == 0)
            assert m["damage_free_completion"] == (end == 0 and events["damage"] == 0)
            assert m["distance_per_action"] == (start/actions if end == 0 else None)
            assert m["distance_per_exposure"] == (start/exposure if end == 0 else None)
            assert m["physical_fabrication_s"] is None
            assert min(m["inference_s"], m["simulator_s"]) >= 0
            assert m["episode_s"] >= m["inference_s"] + m["simulator_s"]
        summary = report["summaries"][name]
        assert summary["completion_rate"] == np.mean([r["metrics"]["exact_completion"] for r in episodes])
        assert summary["damage_free_completion_rate"] == np.mean([r["metrics"]["damage_free_completion"] for r in episodes])
        for key, stats in summary.items():
            if isinstance(stats, dict):
                values = [r["metrics"][key] for r in episodes if r["metrics"][key] is not None]
                if values:
                    np.testing.assert_allclose([stats["mean"], stats["std"]], [np.mean(values), np.std(values)])
                else:
                    assert stats == {"mean": None, "std": None}
    return sum(map(len, report["runs"].values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    paths = sorted(p.parse_args().directory.rglob("showcase.json"))
    if not paths:
        p.error("Choose a directory containing exported showcase reports")
    print(f"Verified {sum(map(audit, paths))} episode records in {len(paths)} reports.")
