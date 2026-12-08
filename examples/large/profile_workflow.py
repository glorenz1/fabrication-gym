"""Measure graph allocations and custom workflow latency on the installed package."""
import argparse
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np

from graphene_rl import CustomFabricationEnv
from graphene_rl.design import episode_target, write_json
from graphene_rl.participants import baseline
from graphene_rl.showcase import Declaration


def measure(declaration):
    tracemalloc.start()
    started = perf_counter()
    env = CustomFabricationEnv(declaration.structure, declaration.settings)
    construct_s = perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    reset_times, step_times, greedy_times = [], [], []
    policy = baseline("greedy")
    with env:
        for seed in range(3):
            started = perf_counter()
            obs, _ = env.reset(seed=seed)
            reset_times.append(perf_counter()-started)
            for _ in range(12):
                started = perf_counter()
                action = policy(obs)
                greedy_times.append(perf_counter()-started)
                started = perf_counter()
                obs, _, done, truncated, _ = env.step(action)
                step_times.append(perf_counter()-started)
                if done or truncated:
                    break
        generation_times = []
        for seed in range(7):
            started = perf_counter()
            episode_target(declaration.structure, declaration.settings, seed, lattice=env.lattice)
            generation_times.append(perf_counter()-started)
        # Count underlying graph arrays once, excluding coordinates, policy observations
        # and the temporary arrays created by the assignment solver.
        lat = env.lattice
        arrays = [lat.edges, lat.neighbors]
        for key in ("adj", "hops"):
            if key in vars(lat):
                arrays.append(vars(lat)[key])
        if "hops" in vars(env.sim):
            arrays.append(env.sim.hops)
        if "topology" in vars(lat):
            arrays.extend([lat.topology.data, lat.topology.indices, lat.topology.indptr])
        if hasattr(env.sim, "target_costs"):
            arrays.append(env.sim.target_costs)
        buffers = {}
        for array in arrays:
            while isinstance(array.base, np.ndarray):
                array = array.base
            buffers[id(array)] = array.nbytes
        graph_bytes = sum(buffers.values())
    return dict(sites=len(lat.ids), silicon=len(declaration.structure.target), constructor_s=construct_s,
                constructor_peak_bytes=peak, retained_graph_bytes=graph_bytes, reset_median_s=median(reset_times),
                generation_median_s=median(generation_times), step_median_s=median(step_times), greedy_median_s=median(greedy_times), sampled_steps=len(step_times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    rows = {p.parent.name: measure(Declaration.load(p)) for p in sorted(root.glob("*/declaration.json"))}
    write_json(args.output, dict(python=platform.python_version(), measurements=rows))
