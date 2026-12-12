"""Isolated upstream runtime. Keep TensorFlow out of the fabrication interpreter."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from putting_dune import graphene, geometry, microscope_utils as mu


def predictors():
    return {
        "simple": graphene.PristineSingleSiGrRatePredictor(
            graphene.simple_canonical_rate_function
        ),
        "human": graphene.PristineSingleSiGrRatePredictor(
            graphene.HumanPriorRatePredictor().predict
        ),
        "mixture": graphene.GaussianMixtureRateFunction(
            max_rate=1.0,
            mixture_weights=np.array([0.8, 0.2]),
            loc_distances=np.array([0.0, 1.0]),
            variances=np.array([[0.1, 0.1], [1.0, 1.0]]),
        ),
    }


def run():
    package = Path(graphene.__file__).parent
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "data" / "putting_dune_sources.json").read_text()
    )
    for name, expected in manifest.items():
        if hashlib.sha256((package / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected Putting Dune source for {name}")
    models = predictors()
    for line in sys.stdin:
        try:
            name, neighbors, beam = json.loads(line)
            grid = mu.AtomicGrid(
                np.vstack(([0.0, 0.0], neighbors)), np.array([14, 6, 6, 6])
            )
            result = models[name](grid, geometry.Point(beam))
            rates = np.full(3, np.nan)
            for successor in result.successor_states:
                (idx,) = np.flatnonzero(successor.grid.atomic_numbers == 14)
                rates[idx - 1] = successor.rate
            print(json.dumps({"rates": rates.tolist()}, allow_nan=False), flush=True)
        except (ValueError, KeyError, TypeError) as e:
            print(json.dumps({"error": str(e)}), flush=True)


if __name__ == "__main__":
    run()
