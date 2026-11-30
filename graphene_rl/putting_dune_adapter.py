"""Projected microscope coordinates and the optional pinned Putting Dune CPU rate worker."""

import atexit
import json
import os
from pathlib import Path
import subprocess
import threading
import numpy as np

REVISION = "5f07f70a84971ad8eb391dfdabd2290bb65fd210"
PRIORS = ("human", "simple", "mixture")
_worker = None
_owner = None
_lock = threading.Lock()


def microscope_xy(row_col, extent):
    """Top-left image row/column -> normalized bottom-left x/y. Extent matches input units."""
    a = np.asarray(row_col, float) / np.asarray(extent, float)
    return np.stack((a[..., 1], 1 - a[..., 0]), axis=-1)


def neighborhood(env, silicon, focus):
    """Persistent carbon IDs and minimum-image projected offsets in material Å."""
    ring = np.flatnonzero(env.structure.graph[silicon])
    if len(ring) != 3 or np.any(env.species[ring] != 6):
        raise ValueError("Need three bonded carbon neighbors")
    p = env.md["unwrapped"]
    return (
        ring,
        env.lattice.delta(p[ring] - p[silicon])[:, :2],
        env.lattice.delta(focus - p[silicon])[:2],
    )


def _close_worker():
    global _worker
    if _worker is not None and _owner == os.getpid():
        _worker.stdin.close()
        try:
            _worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _worker.terminate()
            _worker.wait()
        _worker.stdout.close()
    _worker = None


atexit.register(_close_worker)


def worker_interpreter():
    """Configured executable, or None when the optional upstream runtime is unavailable."""
    executable = os.environ.get("PUTTING_DUNE_PYTHON")
    if executable and Path(executable).is_file() and os.access(executable, os.X_OK):
        return Path(executable).absolute()
    return None


def upstream_rates(model, neighbors, beam):
    """Call the installed Google predictor, remapping its sorted successors to the supplied order."""
    global _worker, _owner
    if model not in PRIORS:
        raise ValueError("Unknown Putting Dune prior")
    n, x = np.asarray(neighbors, float), np.asarray(beam, float)
    if (
        n.shape != (3, 2)
        or x.shape != (2,)
        or not np.isfinite(n).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid material geometry")
    with _lock:
        if _worker is None or _owner != os.getpid() or _worker.poll() is not None:
            python = worker_interpreter()
            if python is None:
                raise RuntimeError("Set PUTTING_DUNE_PYTHON to the optional upstream worker interpreter")
            settings = dict(
                os.environ,
                TF_CPP_MIN_LOG_LEVEL="3",
                MPLBACKEND="Agg",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                TF_NUM_INTRAOP_THREADS="1",
                TF_NUM_INTEROP_THREADS="1",
                JAX_PLATFORMS="cpu",
            )
            _owner = os.getpid()
            _worker = subprocess.Popen(
                [
                    str(python.absolute()),
                    "-I",
                    str(Path(__file__).with_name("putting_dune_worker.py")),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=settings,
                start_new_session=True,
            )
        try:
            _worker.stdin.write(json.dumps([model, n.tolist(), x.tolist()]) + "\n")
            _worker.stdin.flush()
            line = _worker.stdout.readline()
        except KeyboardInterrupt:
            # Discard the interrupted request so the next action cannot receive its reply.
            _close_worker()
            raise
        if not line:
            raise RuntimeError(
                "Putting Dune worker stopped; verify optional installation"
            )
        response = json.loads(line)
        if "error" in response:
            raise ValueError(response["error"])
        rates = np.asarray(response["rates"])
        if rates.shape != (3,) or not np.isfinite(rates).all() or np.any(rates < 0):
            raise ValueError("Invalid upstream rate prediction")
        return rates


def map_rates(model, neighbors, beam):
    """Batched analytic forms for plotting. Cross-checked against the pinned upstream worker."""
    n, x = np.asarray(neighbors, float), np.asarray(beam, float)[..., None, :]
    if model == "simple":
        return 1 / (1 + (4 / 1.42) ** 2 * np.sum((x - n) ** 2, axis=-1))
    if model == "human":
        # Upstream rotates the Gaussian mean by MINUS the laboratory neighbor angle.
        unit = n / np.linalg.norm(n, axis=-1, keepdims=True)
        centers = 0.85 * unit * np.array([1.0, -1.0])
        return np.log(2) / 3 * np.exp(-np.sum((x / 1.42 - centers) ** 2, axis=-1) / 0.2)
    if model == "mixture":
        # Fixture in upstream graphene_test.py, with weights .8/.2 and variances .1/1.
        return np.exp(-np.sum(x * x, axis=-1) / 0.2) + 0.025 * np.exp(
            -np.sum((x - n) ** 2, axis=-1) / 2
        )
    raise ValueError("Unknown prior")
