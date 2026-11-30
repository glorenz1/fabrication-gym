"""Public examples and default backends operate without local experiment artifacts."""
import json
from pathlib import Path

import numpy as np
import pytest

from graphene_rl.experimental_stem_backend import ExperimentalSTEM


def test_example_is_an_output_free_source_notebook():
    path = Path(__file__).resolve().parents[1] / "notebooks/graphene_environment.ipynb"
    document = json.loads(path.read_text())
    assert set(document["metadata"]) <= {"kernelspec", "language_info"}
    for cell in document["cells"]:
        assert not cell.get("attachments")
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []


def test_stem_model_requires_an_explicit_artifact(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = ExperimentalSTEM()
    assert model.model is None and model.digest is None and not model.released
    with pytest.raises(FileNotFoundError):
        ExperimentalSTEM(tmp_path / "missing.json")


def test_workbench_distance_prior_runs_without_upstream(tmp_path, monkeypatch):
    from graphene_rl.benchmarks import controller
    from graphene_rl.environment_editor import EnvironmentWorkbench

    monkeypatch.delenv("PUTTING_DUNE_PYTHON", raising=False)
    panel = EnvironmentWorkbench(directory=tmp_path)
    panel.mode.value = "putting_dune"
    env = panel.prepare()
    try:
        assert env.config.dune_rate_provider == "distance_formula_v1"
        np.testing.assert_array_equal(env.config.motion.directions, ((0., 0., 1.),))
        action = controller(env, np.random.default_rng(0))
        obs, reward, _, _, _ = env.step(action)
        assert env.observation_space.contains(obs) and np.isfinite(reward)
    finally:
        env.close()
