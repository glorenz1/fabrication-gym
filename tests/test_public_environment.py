"""Public examples and default backends operate without local experiment artifacts."""
import json
from pathlib import Path

import numpy as np
import pytest

from fabrication_gym.simulation.experimental_stem_backend import ExperimentalSTEM


@pytest.mark.parametrize("name", ["hackathon.ipynb", "structure_showcase.ipynb"])
def test_example_notebook_is_clean_or_has_a_complete_saved_run(name):
    path = Path(__file__).resolve().parents[1] / "notebooks" / name
    document = json.loads(path.read_text())
    assert set(document["metadata"]) <= {"kernelspec", "language_info", "widgets"}
    widget_state = document["metadata"].get("widgets", {}).get(
        "application/vnd.jupyter.widget-state+json", {}
    ).get("state", {})
    code = [cell for cell in document["cells"] if cell["cell_type"] == "code"]
    counts = [cell["execution_count"] for cell in code]
    assert counts == [None] * len(code) or counts == list(range(1, len(code) + 1))
    for cell in document["cells"]:
        assert not cell.get("attachments")
    for cell in code:
        if cell["execution_count"] is None:
            assert not cell["outputs"]
        for output in cell["outputs"]:
            assert output["output_type"] != "error"
            view = output.get("data", {}).get("application/vnd.jupyter.widget-view+json")
            if view is not None:
                assert view["model_id"] in widget_state


def test_stem_model_requires_an_explicit_artifact(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = ExperimentalSTEM()
    assert model.model is None and model.digest is None and not model.released
    with pytest.raises(FileNotFoundError):
        ExperimentalSTEM(tmp_path / "missing.json")


def test_workbench_distance_prior_runs_without_upstream(tmp_path, monkeypatch):
    from fabrication_gym.evaluation.benchmarks import controller
    from fabrication_gym.visualization.environment_editor import EnvironmentWorkbench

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
