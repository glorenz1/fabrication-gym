"""Public API, registered environment IDs, and optional dependency boundaries."""
import subprocess
import sys

import gymnasium as gym
import numpy as np

from fabrication_gym import FabricationEnv, RunSettings, StructureDesign


def test_registered_env_reproduces_direct_api_trajectory():
    design = StructureDesign("Three sites", 4, 4, (4, 5, 6))
    settings = RunSettings()
    with (
        gym.make("fabrication_gym/Fabrication-v0", design=design, settings=settings) as registered,
        FabricationEnv(design, settings) as direct,
    ):
        assert type(registered.unwrapped) is FabricationEnv
        observation, _ = registered.reset(seed=37)
        expected, _ = direct.reset(seed=37)
        np.testing.assert_equal(observation, expected)
        while True:
            action = int(np.flatnonzero(observation["action_mask"])[0])
            observation, reward, done, truncated, _ = registered.step(action)
            expected, expected_reward, expected_done, expected_truncated, _ = direct.step(action)
            np.testing.assert_equal(observation, expected)
            assert (reward, done, truncated) == (expected_reward, expected_done, expected_truncated)
            if done or truncated:
                break


def test_site_graph_api_does_not_load_learning_or_atomistic_stacks():
    subprocess.run([sys.executable, "-c", """
import sys
from fabrication_gym import FabricationEnv, StructureDesign
from fabrication_gym.agents.participants import baseline
from fabrication_gym.evaluation.showcase import Declaration
with FabricationEnv(StructureDesign('custom', 3, 3, (1, 3))) as env:
    obs, _ = env.reset(seed=10)
    env.step(baseline('greedy')(obs))
assert not {'jax', 'jax_md', 'torch', 'sb3_contrib'}.intersection(sys.modules)
"""], check=True)


def test_canonical_checkpoint_and_physical_data_paths():
    import pickle
    from hashlib import sha256
    from importlib.resources import files

    from fabrication_gym.agents.participants import ExposureAgent
    from fabrication_gym.physics.geometry import Configuration

    for cls in (ExposureAgent, Configuration):
        assert cls.__module__.startswith("fabrication_gym.")
        assert pickle.loads(pickle.dumps(cls)) is cls
    potential = files("fabrication_gym.data").joinpath("SiC.tersoff").read_bytes()
    assert sha256(potential).hexdigest() == "157a155a3fc263d43b30dbdf4ccc28f0d633ce7112c68de42fc09b5ad070ce64"


def test_gym_registrations_use_the_public_namespace():
    registered = {
        spec.id for spec in gym.registry.values()
        if isinstance(spec.entry_point, str) and spec.entry_point.startswith("fabrication_gym.")
    }
    assert registered == {
        "fabrication_gym/Fabrication-v0",
        "fabrication_gym/AtomicFabrication-v0",
        "fabrication_gym/ContinuousControl-v0",
    }
