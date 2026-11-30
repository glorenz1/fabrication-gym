"""Action selection for the legacy structure environment."""
import numpy as np


def choose(agent, env, obs, rng, model=None):
    legal = np.argwhere(env.legal)
    if agent == "random":
        i, j = legal[rng.integers(len(legal))]
        return [i, j, rng.integers(min(3, env.dose_limit-env.exposure))]
    if agent == "greedy":
        i, j = np.unravel_index(np.argmax(env.gains), env.gains.shape)
        return [i, j, 0]
    if agent == "planner":
        from .dose_planner import dose_action
        return dose_action(env)
    if agent not in ("ppo","frozen_ppo","a2c") or model is None:
        raise ValueError("Choose random, greedy or a loaded PPO policy")
    return model.predict(obs, deterministic=True)[0]
