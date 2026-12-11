"""Observation-only controllers and two optional training examples."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from fabrication_gym.environments.design import write_json
from .controllers import public_action

BASELINES = ("random", "greedy", "dose_aware", "planner")


def baseline(name, seed=0):
    if name not in BASELINES:
        raise ValueError(f"Choose a controller from {BASELINES}")
    rng = np.random.default_rng(seed)

    def policy(observation):
        return public_action("custom", observation, observation["action_mask"], rng, name)

    return policy


@dataclass
class ExposureAgent:
    """Learn mean immediate reward by dwell level for greedy spatial commands."""
    reward_sum: np.ndarray
    visits: np.ndarray

    @classmethod
    def train(cls, env, *, steps=256, seed=17):
        if type(steps) is not int or steps < 1:
            raise ValueError("Choose a positive training step count")
        agent = cls(np.zeros((2, 3)), np.zeros((2, 3), dtype=int))
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        for _ in range(steps):
            group, choices = agent._choices(obs)
            level = int(rng.integers(len(choices)))
            obs, reward, done, truncated, _ = env.step(choices[level])
            agent.reward_sum[group, level] += reward
            agent.visits[group, level] += 1
            if done or truncated:
                obs, _ = env.reset()
        return agent

    @staticmethod
    def _choices(obs):
        action = public_action("custom", obs, obs["action_mask"], None, "greedy")
        start = action - action % 3
        choices = start + np.flatnonzero(obs["action_mask"][start:start+3])
        slot, direction = divmod(start // 3, 3)
        sites = np.flatnonzero(obs["si_at_site"])
        origin = sites[np.argsort(obs["atom_at_site"][sites])][slot]
        dest = obs["neighbors"][origin, direction]
        sensitive = obs["site_rates"][dest, 0, 2] > .1
        return int(sensitive), choices

    def __call__(self, obs):
        group, choices = self._choices(obs)
        count = self.visits[group, :len(choices)]
        means = np.divide(self.reward_sum[group, :len(choices)], count,
                          out=np.zeros(len(choices)), where=count > 0)
        return int(choices[means.argmax()])

    def save(self, path):
        return write_json(path, dict(format="graphene-exposure-agent-v1",
                                     reward_sum=self.reward_sum.tolist(), visits=self.visits.tolist()))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data["format"] != "graphene-exposure-agent-v1":
            raise ValueError("Expected an exposure agent checkpoint")
        return cls(np.asarray(data["reward_sum"]), np.asarray(data["visits"]))


def record_training(checkpoint, **config):
    """Save participant-supplied settings and identify the exact weights used."""
    checkpoint = Path(checkpoint)
    training = dict(config, checkpoint=checkpoint.name,
                    checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest())
    write_json(checkpoint.parent / "training.json", training)
    return training


def ppo_settings():
    return dict(n_steps=128, batch_size=64, n_epochs=6, learning_rate=5e-4,
                gamma=.94, ent_coef=.015, policy_kwargs=dict(net_arch=[64, 64]), device="cpu")


def train_ppo(env, *, steps=2048, seed=17, **kwargs):
    """The CPU PPO starter with legal-action masking. All PPO settings are overridable."""
    from sb3_contrib import MaskablePPO
    model = MaskablePPO("MultiInputPolicy", env, seed=seed, **(ppo_settings() | kwargs))
    return model.learn(total_timesteps=steps)


def ppo_policy(model):
    def policy(obs):
        action, _ = model.predict(obs, action_masks=obs["action_mask"], deterministic=True)
        return int(action)
    return policy
