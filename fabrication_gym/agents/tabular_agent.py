"""A participant policy using NumPy and the public Gymnasium interface."""
import json
from pathlib import Path

import numpy as np


class Agent:
    """Tabular Q-learning specialized to one drawing."""

    def __init__(self, q=None):
        self.q = {} if q is None else q

    @staticmethod
    def state(obs):
        sites = np.flatnonzero(obs["si_at_site"])
        ordered = sites[np.argsort(obs["atom_at_site"][sites])]
        return ",".join(map(str, ordered))

    def __call__(self, obs):
        legal = np.flatnonzero(obs["action_mask"])
        values = self.q.get(self.state(obs))
        if values is None:
            return int(legal[0])
        return int(legal[np.argmax(values[legal])])

    @classmethod
    def train(cls, env, *, steps, seed, epsilon=0.25, alpha=0.2, gamma=0.95):
        agent = cls()
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        for _ in range(steps):
            state = agent.state(obs)
            if state not in agent.q:
                agent.q[state] = np.zeros(env.action_space.n)
            action = agent(obs)
            if rng.random() < epsilon:
                action = int(rng.choice(np.flatnonzero(obs["action_mask"])))
            obs, reward, terminated, truncated, _ = env.step(action)
            target = reward
            if not (terminated or truncated):
                next_q = agent.q.get(agent.state(obs))
                if next_q is not None:
                    target += gamma * max(next_q[obs["action_mask"].astype(bool)])
            agent.q[state][action] += alpha * (target - agent.q[state][action])
            if terminated or truncated:
                obs, _ = env.reset()
        return agent

    def save(self, path):
        table = {state: values.tolist() for state, values in self.q.items()}
        Path(path).write_text(json.dumps(table, sort_keys=True, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        table = json.loads(Path(path).read_text())
        return cls({state: np.asarray(values) for state, values in table.items()})
