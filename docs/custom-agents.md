# Train your own agent

For the fast synthetic structure challenge, start with a drawing from the structure showcase notebook. Headless projects can install `python -m pip install .` and load the same JSON. Any Gymnasium-compatible learner or planner can use `FabricationEnv`. The observation is a dictionary of NumPy arrays. Your evaluation policy takes that dictionary and returns one integer. You own the architecture, reward use, training data and compute budget. [Structure showcase notebook](../notebooks/structure_showcase.ipynb)

For continuous beam control in the impact model, replace `beam_policy` in the hackathon notebook. The policy returns a Gymnasium action dictionary with an integer `atom_id`, a two-element `offset_A` in Å, and a scalar `dwell_s` in seconds. The notebook passes the public observation, available anchor mask and remaining dwell to the policy and sends its command to `env.step`. [Hackathon beam experiment](../notebooks/hackathon.ipynb)

## A working custom learner

The trimer submission contains a small NumPy Q-learning agent. It uses silicon positions in persistent atom order as the state. At training time it sometimes explores a random legal command and updates the chosen action’s value from reward and the next state's legal values. At evaluation it picks the highest-valued legal command, breaking ties by index. It learns the whole command. Its state representation omits remaining budgets and assumes one target. The public action mask still enforces affordability. [Agent implementation](../fabrication_gym/agents/tabular_agent.py) · [Trimer submission and animation](../examples/trimer.ipynb)

To use the learner on **your own drawing** in the structure showcase notebook, change the agent import and description in the training cell as shown below. Keep the existing training, reload and evaluation calls. The trimer notebook shows how to change the exploration probability, learning rate, and discount factor. [Trimer training example](../examples/trimer.ipynb)

```python
from fabrication_gym.agents.tabular_agent import Agent
from fabrication_gym.agents.participants import record_training
description = "Tabular Q-learning on ordered silicon positions."
```

For another library, replace the training cell with your library’s fit, save and load calls. Set `policy` to a callable using the **reloaded** model. Keep `description` and `training` for the evaluation cell. `record_training(checkpoint, **config)` writes the settings you supply, the checkpoint filename and its SHA-256 to `training.json`. Include enough configuration to reconstruct your run, such as training seed, target, budget, architecture and hyperparameters. Multi-file models also need their additional weights, code and dependencies. A stateful policy may implement `reset()` with no arguments, called before its first decision in each formal episode.

## The Gymnasium loop

```python
from fabrication_gym import FabricationEnv, RunSettings, StructureDesign

design = StructureDesign.load("structure.json")
settings = RunSettings(displacement=2, actions=24, exposure=40)
with FabricationEnv(design, settings) as env:
    obs, info = env.reset(seed=17)
    while True:
        action = policy(obs)  # Your integer decision
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
```

Use `obs["action_mask"].nonzero()[0]` for legal commands. An integer command encodes `9 * silicon_slot + 3 * neighbor_slot + exposure_index`. The three exposure indices 0–2 request 1–3 synthetic units. Silicon slots follow persistent Si atom ID order. Select neighboring sites via the ordered `neighbors` array. The registered environment ID is `fabrication_gym/Fabrication-v0` after importing `fabrication_gym`. [Observation fields](evaluation.md)

A training environment can repeatedly use one target, sample a list with `targets=[a, b]`, or call `targets(rng)` for a newly generated drawing. Use common lattice dimensions and reserve enough `si_slots` for the largest target. Pass that slot count to the evaluation declaration if using a padded policy. For manual experiments, define an initial layer and construct the training environment with `manual=True`. A fresh reset returns the initial matching distance.

## Optional masked PPO

Install `python -m pip install ".[ppo]"`. The default exposure learner uses greedy silicon and neighbor selection and learns only dwell. Masked PPO learns the silicon, neighbor and exposure jointly. The simulator supplies the legality mask to both. To use PPO, substitute this training cell in the structure showcase notebook.

```python
from dataclasses import asdict
from sb3_contrib import MaskablePPO
from fabrication_gym.agents.participants import ppo_policy, ppo_settings, record_training, train_ppo

steps, seed = 2048, 17
options = ppo_settings()
options["policy_kwargs"] = {"net_arch": [64, 64]}
checkpoint = out / "agent.zip"
with FabricationEnv(design, settings, manual=manual) as env:
    model = train_ppo(env, steps=steps, seed=seed, **options)
    model.save(checkpoint)
policy = ppo_policy(MaskablePPO.load(checkpoint, device="cpu"))
description = "Masked PPO specialized on my drawing."
training = record_training(checkpoint, algorithm="masked PPO", steps=steps,
                           steps_run=model.num_timesteps, seed=seed, ppo=options, manual_start=manual,
                           structure=asdict(design), settings=asdict(settings))
```

The trimer notebook refits the policy, reloads its checkpoint and evaluates it on the published seeds. The reference run used Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1, ASE 3.30.0 and Gymnasium 1.4.0. [Trimer training and replay](../examples/trimer.ipynb)
