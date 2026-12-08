# Train your own agent

Start with a drawing from the notebook. Headless projects can install `python -m pip install .` and load the same JSON. Any Gymnasium-compatible learner or planner can use `CustomFabricationEnv`. The observation is a dictionary of NumPy arrays. Your evaluation policy takes that dictionary and returns one integer. You own the architecture, reward use, training data and compute budget.

## A working custom learner

The trimer submission contains a small NumPy Q-learning agent. It uses silicon positions in persistent atom order as the state. At training time it sometimes explores a random legal command and updates the chosen action’s value from reward and the next state's legal values. At evaluation it picks the highest-valued legal command, breaking ties by index. It learns the whole command. Its state representation omits remaining budgets and assumes one target. The public action mask still enforces affordability. [Agent implementation](../examples/submission/agent.py) · [Completed submission](../examples/submission/showcase.html)

To use that learner on **your own drawing** in the notebook, copy `examples/submission/agent.py` next to the notebook. In the training cell change the import and description to the lines below. Keep the remaining training, reload and evaluation cells. Edit the copied file for your experiments and include it with the submission.

```python
from agent import Agent
from graphene_rl.participants import record_training
description = "Tabular Q-learning on ordered silicon positions."
```

For another library, replace the training cell with your library’s fit, save and load calls. Set `policy` to a callable using the **reloaded** model. Keep `description` and `training` for the evaluation cell. `record_training(checkpoint, **config)` writes the settings you supply, the checkpoint filename and its SHA-256 to `training.json`. Include enough configuration to reconstruct your run, such as training seed, target, budget, architecture and hyperparameters. Multi-file models also need their additional weights, code and dependencies. A stateful policy may implement `reset()` with no arguments, called before its first decision in each formal episode.

## The Gymnasium loop

```python
from graphene_rl import CustomFabricationEnv, RunSettings, StructureDesign

design = StructureDesign.load("structure.json")
settings = RunSettings(displacement=2, actions=24, exposure=40)
with CustomFabricationEnv(design, settings) as env:
    obs, info = env.reset(seed=17)
    while True:
        action = policy(obs)  # Your integer decision
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
```

Use `obs["action_mask"].nonzero()[0]` for legal commands. An integer command encodes `9 * silicon_slot + 3 * neighbor_slot + exposure_index`. The three exposure indices 0–2 request 1–3 synthetic units. Silicon slots follow persistent Si atom ID order. Select neighboring sites via the ordered `neighbors` array. The registered environment ID is `graphene_rl/CustomFabrication-v0` after importing `graphene_rl`. [Observation fields](evaluation.md)

A training environment can repeatedly use one target, sample a list with `targets=[a, b]`, or call `targets(rng)` for a newly generated drawing. Use common lattice dimensions and reserve enough `si_slots` for the largest target. Pass that slot count to the evaluation declaration if using a padded policy. For manual experiments, define an initial layer and construct the training environment with `manual=True`. A fresh reset returns the initial matching distance.

## Optional masked PPO

Install `python -m pip install ".[ppo]"`. The default exposure learner uses greedy silicon and neighbor selection and learns only dwell. Masked PPO learns the silicon, neighbor and exposure jointly. The simulator supplies the legality mask to both. To use PPO, substitute this training cell in the participant notebook.

```python
from dataclasses import asdict
from sb3_contrib import MaskablePPO
from graphene_rl.participants import ppo_policy, ppo_settings, record_training, train_ppo

steps, seed = 2048, 17
options = ppo_settings()
options["policy_kwargs"] = {"net_arch": [64, 64]}
checkpoint = out / "agent.zip"
with CustomFabricationEnv(design, settings, manual=manual) as env:
    model = train_ppo(env, steps=steps, seed=seed, **options)
    model.save(checkpoint)
policy = ppo_policy(MaskablePPO.load(checkpoint, device="cpu"))
description = "Masked PPO specialized on my drawing."
training = record_training(checkpoint, algorithm="masked PPO", steps=steps,
                           steps_run=model.num_timesteps, seed=seed, ppo=options, manual_start=manual,
                           structure=asdict(design), settings=asdict(settings))
```

For the published trimer’s direct dependency versions, install from the repository with `python -m pip install -c examples/submission/constraints.txt .` on Python 3.11. Its end-to-end runner shows declaration, evaluation and saved-checkpoint replay. [Reproduction script](../examples/submission/reproduce.py)
