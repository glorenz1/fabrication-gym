# AtomFab Gym

AtomFab Gym is an open-source Gymnasium environment for reinforcement learning and autonomous atomic fabrication using simulated electron-beam manipulation. It enables researchers to construct user-defined atomic structures, investigate beam-action policies and develop reward functions for efficient atomic manipulation.

On a periodic graphene sheet, an agent selects a silicon dopant, a neighboring carbon and an exposure. It observes the resulting configuration and decides where to aim next. The default simulator samples fast stochastic exchanges, misses and damage. Optional research environments model beam position, physical dwell, recoil and atomic relaxation.

## Installation

From a checkout with Python 3.11 or newer, run

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

The CPU environment uses Gymnasium, NumPy, SciPy and ASE. The notebook extra includes pandas, JupyterLab and the interactive editor. Choose the extras needed for your experiment.

```sh
python -m pip install ".[notebook]"          # Synthetic training and visualization
python -m pip install ".[notebook,ppo]"      # Optional masked PPO with PyTorch
python -m pip install ".[notebook,physics]"  # Optional JAX and JAX MD
python -m pip install ".[notebook,reactive]" # Physics plus tblite for GFN1-xTB
```

## Quick start

```python
import gymnasium as gym
import atomfab_gym
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign, decode_action

design = StructureDesign("Bent trimer", nx=2, ny=2, target=(2, 3, 12),
                         protected=(6,), sensitive=(3, 4))
settings = RunSettings(displacement=2, actions=18, exposure=32)

with gym.make("atomfab_gym/Fabrication-v0", design=design, settings=settings,
              render_mode="ansi") as env:
    env.action_space.seed(42)
    obs, info = env.reset(seed=17)
    while True:
        action = env.action_space.sample(mask=obs["action_mask"])
        obs, reward, terminated, truncated, info = env.step(action)
        print(decode_action(action), info["event"], reward)
        if terminated or truncated:
            break
    print(env.render())
```

`FabricationEnv(design, settings)` provides the same environment directly. Seed the policy or action space separately from the environment. Reset after either stopping flag. Use `render_mode="rgb_array"` for images.

## Creating custom atomic structures

A sheet has `4 * nx * ny` zero-based sites. The target determines the conserved silicon count. Draw connected clusters, separate islands, rings or lettering in the [interactive notebook](notebooks/interactive_fabrication.ipynb), or supply sites directly.

```python
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign

pair = StructureDesign("Pair", 3, 3, target=(4, 5), initial=(3, 5))
islands = StructureDesign("Two islands", 3, 3, target=(4, 5, 24, 25),
                          protected=(8, 9), sensitive=(20, 21))
with FabricationEnv(pair, manual=True) as env:
    obs, info = env.reset(seed=3)  # Use the explicit initial sites.
with FabricationEnv(pair, RunSettings(displacement=3), targets=[pair, islands]) as env:
    obs, info = env.reset(seed=3)  # Sample a target and a start three hops away.
```

Randomized starts use legal reverse exchanges. Manual starts must admit a path within both budgets. Protected carbon stays fixed and sensitive sites use different rates. Graph reachability alone establishes neither experimental stability nor the probability of success.

## Actions and observations

For `K` reserved silicon slots the space is `Discrete(9 * K)`. Select a persistent Si slot, one of its three ordered neighbors and 1–3 synthetic exposure units. Import `encode_action(slot, neighbor, exposure)`, `decode_action(action)`, `legal_actions(obs)` and `silicon_sites(obs)` from `atomfab_gym`. The latter returns the current site of each Si in slot order. The mask allows detours that increase target distance.

Observations contain current and target occupancy, protection, atom IDs, connectivity, remaining budgets, transition probabilities and the legal command mask. Step diagnostics include requested and realized motion, beam position, exposure, distance and occupancy changes, model scope and reward components. See the [public interface](docs/custom-agents.md) for shapes, units and stopping rules.

## Custom reward functions

Pass `reward_weights=StructureRewards(exposure=0.2, action=0.05)` to tune the original objective. Alternatively supply a callback returning a number or named signed components. The environment sums the components and records them in `info["reward_terms"]`.

```python
from atomfab_gym import FabricationEnv, RewardTransition, StructureRewards

def objective(t: RewardTransition):
    return {"success": 10.0 * t.info["success"],
            "exposure": -0.1 * t.info["step_exposure"],
            "damage": -4.0 * (t.info["event"] == "damage")}

with FabricationEnv(design, settings, reward_fn=objective) as env:
    obs, _ = env.reset(seed=17)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample(mask=obs["action_mask"]))
```

Callbacks receive read-only snapshots after the simulator has resolved the action. [Reward examples](docs/custom-agents.md#reward-functions) include sparse feedback, geometry and a Gymnasium wrapper.

## Training autonomous agents

The environment supports tabular learning, masked neural policies, graph models, planning and custom controllers. This example learns all three beam decisions through the public API.

```python
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.agents.reference import ExposureAgent

with FabricationEnv(design, settings) as env:
    policy = Agent.train(env, steps=1024, seed=17)
    hybrid = ExposureAgent.train(env, steps=1024, seed=17)
```

The Q table learns complete commands for a fixed target. Its key contains Si sites in slot order and omits remaining budgets. Unseen configurations use the first legal command. Coverage can drop sharply as the number of dopants grows. The hybrid uses greedy spatial control and learns immediate rewards for exposure levels on ordinary and sensitive sites. Both support `save(path)` and class-level `load(path)` for JSON checkpoints. For variable targets, condition the policy on target occupancy and reserve enough silicon slots for the largest drawing.

## Evaluation metrics

```python
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

plan = EvaluationPlan(design, settings, episodes=12)
report = evaluate(plan, policy, seed=845319, comparators={"exposure": hybrid},
                  baselines=("random", "greedy", "dose_aware"))
print(report["summaries"]["policy"])
```

The evaluator pairs starts, budgets, transition laws and stochastic streams. It measures target accuracy, exact completion, matching distance, damage, exposure, action count, efficiency, computational time and reliability independently of training reward. Use `comparators={"another policy": other_policy}` to compare your own agents. [Metric definitions and replay](docs/evaluation.md)

## Example notebooks

Run `python -m jupyter lab examples/trimer.ipynb` after installing the notebook extra. Examples train from scratch, display the structure, evaluate paired trials and show an interactive replay. They store generated artifacts in temporary directories outside the checkout.

| Notebook | Experiment |
|---|---|
| [Bent trimer](examples/trimer.ipynb) | Compare distance-shaped and completion-only Q-learning with the same task, seed and interaction count. |
| [Hexagon](examples/hexagon.ipynb) | Compare full beam-action learning with an exposure learner using greedy spatial decisions. |
| [Islands](examples/islands.ipynb) | Trace coordinated decisions across disconnected pairs and compare planners. |
| [UTK lettering](examples/utk.ipynb) | Compare masked PPO, learned exposure, greedy control and planning for 50 Si atoms. Install `".[notebook,ppo]"`. |

## Hackathon

The [AtomFab hackathon](hackathon/) invites you to design a silicon structure, train an agent and compare its accuracy, beam exposure and damage against reference controllers. The directory includes a starter notebook and an executed example.

## Simulation backends and scientific limitations

The default model uses synthetic categorical probabilities on fixed sites. Exposure has no validated conversion to physical fabrication time. A trained policy's performance is specific to its model and task distribution.

The [beam physics notebook](notebooks/beam_physics.ipynb) explores electron-impact MD under fixed normal incidence. The [atomistic guide](notebooks/graphene_environment_guide.ipynb) traces rate sampling and product verification. Other backends include distance priors, literature rates, guided MD, hybrid atomistic models and experimental model interfaces. Each has its own applicability checks. Isolated-dopant evidence does not establish transfer to interacting silicon structures. [Scientific models and limitations](docs/scientific-backends.md)

## Documentation and license

- [Public API and training](docs/custom-agents.md) · [Independent evaluation](docs/evaluation.md)
- [Migration from fabrication_gym](docs/package-migration.md) · [Regression results](docs/validation.md) · [Large structures](docs/large-structure-validation.md)

Original code is distributed under the [MIT License](LICENSE). The two LAMMPS parameter tables and adapted Putting Dune rate formulas retain their upstream terms. See the [third-party notices](licenses/NOTICES.txt).
