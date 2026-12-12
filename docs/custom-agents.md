# Public Gymnasium API

Install with `python -m pip install .` and import `atomfab_gym`. The registered ID `atomfab_gym/Fabrication-v0` accepts the same keywords as the Python constructor.

```python
import gymnasium as gym
import numpy as np
from atomfab_gym import (FabricationEnv, StructureDesign, RunSettings, StructureRewards,
                         RewardTransition, encode_action, decode_action, legal_actions)

design = StructureDesign("Bent trimer", 2, 2, target=(0, 1, 7),
                         protected=(6,), sensitive=(3, 4))
settings = RunSettings(displacement=2, actions=18, exposure=32, scenario="fabrication")
with FabricationEnv(design, settings, render_mode="ansi") as env:
    obs, info = env.reset(seed=17)
    rng = np.random.default_rng(8)
    while True:
        command = int(rng.choice(legal_actions(obs)))
        obs, reward, terminated, truncated, info = env.step(command)
        print(decode_action(command), info["event"], info["distance_delta"])
        if terminated or truncated:
            print(env.render())
            break
```

The context manager calls `close()`. Rendering returns text in `ansi` mode, an H × W × 3 uint8 image in `rgb_array` mode and `None` by default. In the image, blue denotes silicon, green rings mark targets, purple denotes protected carbon and amber denotes sensitive carbon. Opposite edges connect periodically.

## Structures and sampling

`StructureDesign(name, nx, ny, target, protected=(), sensitive=(), initial=None)` uses integer site IDs on a rectangular honeycomb cell. Choose `nx >= 2`, `ny >= 1` and distinct sites within each list. Each site has three neighbors. The number of target sites sets `design.dopant_count`. Leave at least one editable carbon. Protected sites cannot be sensitive, initial Si or target Si. Sensitive sites remain editable. Use `design.save(path)` and `StructureDesign.load(path)` for JSON interchange with the [editor](../notebooks/interactive_fabrication.ipynb).

`RunSettings(displacement=2, actions=24, exposure=40, scenario="fabrication")` sets positive integer limits and the ordinary-site rate table. Choose `"fabrication"` or `"stochastic"`. Sensitive sites always use the separate [sensitive table](scientific-backends.md#versioned-benchmark-layouts).

- One design gives a fixed target. Each reset samples a new start at the requested minimum matching distance. Calling `reset(seed=s)` twice reproduces the start and scenario. Subsequent unseeded resets advance the stream.
- For an explicit start supply `initial` and set `manual=True`. Every editable component must conserve its Si count. A nontrivial collision-free exchange route must fit both budgets. The actual distance comes from the chosen start. The settings still require a valid displacement within both budgets.
- Use `targets=[a, b]` to sample uniformly, or supply a callable accepting a NumPy generator. Keep all lattices the same size. Lists infer the maximum slot count. For a callable reserve `si_slots` explicitly if a sampled target may exceed the original design. All unused commands are masked.

```python
other = StructureDesign("Separated sites", 2, 2, (0, 10))
def sample_target(rng):
    return (design, other)[rng.integers(2)]

with FabricationEnv(design, settings, targets=sample_target, si_slots=3) as env:
    obs, _ = env.reset(seed=19)
    for _ in range(200):
        action = int(rng.choice(legal_actions(obs)))  # Replace with your policy.
        next_obs, reward, done, truncated, info = env.step(action)
        # Update the learner from (obs, action, reward, next_obs, done, truncated).
        obs = env.reset()[0] if done or truncated else next_obs
```

Reachability uses an editable graph and indistinguishable Si assignments. Random generation uses bounded, backtracking reverse exchanges and samples nonuniformly. A search-limit error is inconclusive. Graph feasibility cannot establish kinetic feasibility or stability under irradiation.

## Complete beam commands

A discrete index is `9 * silicon_slot + 3 * neighbor_slot + exposure - 1`. Slots are zero-based. Exposure is **1, 2 or 3** units. The helpers check the encoding. The current mask checks reserved capacity, carbon occupancy, protection and affordability. The policy can always select a legal command that temporarily increases distance if one is available.

```python
with FabricationEnv(design, settings) as env:
    obs, _ = env.reset(seed=1)
    action = int(legal_actions(obs)[0])
    slot, neighbor, exposure = decode_action(action)
    assert encode_action(slot, neighbor, exposure) == action
    sites = np.flatnonzero(obs["si_at_site"])
    origin = sites[np.argsort(obs["atom_at_site"][sites])][slot]
    focus = obs["neighbors"][origin, neighbor]
    print(origin, focus, obs["site_rates"][focus, exposure - 1])
```

For N lattice sites and K reserved Si slots, `observation_space` is a Gymnasium `Dict`.

| Field | Shape and dtype | Meaning |
|---|---|---|
| `si_at_site` | (N,) int8 | Current substitutional Si occupancy |
| `target_si` | (1, N) int8 | Goal occupancy |
| `protected` | (N,) int8 | Locked carbon sites |
| `atom_at_site` | (N,) int32 | Occupant ID, persistent through swaps |
| `neighbors` | (N, 3) int32 | Site IDs in command order, including periodic bonds |
| `budget` | (2,) int32 | Remaining commands and exposure units |
| `site_rates` | (N, 3, 4) float32 | Per focus site and level, categorical probabilities for exchange, unintended exchange, damage and miss |
| `action_mask` | (9K,) int8 | Legal joint actions, all zero after termination or truncation |

The slot order follows persistent Si IDs. It can differ from sorted site order after an exchange. `env.action_masks()` on the direct environment returns a Boolean mask for compatible learners. The synthetic law covers all legal commands, so `info["model_applicability_mask"]` matches the next observation's mask. Separate research backends can reject a structurally legal command outside their domain.

### Transition diagnostics

| Keys in `info` | Meaning |
|---|---|
| `backend`, `transition_model`, `scenario`, `exchange_law`, `applicability` | Model identity and domain |
| `event`, `success`, `damage`, `synthetic_exchanges`, `invalid_count` | Outcome, verified success and cumulative counts |
| `initial_distance`, `distance`, `occupied` | Initial and current matching hops and number of occupied target sites |
| `steps`, `exposure`, `remaining_actions`, `remaining_dose` | Cumulative and remaining budgets |
| `silicon_slot`, `neighbor_slot`, `origin_site`, `requested_site`, `requested_exposure` | Command and intended site before legality checks, where defined |
| `action_legal`, `protected_attempt`, `step_exposure`, `selected_site`, `beam_position_A` | Legality, charged units and delivered beam location on the ideal sheet |
| `actual_site`, `intended_displacement_A`, `realized_displacement_A` | Exchange landing and periodic minimum-image displacement vectors in Å. No landing gives a zero realized vector for an irradiation. Invalid commands have no delivered vectors. |
| `distance_before`, `occupied_before`, `distance_delta`, `occupancy_delta` | Pre-action metrics and signed changes, after minus before |
| `reward_terms` | Signed components of the scalar returned by `step` |

An `exchange` lands at the focus. An `unintended` exchange lands at another eligible neighbor. That channel becomes a `miss` if no alternative exists. A `miss` consumes exposure without moving Si. An `invalid` command consumes a decision and no exposure. Success, damage or a failed numerical verification terminate the episode. Otherwise exhausting either budget truncates it. The evaluator separately records a policy's first invalid command as a failed trial.

## Reward functions

The default returns the sum of distance reduction, 0.5 times occupancy gain, 6 for verified completion, −0.08 per exposure unit, −4 for damage and −1 for invalid commands. Damage and invalid commands earn no progress or completion terms. Configure nonnegative weights with `StructureRewards`. The optional `action` cost applies to every decision.

```python
weights = StructureRewards(distance=0.75, occupancy=1, completion=8, action=0.02,
                           exposure=0.2, damage=6, invalid=2)
with FabricationEnv(design, settings, reward_weights=weights) as env:
    obs, _ = env.reset(seed=10)
    _, reward, _, _, info = env.step(legal_actions(obs)[0])
    assert reward == sum(info["reward_terms"].values())
```

Alternatively pass `reward_fn`. A callback receives a frozen `RewardTransition` after the event, budget updates, verification and stopping decisions. It exposes detached, read-only `previous` and `current` observations, the encoded `action` (or `None` for malformed input), `terminated`, `truncated` and read-only `info`. The unmodified objective components remain available as `info["default_reward_terms"]` when using a callback.

Return a finite real scalar or a nonempty mapping of names to finite signed contributions. A scalar appears as `{"custom": value}`. Exceptions propagate after the simulator step. Callbacks run as trusted Python. The interface supplies no simulator, mutable state, scenario generator or physical parameters to change. Keep functions independent of external environment references.

```python
def sparse(t: RewardTransition):
    return float(t.info["success"])

def target_edges(obs):
    filled = obs["si_at_site"].astype(bool) & obs["target_si"][0].astype(bool)
    return int(filled[obs["neighbors"][filled]].sum()) // 2

def geometry(t: RewardTransition):
    return {"bonds": target_edges(t.current) - target_edges(t.previous),
            "completion": 8 * t.info["success"],
            "exposure": -0.1 * t.info["step_exposure"],
            "damage": -5 * (t.info["event"] == "damage")}

from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

def fit(objective):
    with FabricationEnv(design, settings, reward_fn=objective) as env:
        return Agent.train(env, steps=1024, seed=17)

report = evaluate(EvaluationPlan(design, settings, 12), fit(geometry),
                  comparators={"sparse": fit(sparse)}, seed=845319)
print({k: v["completion_rate"] for k, v in report["summaries"].items()})
```

The edge term measures lattice adjacency only. `Agent` learns a table over all legal commands for one drawing. Its compact state omits budgets and the target. For multi-target training include the target and relevant budget fields in your policy state.

A standard Gymnasium wrapper can also modify the returned objective. Keep its components consistent for downstream logging.

```python
class DecisionCost(gym.Wrapper):
    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        terms = {**info["reward_terms"], "decision_cost": -0.02}
        return obs, sum(terms.values()), done, truncated, {**info, "reward_terms": terms}

with DecisionCost(FabricationEnv(design, settings)) as env:
    obs, _ = env.reset(seed=10)
    print(env.step(legal_actions(obs)[0])[1])
```

## Optional controllers and masked PPO

The `agents.reference` module provides random, greedy, dose-aware and graph-planning controllers via `baseline(name)`. `ExposureAgent` is a restricted comparison policy with greedy spatial decisions. All are optional. The [UTK notebook](../examples/utk.ipynb) trains a masked neural policy over complete commands. Install `".[ppo]"` for this example.

```python
from atomfab_gym.agents.reference import ppo_policy, train_ppo

with FabricationEnv(design, settings) as env:
    model = train_ppo(env, steps=2048, seed=17)
policy = ppo_policy(model)
```

For continuous beam control, see [beam physics](../notebooks/beam_physics.ipynb). Its policy selects an atom ID, a two-dimensional offset in Å and a physical dwell in seconds under fixed normal incidence.
