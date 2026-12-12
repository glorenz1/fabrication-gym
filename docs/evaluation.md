# Evaluating fabrication policies

A sheet has `4 × nx × ny` sites numbered from zero, with `nx ≥ 2` and `ny ≥ 1` to give each site three distinct neighbors. Select one or more target sites and leave editable carbon for exchange. Target sites may be disconnected. Manual starts must contain the same silicon count in each connected editable region as the target. The specified action and exposure budgets must admit a construction route.

The designer previews starts using legal reverse exchanges from the target. Each accepted move increases the minimum matching distance by one. The bounded search can backtrack. It returns a configuration at the declared distance or reports a failure. Easy and hard starts need not be uniformly likely. **Validate** checks a graph construction. The probability of finishing depends on the policy, stochastic events and budgets.

## Compare policies on paired trials

```python
from pathlib import Path
from atomfab_gym import FabricationEnv, StructureDesign, RunSettings
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate, export_report

design = StructureDesign("Bent trimer", 2, 2, (0, 1, 7), protected=(6,), sensitive=(3, 4))
settings = RunSettings(displacement=2, actions=18, exposure=32)
plan = EvaluationPlan(design, settings, episodes=12)
with FabricationEnv(design, settings) as env:
    shaped = Agent.train(env, steps=1024, seed=17)
with FabricationEnv(design, settings, reward_fn=lambda t: float(t.info["success"])) as env:
    sparse = Agent.train(env, steps=1024, seed=17)
report = evaluate(plan, shaped, comparators={"sparse": sparse}, baselines=("greedy",),
                  seed=845319, training={"steps": 1024, "seed": 17})
print(report["summaries"]["policy"])
result, viewer = export_report(report, Path.home() / "atomfab-results" / "trimer")
```

The evaluator runs only the supplied policy unless you request optional `baselines` or named `comparators`. It creates a fresh environment with the plan's settings, ignores training rewards and uses the same metrics for each controller. A declared target stays fixed. To evaluate a multi-target policy use one plan per target, with the training slot count in `si_slots`. Repeat fits under multiple training seeds to measure training variability separately from episode variability.

The `runs` and `summaries` dictionaries use `"policy"` for the primary controller and the requested names for comparisons. The report includes the evaluation seed, per-trial seeds, action frames, synthetic rate tables, training metadata, plan fingerprint and package versions. `export_report` writes `report.json` and an offline `report.html` viewer. For reproducibility, save the plan via `plan.save(path)`, the training configuration and the exact policy checkpoint. Record any policy RNG seeds separately. Reload with `EvaluationPlan.load(path)`.

## What a policy sees

| Observation field | Meaning |
|---|---|
| `si_at_site`, `target_si`, `protected` | Current silicon occupancy, declared target (one row), protected carbon |
| `atom_at_site`, `neighbors` | Public atom ID at each site and the three neighbor IDs in action order |
| `budget`, `action_mask` | Remaining action and exposure budgets, and legal joint commands |
| `site_rates` | For each site and exposure, the public probabilities of intended exchange, unintended exchange, damage and miss |

The evaluator calls `policy(obs)` with fresh arrays. The training API also returns rewards and diagnostics. Policy callbacks receive only the observation and an optional zero-argument episode reset. Construction paths, evaluation seeds, simulator objects, future events and other controllers’ decisions are outside the callback interface. Atom IDs at reset are assigned from the sorted starting occupancy. The hidden path used to generate that occupancy is discarded.

An evaluation plan freezes the target and settings. By default it drops any hand-drawn initial layer and generates independently seeded, nontrivial starts. Some configurations may repeat. Set `manual=True` on the plan to hold the initial occupancy fixed across stochastic scenarios. The evaluator verifies the fingerprint and target. All controllers share each start, transition law, budget and per-decision stochastic stream. Additional random draws on one step do not shift the following step's stream. Baseline RNGs are separate. If you omit `seed`, the evaluator draws one and includes it in the completed report. Use a fresh evaluation after tuning on a replay.

Callbacks run as trusted Python in the same process. The input contract cannot isolate code that deliberately inspects process memory, files or notebook globals.

## Reading a report

| Measurement | Interpretation |
|---|---|
| Target geometry | Number of silicon atoms, adjacent Si pairs, connected Si groups and largest group size on the periodic target graph. These describe the drawing independently of the controller. |
| Difficulty | Sheet size, protected and sensitive site counts, initially occupied target percentage, initial matching distance and its fraction of both budgets. |
| Accuracy and progress | Accuracy is the percentage of target sites occupied. Matching distance is the minimum sum of editable-graph hops over one-to-one silicon assignments. Progress is `(initial − final) / initial` and may be negative. Exact completion requires a verified complete target in a valid trial. |
| Damage | Count of synthetic damage events, damage-free completion and attempted beams at protected sites. Protected attempts are blocked and reported as invalid. |
| Beam exposure | Total synthetic units delivered by charged commands, fraction of the budget consumed, and initial matching distance per unit on completed builds. |
| Actions | Total commands, intended and unintended exchanges, unsuccessful irradiations and invalid commands. Action efficiency is initial matching distance divided by command count on completed builds. |
| Computational time | Wall seconds in inference, simulator reset and steps, and the entire episode including bookkeeping. Report generation and training are outside episode time. Physical fabrication time is null in this simulator. |
| Reliability | Exact and damage-free completion rates over **all declared trials**. Means and population standard deviations for accuracy, actions, exposure, damage and computation use valid trials, including partial builds. Completed-build efficiencies use qualifying trials only. |

An illegal command or policy exception records the last observed configuration and reason. An incomplete build or zero denominator yields JSON `null` for the relevant efficiency. Baseline comparisons use paired valid trials, including incomplete builds. Positive differences denote greater accuracy, or lower exposure, action count or damage. Read these differences alongside completion and damage rates. Absolute values remain available when the reference mean is zero.

The fast model samples substitutional exchanges and damage from synthetic rates on a fixed lattice. Adjacent sites indicate geometric neighbors. Experimental bonding, stability, kinetic feasibility and physical timing require independent evidence. The optional atomistic backends have their own domain restrictions. [Scientific backends](scientific-backends.md)
