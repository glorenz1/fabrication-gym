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

### State coverage and replay

From version 0.6.3, each frame records `sites_by_slot` in persistent Si order and the remaining action and exposure budgets. Action frames separate the request (slot, origin, neighbor, requested site and units) from the focus, landing site, event and delivered units. Use the offline slider to compare a request with its realization. A missing landing means no recorded exchange.

For a fixed drawing, collect the distinct decision states during fitting. This example leaves the objective unchanged.

```python
from atomfab_gym import silicon_sites
from atomfab_gym.evaluation.policy import state_coverage

seen = set()
def track(t):
    seen.add(silicon_sites(t.previous))
    return t.info["default_reward_terms"]

with FabricationEnv(design, settings, reward_fn=track) as env:
    agent = Agent.train(env, steps=1024, seed=17)
runs = evaluate(plan, agent, seed=845319)["runs"]["policy"]
print(state_coverage(runs, seen))
```

Every pre-action frame counts once, including repeated visits. The terminal frame contributes no decision. The unseen fraction is undefined with zero decisions. This fraction gives the first-legal fallback frequency for the tabular starter. A learned exposure controller pools configurations by site class, so it can select a learned exposure on a new configuration. A coverage statistic alone says nothing about the quality of that choice.

Summaries include `distinct_starts` over all declared episodes and `damage_rate` over valid episodes (null when none are valid). Account for initial distance, silicon count, geometry, budgets and site rates when comparing results across targets.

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

## Compare single irradiations

The optional physics extra enables repeated continuous commands on a prepared specimen.
Starting with version 0.6.1, freeze both the initial coordinates and thermal velocities
before varying the scattering seed. Supply the original configuration to
`prepare_impact` again to study a different temperature or relaxation protocol.

```python
from atomfab_gym.environments.research import FabricationConfig, FabricationGoal, RelativeBeam
from atomfab_gym.evaluation.beam_experiment import BeamSetting, prepare_impact, run_beam_scan
from atomfab_gym.physics.atomic_motion import MotionConfig

goal = FabricationGoal(si_sites=(4,))
config = FabricationConfig(mode="impact_motion", relative_beam=RelativeBeam(),
                           motion=MotionConfig(temperature_K=300.))
fixed = prepare_impact(config, seed=42, goals=goal)
points = run_beam_scan(fixed, [BeamSetting((0., 0.), .004), BeamSetting((.5, 0.), .004)],
                       pair=(5, 4), goals=goal, realizations=4, seed=123)
for point in points:
    print(point["exchange"], point["damage"], point["progress"])
```

The pair contains persistent Si and bonded carbon IDs. The carbon anchors the lab-plane
offset in Å. Dwell is in seconds. Each point reuses the same list of distinct trial
seeds. Resetting from the original configuration instead resamples preparation, including
thermal velocities. Scans require observable impact MD and at least two hold steps.

`exchange`, `unintended` (another verified pair), `unchanged` (no endpoint change
apart from reversible displacement), `toward` and `damage` report events,
classified and unknown counts, pointwise Wilson intervals and sample bounds.
Damage uses persistent hold evidence and can remain observable after loss of
site registration. Pair outcomes require a stable, verified, intact endpoint.
Trial status distinguishes unsupported commands, unstable integration and
unresolved pairs. Unknown outcomes are excluded from each corresponding estimate.

`progress` measures initial minus final matching hops for one silicon-site goal.
`toward` requires positive progress. Pass reset info as `initial_info` to
`pair_exposure` for this metric on a single such goal. Progress, delivered
`dwell_s` and nominal `incident_electrons` include sample size, mean and
standard error (when at least two observations are available).
These are model estimates conditional on the preparation and verification window.

### Verify a recorded recoil response

Version 0.6.2 includes the initial coordinates, velocities and impulse for one
48-atom, selected 60 keV scattering history (preparation 6102). The input file
`selected_recoil_48.json` records the source filename, response identifier and
SHA-256 of the historical trajectory. It supplies no product coordinates. Use
the optional `reactive` extra for GFN1-xTB. The two empirical force providers
only need `physics`.

```python
from atomfab_gym.environments.research import AtomicFabricationEnv
from atomfab_gym.evaluation.beam_experiment import pair_exposure
from atomfab_gym.evaluation.recoil_library import reference_recoil

cfg, goal, action = reference_recoil("gfn1-xtb")  # or "tersoff", "erhart-albe"
with AtomicFabricationEnv(cfg, goal) as env:
    _, initial = env.reset(seed=0)
    info = env.step(action)[-1]
    outcome = pair_exposure(info, (31, 32), initial_info=initial)
    print(outcome["model"], outcome["exchange"], outcome["persistent_damage"])
```

Use `control=True` to integrate the same preparation with zero impulse. In
this diagnostic the direction is the transferred momentum direction. The
incident electron in the original sampling experiment traveled along +z.
The imposed impulse alone corresponds to 11.2211 eV for a stationary nucleus.
Its kinetic work on the moving carbon is 14.5602 eV. Specifying the work as
the stationary recoil energy would change the impulse.

The trajectory is integrated for 144 fs and checked over a 16 fs force-off
hold at 1 fs per step. The providers see identical starting data without
a new minimization. This isolates their response to one microstate, which
need not be equilibrated for another potential. This conditional test cannot
estimate a probability per electron or dwell. The model and structural
classifications are available as `model` and `structural_types` on
`pair_exposure`. A prescribed impulse has no requested dwell, delivered
beam time or incident electron count.
