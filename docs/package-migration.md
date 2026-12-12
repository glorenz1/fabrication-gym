# Migrating from fabrication_gym to AtomFab Gym

Install the local checkout with `python -m pip install .` in a fresh Python 3.11 environment. The distribution changed from `fabrication-gym` to `atomfab-gym` and the import root from `fabrication_gym` to `atomfab_gym`. The wheel ships one implementation. Replace imports and Gymnasium IDs in scripts and notebooks. The old distribution and old IDs are unnecessary for new experiments.

```python
import gymnasium as gym
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign

design = StructureDesign("pair", 3, 3, (4, 5))
with gym.make("atomfab_gym/Fabrication-v0", design=design, settings=RunSettings()) as env:
    obs, info = env.reset(seed=7)
```

## Code and tools

Paths in the table are relative to the respective Python package. All unchanged module paths use the new import root.

| Previous | Current |
|---|---|
| `fabrication_gym/Fabrication-v0` | `atomfab_gym/Fabrication-v0` |
| `fabrication_gym/AtomicFabrication-v0` | `atomfab_gym/AtomicFabrication-v0` |
| `fabrication_gym/ContinuousControl-v0` | `atomfab_gym/ContinuousControl-v0` |
| `CustomFabricationEnv` | `FabricationEnv` |
| `agents.participants` | `agents.reference` |
| `evaluation.showcase.Declaration` | `evaluation.policy.EvaluationPlan` |
| `evaluation.showcase.evaluate`, `export_showcase` | `evaluation.policy.evaluate`, `export_report` |
| `visualization.showcase_html` | `visualization.report_html` |
| `environments.tasks.make_hackathon_env` | `environments.tasks.make_benchmark_env`, also exported by `environments.research` |
| `evaluation.hackathon_benchmark` | `evaluation.profile_benchmark` |
| `evaluation.challenge.make_challenge_env` | `evaluation.compact.make_compact_env` |
| `challenge_layouts_v1.json` | `compact_layouts_v1.json` |
| `reward_profile="hackathon_v1"`, `participant_components` | `reward_profile="progress_v1"`, `progress_components` |
| `observation="participant_full"` | `observation="benchmark_full"` |
| `notebooks/hackathon.ipynb` | `notebooks/beam_physics.ipynb` |
| `notebooks/structure_showcase.ipynb` | `notebooks/interactive_fabrication.ipynb` |
| `fabrication-showcase`, `graphene-showcase` | `atomfab-evaluate` |
| `fabrication-benchmark`, `graphene-hackathon-evaluate` | `atomfab-benchmark` |

Use `atomfab-evaluate PLAN --checkpoint MODEL --output DIRECTORY --seed 17` for a saved exposure or tabular JSON model or masked PPO ZIP. Optional `--training` verifies a recorded checkpoint hash. The CLI includes reference policies by default. Use `--baselines` with no names to omit them. In Python, `evaluate` defaults to no baselines. Request `baselines=BASELINES` from `agents.reference` to reproduce the previous default. Training records and descriptions are optional. The profile benchmark requires the physics extra.

The compact evaluator returns scientific measurements. The former competition score, rules, entry instructions and scoring tests live in the separate local application. That application depends on the installed Gym and consumes `atomfab_gym.evaluation.compact.evaluate_policy`. No reverse dependency is needed.

## Replaying scientific results

- The eight observation arrays, action ordering, seeded start and per-decision streams, matching definition, rate tables and default reward arithmetic are unchanged. Keep the task settings, target order, slot count, controller, training seed, evaluation seed and numerical stack fixed. See [validation](validation.md).
- Existing design JSON, tabular and exposure checkpoints can be read directly. Old evaluation declarations load through `EvaluationPlan.load`. Random-start plans retain the historical fingerprint by hashing the original canonical fields. New plan JSON includes a neutral format identifier and an explicit `manual` flag.
- New reports use `report.json`, `report.html` and the primary key `policy` in place of `participant` under `runs` and `summaries`. Historical reports can still be rendered with `report_html(report)`. For comparison ignore wall times and normalize these keys. The primary action frames and non-timing episode metrics remain comparable.
- Existing atomistic NPZ archives retain the `atomic-fabrication-1` schema. `FabricationConfig.from_dict` translates the two older observation and reward labels on read. Newly emitted receipts use the new profile names. For trusted Python pickles referencing old modules, load with the original package and export the learned values or weights before migration.
- Access resources with `importlib.resources.files("atomfab_gym.data")`. The compact manifest version and two literature catalog source paths changed, so their byte hashes differ. The numerical inputs and potential tables are unchanged. The wheel installs examples, notebooks and guides under `share/atomfab-gym` in the installation prefix.

## Repository layout

```text
atomfab_gym/
  environments/    Gymnasium API, structures, lattice, action spaces and observations
  simulation/      Stochastic transitions, beam execution and backend adapters
  physics/         Potentials, dynamics, relaxation, scattering and microscope models
  agents/          Reference policies, tabular learning, exposure learning and optional PPO
  evaluation/      Rewards, receipts, reproducible evaluation and scientific experiments
  visualization/   Editors, plots, trajectory playback and standalone HTML
  data/            Tersoff tables, parameter files, layout catalogs and viewer template
examples/          Four executable structure experiments
notebooks/         Structure designer, impact experiment and atomistic environment guide
tests/             Regression tests
docs/              Policy, scientific and migration guides
licenses/          Third-party notices
pyproject.toml
README.md
LICENSE
```
