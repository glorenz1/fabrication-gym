# Package layout and migration

The distribution is **fabrication-gym**. Import it in Python as **fabrication_gym**. From a fresh checkout run `python -m pip install .`. To migrate an existing virtual environment, uninstall the old distribution (`python -m pip uninstall graphene-fabrication-env`) **before** installing the new one. Replace old Python imports with the paths in the module map below.

```text
fabrication_gym/
  environments/    Gymnasium API, structures, lattice, action spaces and observations
  simulation/      Stochastic transitions, beam execution and backend adapters
  physics/         Potentials, dynamics, relaxation, scattering and microscope models
  agents/          Reference policies, tabular learning, exposure learning and optional PPO
  evaluation/      Rewards, receipts, reproducible evaluation and scientific experiments
  visualization/   Editors, plots, trajectory playback and standalone HTML
  data/            Tersoff tables, parameter files, layout catalogs and viewer template
examples/          Four executable custom structure submissions
notebooks/         Structure designer, impact experiment and atomistic environment guide
tests/             Regression tests
docs/              Participant, scientific and migration guides
licenses/          Third-party notices
pyproject.toml
README.md
LICENSE
```

## Participant and research interfaces

Use `from fabrication_gym import FabricationEnv, StructureDesign, RunSettings` for custom structures. `FabricationEnv` is an alias of the original environment class. Import `fabrication_gym` before calling `gym.make`. In a fresh process you can also use Gymnasium's module prefix, for example `gym.make("fabrication_gym:fabrication_gym/Fabrication-v0", design=design)`.

| Environment | Gymnasium ID |
|---|---|
| Participant site graph | `fabrication_gym/Fabrication-v0` |
| Atomistic research | `fabrication_gym/AtomicFabrication-v0` |
| Continuous control | `fabrication_gym/ContinuousControl-v0` |

Install `.[physics]` and use `fabrication_gym.environments.research` for `AtomicFabricationEnv`, specimen and beam configuration, compact action wrappers and historical environment factories. The distance prior, literature rates, hybrid products, guided MD, electron-impact MD and experimental model interfaces retain their individual applicability checks. The default participant action selects a silicon, neighboring carbon and synthetic exposure. Research environments supporting continuous beam offsets and dwell use their own action spaces. [Scientific backends](scientific-backends.md)

The distribution provides one Python package, `fabrication_gym`. For a script that previously imported `CustomFabricationEnv`, this import preserves the class name used in the rest of that script.

```python
from fabrication_gym import FabricationEnv as CustomFabricationEnv
```

Design JSON, declarations, episode schemas and the JSON starter checkpoints keep their format identifiers. Load pickles that reference retired Python module paths in their original environment. Use that environment to export the learned values or weights and reconstruct the policy through the new imports.

Read resource files through `importlib.resources.files("fabrication_gym.data")`. Update scripts that open the old source directory directly. Installed example and research notebooks live under `share/fabrication-gym/` in the installation prefix. The command-line tools are `fabrication-showcase` and `fabrication-benchmark`. The old `graphene-showcase` and `graphene-hackathon-evaluate` commands remain aliases.

## Module map

The left column lists the previous module basenames. The right column is relative to `fabrication_gym`. Reference actions previously defined in `hackathon_benchmark` now live in `agents.controllers`. The benchmark module still exports `public_action`.

### Environment, policy and evaluation modules

| Old module | Canonical module |
|---|---|
| `actions` | `environments.actions` |
| `atomic_motion` | `physics.atomic_motion` |
| `background_damage` | `physics.background_damage` |
| `beam_experiment` | `evaluation.beam_experiment` |
| `beam_model` | `physics.beam_model` |
| `beam_overlay` | `visualization.beam_overlay` |
| `beam_plots` | `visualization.beam_plots` |
| `beam_surrogate` | `simulation.beam_surrogate` |
| `beam_transition_model` | `simulation.beam_transition_model` |
| `benchmarks` | `evaluation.benchmarks` |
| `challenge` | `evaluation.challenge` |
| `collision_response` | `simulation.collision_response` |
| `compact_tasks` | `environments.compact_tasks` |
| `continuous_control` | `environments.continuous_control` |
| `control_trajectory` | `evaluation.control_trajectory` |
| `custom_env` | `environments.fabrication` |
| `design` | `environments.design` |
| `dose_planner` | `agents.dose_planner` |
| `environment` | `environments.single_dopant` |
| `environment_editor` | `visualization.environment_editor` |
| `evaluate` | `agents.structure_policy` |
| `experimental_stem_backend` | `simulation.experimental_stem_backend` |
| `experimental_transition_model` | `simulation.experimental_transition_model` |
| `fabrication_3d` | `environments.fabrication_3d` |
| `fabrication_tasks` | `environments.fabrication_tasks` |
| `goals` | `environments.goals` |
| `guided_exchange` | `physics.guided_exchange` |
| `hackathon` | `environments.tasks` |
| `hackathon_benchmark` | `evaluation.hackathon_benchmark` |
| `hybrid_products` | `simulation.hybrid_products` |
| `impact_motion` | `physics.impact_motion` |
| `interacting_si` | `physics.interacting_si` |
| `literature_backend` | `simulation.literature_backend` |
| `literature_rates` | `physics.literature_rates` |
| `microscope` | `physics.microscope` |
| `motion_observations` | `environments.motion_observations` |
| `motion_rewards` | `evaluation.motion_rewards` |
| `motion_trajectory` | `evaluation.motion_trajectory` |
| `motion_transitions` | `simulation.motion_transitions` |
| `multislice` | `physics.multislice` |
| `notebook_display` | `visualization.notebook_display` |
| `observations` | `environments.observations` |
| `participants` | `agents.participants` |
| `physical_exposure` | `physics.physical_exposure` |
| `probe` | `physics.probe` |
| `provenance` | `evaluation.provenance` |
| `putting_dune_adapter` | `simulation.putting_dune_adapter` |
| `putting_dune_backend` | `simulation.putting_dune_backend` |
| `putting_dune_worker` | `simulation.putting_dune_worker` |
| `receipts` | `evaluation.receipts` |
| `recoil_library` | `evaluation.recoil_library` |
| `research_config` | `environments.research_config` |
| `research_env` | `environments.atomistic` |
| `research_io` | `environments.episode_io` |
| `retention` | `evaluation.retention` |
| `rewards` | `evaluation.rewards` |
| `showcase` | `evaluation.showcase` |
| `showcase_cli` | `evaluation.showcase_cli` |
| `showcase_html` | `visualization.showcase_html` |
| `structural_analysis` | `evaluation.structural_analysis` |
| `structure` | `environments.structure` |
| `structure_env` | `environments.assembly` |
| `structure_rewards` | `evaluation.structure_rewards` |
| `tabular_agent` | `agents.tabular_agent` |
| `target_generator` | `environments.lattice` |
| `thermal` | `physics.thermal` |
| `training_transitions` | `simulation.training_transitions` |
| `trajectory` | `visualization.trajectory` |
| `vacancy_figure` | `visualization.vacancy_figure` |
| `visualization` | `visualization.rendering` |

### Molecular dynamics modules

| Old module | Canonical module |
|---|---|
| `ase_dynamics` | `physics.ase_dynamics` |
| `compact_tersoff` | `physics.compact_tersoff` |
| `geometry` | `physics.geometry` |
| `potentials` | `physics.potentials` |
| `simulation` | `physics.dynamics` |
| `tight_binding` | `physics.tight_binding` |
| `units` | `physics.units` |
| `data` (potential resources) | `data` |

## Migration validation

These results record the initial package migration on Python 3.11.5 on CPU Linux, when the legacy import shims were still present. The baseline included the local working tree and all 245 collected tests before any module moved. The migrated suite passed those same 245 test IDs and three new API, dependency-isolation and compatibility cases. Both runs emitted the same 74 warnings.

| Check | Result |
|---|---|
| Installation | Built the wheel and installed it outside the checkout. The base installation ran a custom structure, a planner, formal evaluation and the standalone HTML renderer with JAX, JAX MD, PyTorch and sb3-contrib absent. |
| Imports and registrations | All four IDs registered at the time constructed and reset. Shuffled legacy-first and canonical-first imports resolved the 76 in-process implementation modules to identical objects. The canonical module graph has no top-level import cycles. Historical CLI names and module entry points ran. |
| Packaged resources | The seven JSON resources, two Tersoff tables and HTML viewer template matched the pre-migration files byte for byte. All 67 frozen validation data, checkpoint and report files retained their original bytes at migration time. |
| Scientific replay | Six complete stochastic episodes on the trimer and 50-Si UTK targets, a deterministic research step and an impact-MD step matched the pre-migration fingerprints exactly. The checks cover observation arrays, selected actions, rewards, stopping flags, event labels and research trajectory coordinates. |
| Historical evaluation | Replayed all 414 controller episodes across the 12 frozen reports. Initial and final states, animation frames and non-timing metrics matched. The trimer refit reproduced the checkpoint SHA-256. All four large-design PPO checkpoints loaded on CPU. Retraining the UTK notebook reproduced all 12 frozen PPO policy tensors. |
| Notebooks | Ran all seven installed notebooks from empty working directories. Trimer, hexagon, islands and the structure designer ran with the notebook extra alone. UTK also used masked PPO. The environment guide and beam experiment used the physics extra. All five example animations advanced in offline Chromium. |
| Optional backends | JAX 0.8.3 and JAX MD 0.2.29 ran the scientific tests and notebooks. A separate installation exercised a tblite 0.8.0 GFN1-xTB energy/force calculation and an abTEM 1.0.12 multislice flux calculation on a 24-atom sheet. The isolated Putting Dune worker passed its pinned source-hash checks. Before and after the move it returned exactly the same rates for all three upstream priors at both test beam positions. |

The impact notebook again observed no verified exchanges in 87 classifiable dwells, 61 unclassified dwells and 54 persistent-damage events in 148 exposures. The UTK exposure learner again finished 5 of 12 trials and masked PPO finished 0 of 12. These results describe the shipped models and evaluation settings. Timing fields are measured anew during replay. [Scientific model domains](scientific-backends.md) · [UTK example and animations](../examples/utk.ipynb)

### CPU performance

The table gives pre-migration and post-migration medians in milliseconds. Both implementations ran in the same warmed Python process on the same pinned CPU and numerical libraries. The existing profiler ran 32 pairs per design with alternating order, the same three reset seeds and seven start-generation seeds. The graph column counts retained graph array bytes for both versions.

| Design | Sites / Si | Construction | Reset | Start generation | Simulator step | Greedy decision | Graph bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fused rings | 96 / 10 | 2.245 → 2.238 | 1.073 → 1.067 | 0.204 → 0.204 | 0.200 → 0.200 | 0.277 → 0.277 | 11,812 |
| Letter H | 200 / 20 | 2.519 → 2.513 | 1.557 → 1.560 | 0.499 → 0.499 | 0.221 → 0.220 | 0.884 → 0.885 | 40,604 |
| Ring | 192 / 28 | 2.499 → 2.494 | 1.997 → 1.992 | 0.916 → 0.915 | 0.226 → 0.226 | 1.067 → 1.066 | 51,268 |
| UTK | 624 / 50 | 3.619 → 3.614 | 4.872 → 4.872 | 2.254 → 2.259 | 0.272 → 0.272 | 3.869 → 3.871 | 276,436 |

All site-graph median differences were below 1%. An initial short, separate-process benchmark had noisier reset times, particularly on the 28-Si ring. The longer paired run measured 1.997 ms before and 1.992 ms after for that reset. A separate warmed impact-MD step test measured 103.8 ms before and 98.6 ms after over 20 alternating pairs. That measurement includes the 16-step impact and four-step hold configuration in the trajectory verifier. GPU performance and other operating systems were outside these comparisons.

### Run the tests and examples

From a checkout on Python 3.11, run the regression suite and open the trimer notebook to refit the agent, evaluate it and play the results. The historical CPU runs used NumPy 2.4.6, SciPy 1.17.1, ASE 3.30.0 and Gymnasium 1.4.0. The PPO replay also used CPU PyTorch 2.15.0 and sb3-contrib 2.9.2.

```sh
python -m pip install ".[test,notebook,ppo]"
JAX_PLATFORMS=cpu python -m pytest -q
python -m jupyter lab examples/trimer.ipynb
```

Externally supplied experimental artifacts still require their original evidence and applicability checks. The synthetic environment supplies no physical fabrication clock. Byte-level scientific comparisons refer to the tested CPU stack. The literature parameter catalog cites the current source paths for the site-area constant and compact dwell settings. Updating those two citations changed the catalog checksum. All numerical values, units and model assumptions were preserved.
