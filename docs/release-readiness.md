# Hackathon release readiness

**Local release candidate `0.5.1rc2+showcase.3` passed participant workflow validation on Python 3.11.5 and CPU Linux.** Participants can draw their own targets, train from Gymnasium or bring a planner, and submit an offline replay with measured outcomes. The project has selected the MIT License for its original code. Public release is pending confirmation of redistribution rights. [Setup and designer](../README.md) · [MIT License](../LICENSE) · [Third-party notices](../licenses/NOTICES.txt)

## Participant experience

One notebook takes a drawing through difficulty selection, training, a practice build, paired evaluation and export in five executable cells. It opens in the designer and uses a small exposure learner for Run All. The training cell can be replaced with any learner that exposes a loaded observation-to-action policy. The custom agent guide includes a working Q-learning implementation and a complete optional masked-PPO cell. Historical benchmark scores, task catalogs and physics experiments are accessed through the research guide. [Participant notebook](../notebooks/hackathon.ipynb) · [Custom agent guide](custom-agents.md) · [Historical research](scientific-backends.md)

## Reproducible submission

The example participant drew a three-silicon bend on a 16-site periodic sheet. Its target has two adjacent Si pairs in one connected group. One protected site and two sensitive sites constrain the experiment. A small tabular agent learned the full masked beam command from 1,024 training interactions with seed 17. This was a single fit. All 12 formal trials started at exactly two matching hops, with budgets of 18 actions and 32 synthetic exposure units. Independently seeded starts yielded six distinct occupancies on this small sheet. All controllers shared each start and stochastic scenario.

| Controller | Exact | Damage-free | Mean target accuracy | Mean final hops | Synthetic damage events | Mean actions | Mean exposure |
|---|---:|---:|---:|---:|---:|---:|---:|
| Submitted Q-learning policy | 10/12 | 10/12 | 88.9% | 0.92 | 0 | 6.42 | 7.58 |
| Legal random | 1/12 | 1/12 | 47.2% | 3.50 | 8 | 8.83 | 16.50 |
| Greedy | 12/12 | 12/12 | 100% | 0.00 | 0 | 5.67 | 5.67 |

The two incomplete participant trials reached the action limit at five and six remaining hops. Across completed builds the mean efficiencies were 0.640 initial hops per action and 0.469 per exposure unit. Across all 12 participant trials, the saved run averaged 0.099 ms of inference, 2.496 ms of simulator time and 2.743 ms total computation per episode. The JSON includes per-trial values and population standard deviations. The model has no validated conversion to physical fabrication time. [Animation](../examples/submission/showcase.html) · [Results](../examples/submission/showcase.json) · [Drawing](../examples/submission/structure.json) · [Agent source](../examples/submission/agent.py) · [Checkpoint](../examples/submission/agent.json) · [Training record](../examples/submission/training.json) · [Declaration](../examples/submission/declaration.json)

From the repository root, reproduce the submission in its own directory with the commands below. The runner refits the agent, checks its checkpoint hash, reloads the weights, and compares all 36 controller trajectories and their non-timing metrics, including incomplete builds. It also checks target geometry and paired comparisons. Timing is measured anew. [Reproduction script](../examples/submission/reproduce.py)

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -c examples/submission/constraints.txt .
python examples/submission/reproduce.py runs/reproduced-trimer
```

## Validation evidence

| Check | Observed result |
|---|---|
| Installation and dependencies | Installed the wheel into an isolated Python 3.11.5 environment with the notebook extra. The participant workflow ran with JAX, JAX MD, PyTorch and sb3-contrib absent. The full research/test environment used the physics pins and CPU PyTorch. Both dependency checks passed. |
| Notebook and designer | Executed every cell in the default notebook, in a copy importing a custom target and learner, and using the documented optional PPO cell. All three produced checkpoints and 30 valid controller episodes each. In a live JupyterLab session, imported the trimer, clicked a fourth Si, generated and validated its start, and exported the edited drawing. |
| Reproducibility and playback | The installed example reproduced its checkpoint and all 36 episode records outside the checkout. The exported HTML worked in offline Chromium, including controller and trial selection, play and scrubbing. |
| Metrics | Independently reconstructed target occupancy, matching distances, progress, exposure and its budget fraction, action outcomes, damage, both efficiencies and aggregate reliability from 414 episode records in 12 shipped reports. Checked time accounting and absent physical timing. For the new report also checked all four target geometry descriptors against a dense graph built from coordinates. |
| Regression suite | 240 unique tests passed, with zero failures, errors or skips. Four disjoint runs covered all collected files and emitted 74 warnings in total. The immediately preceding 238 test IDs all ran. Two new cases exercise policy-input isolation and periodic target geometry with an isolated silicon site. |
| Larger designs | Reloaded both published starter checkpoints for each of the 10-, 20-, 28- and 50-Si drawings and replayed their paired greedy and planning trials. Their trajectories and non-timing episode metrics matched the earlier records. The earlier validation contains performance profiles, timing variability, unsuccessful builds and all eight animations. |

The available test history contains 220 committed cases, 229 after the first custom-showcase work, 238 after large-design validation and 240 now. The source of an earlier separately reported 238 count before the 229-case snapshot remains unresolved. All cases in the available manifests are accounted for. [Test inventory](test-inventory.json) · [Independent metric audit](../examples/large/audit_reports.py) · [Large designs and performance benchmarks](large-structure-validation.md)

## Evaluation boundaries and limitations

- **Policy inputs.** The callback sees copies of eight public observation arrays. Identical public starts produced identical values in every field across 24 different hidden seeds, while beam outcomes differed. Overwriting every callback array preserved the reference trajectories. The evaluator supplies neither seeds, construction witnesses nor simulator handles to the callback. Python policies execute in-process with trusted code. Published seeds support replays and should be retired for subsequent fresh evaluations. [Policy inputs and metric definitions](evaluation.md)
- **Reachability and scale.** A witness certifies a route through the synthetic site graph. The start generator can hit its search bound, and its sampling distribution is nonuniform. Target distance storage scales with sites times target Si count. Fixed-shape policies need compatible lattice and slot dimensions across their training targets.
- **Interpretation.** Reported geometry describes silicon adjacency, size and connected groups. Structural accuracy and reliability depend on starting difficulty, stochastic dynamics and budgets. A single training seed or a dozen trials gives limited evidence about a learner’s general performance. Complexity and scientific value remain human judgments.
- **Physics and platform.** The synthetic model assumes fixed substitutional sites. Physical kinetics, stability and time require independent validation. The historical backends retain their domain checks. Live integration with external model workers, tblite and abTEM, GPU acceleration and operating systems other than Linux were outside this release check.

To repeat the full regression and metric checks, install the test and PPO extras, then run the following from the repository root. The optional CPU PyTorch command selects the same accelerator configuration used here.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[test,ppo,notebook]"
JAX_PLATFORMS=cpu python -m pytest -q
python examples/large/audit_reports.py examples
```
