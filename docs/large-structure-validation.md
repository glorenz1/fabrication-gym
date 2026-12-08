# Large-structure validation for showcase.2

The local `0.5.1rc2+showcase.2` build is ready for open-ended **synthetic, graph-based fabrication**. Participants can draw their own target, train or load a policy, and submit its replay and measured outcomes. The 50-Si lettering illustrates the range under a short training budget. Across 12 paired starts, graph planning finished 8 builds, learned exposure finished 5, greedy finished 1 and masked PPO finished 0. These runs characterize the supplied controllers at the stated difficulty and budget.

## Designs and animations

Dark sites are substitutional silicon. The fused hexagons share a bond, the 28-site perimeter forms a closed cycle, and the letters are patterns of occupied sites on the underlying sheet. Letter strokes can include carbon between silicon sites.

![Declared target silicon sites for two fused hexagons, the letter H, a ring and UTK lettering](large-targets.png)

| Imported drawing | Si | Cell dimensions (sites) | Initial hops | Mean initially correct | Action / exposure limits | Offline animations | JSON reports |
|---|---|---|---|---|---|---|---|
| [Fused hexagons](../examples/large/fused-rings/structure.json) | 10 | 6 × 4 (96) | 5 | 74.2% | 20 / 35 | [Exposure](../examples/large/fused-rings/exposure/showcase.html) · [PPO](../examples/large/fused-rings/ppo/showcase.html) | [Exposure](../examples/large/fused-rings/exposure/showcase.json) · [PPO](../examples/large/fused-rings/ppo/showcase.json) |
| [Letter H](../examples/large/letter-h/structure.json) | 20 | 10 × 5 (200) | 9 | 62.5% | 36 / 63 | [Exposure](../examples/large/letter-h/exposure/showcase.html) · [PPO](../examples/large/letter-h/ppo/showcase.html) | [Exposure](../examples/large/letter-h/exposure/showcase.json) · [PPO](../examples/large/letter-h/ppo/showcase.json) |
| [Ring](../examples/large/ring/structure.json) | 28 | 8 × 6 (192) | 14 | 67.0% | 56 / 98 | [Exposure](../examples/large/ring/exposure/showcase.html) · [PPO](../examples/large/ring/ppo/showcase.html) | [Exposure](../examples/large/ring/exposure/showcase.json) · [PPO](../examples/large/ring/ppo/showcase.json) |
| [UTK](../examples/large/utk/structure.json) | 50 | 26 × 6 (624) | 20 | 66.5% | 80 / 140 | [Exposure](../examples/large/utk/exposure/showcase.html) · [PPO](../examples/large/utk/ppo/showcase.html) | [Exposure](../examples/large/utk/exposure/showcase.json) · [PPO](../examples/large/utk/ppo/showcase.json) |

Open either HTML file locally. Select the controller and episode to inspect the declared target, initial state, final state and every beam command. Each pair of reports includes the corresponding trained participant and both reference controllers.

## Evaluation protocol

Each design was exported through the designer and frozen in a fingerprinted declaration. Both learners specialized on that design for 2,048 training actions with training seed 17. Each frozen policy then faced 12 independently seeded randomized starts generated from evaluation seed 8675309, with the declared **exact** matching distance. All four controllers shared the same 12 initial occupancies, per-step stochastic streams, target, ordinary and sensitive rates, protections and budgets. All 12 occupancies were distinct within each design. Every design used the fabrication scenario with protected sites 0 and 1 and sensitive sites 4–6.

- **Learned exposure** uses a greedy minimum-distance heuristic to choose silicon and neighbor. It learns a six-entry table of mean immediate reward for three exposure levels in two site classes. Training samples affordable exposures uniformly. Evaluation selects the highest estimated mean reward.
- **Masked PPO** learns a categorical distribution over the complete silicon-slot, neighbor and exposure command. The simulator masks illegal or unaffordable actions. Two 32-unit hidden layers, 128-step rollouts, minibatches of 64 and six optimization epochs per rollout were used on CPU. Evaluation used deterministic predictions. The training record stores the PPO hyperparameters. Both learners use the package’s default fabrication reward.
- **Greedy** maximizes one-step reduction of minimum matching distance and prefers the cheapest command on a tie. **Graph planning** weights paths by the published exposure and damage law and accounts for possible stray exchanges. Both are observation-only, untrained references.

### Outcomes across randomized starts

Each row contains 12 valid trials. Exact completions were also damage-free completions because the first damage event terminates a trial. Damage and budget stops are trial totals. Accuracy, final hops, exposure and actions are means over all trials, including incomplete ones. Efficiency is the mean of each completed trial's initial hops divided by its exposure or action count. A dash means no trial qualified.

| Design | Controller | Exact & damage-free | Final accuracy | Final hops | Damage events | Budget stops | Exposure units | Actions | Hops/unit | Hops/action |
|---|---|---|---|---|---|---|---|---|---|---|
| Fused hexagons | Learned exposure | 11/12 | 98.3% | 0.25 | 1 | 0 | 15.0 | 5.0 | 0.325 | 0.974 |
| Fused hexagons | Masked PPO | 1/12 | 78.3% | 6.17 | 4 | 7 | 28.6 | 15.9 | 0.357 | 0.500 |
| Fused hexagons | Greedy | 9/12 | 95.0% | 0.92 | 1 | 2 | 14.2 | 14.2 | 0.428 | 0.428 |
| Fused hexagons | Graph planning | 12/12 | 100.0% | 0.00 | 0 | 0 | 13.7 | 6.8 | 0.400 | 0.800 |
| Letter H | Learned exposure | 9/12 | 95.8% | 1.00 | 3 | 0 | 26.2 | 8.8 | 0.313 | 0.939 |
| Letter H | Masked PPO | 0/12 | 60.0% | 12.50 | 6 | 6 | 47.9 | 18.7 | — | — |
| Letter H | Greedy | 8/12 | 95.0% | 1.67 | 1 | 3 | 26.3 | 26.3 | 0.379 | 0.379 |
| Letter H | Graph planning | 11/12 | 98.3% | 0.33 | 1 | 0 | 25.0 | 12.4 | 0.366 | 0.734 |
| Ring | Learned exposure | 8/12 | 94.3% | 2.75 | 4 | 0 | 37.5 | 12.5 | 0.316 | 0.948 |
| Ring | Masked PPO | 0/12 | 65.5% | 19.75 | 8 | 4 | 41.2 | 26.5 | — | — |
| Ring | Greedy | 6/12 | 94.3% | 3.00 | 1 | 5 | 44.9 | 44.9 | 0.358 | 0.358 |
| Ring | Graph planning | 9/12 | 95.8% | 1.50 | 3 | 0 | 34.5 | 17.2 | 0.382 | 0.763 |
| UTK | Learned exposure | 5/12 | 90.8% | 5.67 | 7 | 0 | 48.9 | 16.3 | 0.304 | 0.911 |
| UTK | Masked PPO | 0/12 | 63.8% | 38.42 | 3 | 9 | 79.4 | 70.1 | — | — |
| UTK | Greedy | 1/12 | 89.3% | 7.17 | 4 | 7 | 65.1 | 65.1 | 0.282 | 0.282 |
| UTK | Graph planning | 8/12 | 95.0% | 3.17 | 4 | 0 | 46.9 | 23.4 | 0.383 | 0.768 |

Masked PPO's final mean matching distance on UTK was higher than its initial distance. Its occupancy percentage alone would hide that regression. Short episodes can also signal early damage. The downloadable JSON contains individual termination reasons, variability and per-seed metrics. Twelve starts per design and one training seed per learner limit conclusions about reliability and training variance.

## Computational performance

The elapsed times below measure the released CPU implementation on an Intel Xeon Gold 6248R with one logical CPU per worker and native math thread limits of one. Training time includes constructing the environment, fitting and saving the checkpoint. No performance threshold was used for admission.

| Design | Si | Steps per learner | Learned exposure (s) | Masked PPO (s) |
|---|---|---|---|---|
| Fused hexagons | 10 | 2,048 | 6.0 | 15.7 |
| Letter H | 20 | 2,048 | 3.4 | 4.4 |
| Ring | 28 | 2,048 | 10.7 | 15.1 |
| UTK | 50 | 2,048 | 11.9 | 6.3 |

For evaluation, each entry is mean wall milliseconds per episode. Simulator time includes reset and steps. Total time also includes policy inference and bookkeeping. Population standard deviations are in the JSON summaries. These times vary with hardware and load. The validation environment used Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1, Gymnasium 1.4.0, PyTorch 2.15.0+cpu and sb3-contrib 2.9.2.

| Design | Controller | Inference (ms) | Simulator (ms) | Total compute (ms) |
|---|---|---|---|---|
| Fused hexagons | Learned exposure | 1.7 | 15.6 | 17.4 |
| Fused hexagons | Masked PPO | 21.8 | 12.0 | 34.3 |
| Fused hexagons | Greedy | 4.3 | 17.7 | 29.1 |
| Fused hexagons | Graph planning | 42.9 | 4.6 | 60.8 |
| Letter H | Learned exposure | 8.0 | 9.3 | 17.6 |
| Letter H | Masked PPO | 11.9 | 7.0 | 19.4 |
| Letter H | Greedy | 25.3 | 10.9 | 36.9 |
| Letter H | Graph planning | 34.6 | 9.2 | 44.2 |
| Ring | Learned exposure | 48.5 | 27.4 | 76.2 |
| Ring | Masked PPO | 63.5 | 21.7 | 86.1 |
| Ring | Greedy | 162.9 | 45.1 | 209.2 |
| Ring | Graph planning | 146.1 | 33.6 | 180.2 |
| UTK | Learned exposure | 62.7 | 28.1 | 91.3 |
| UTK | Masked PPO | 49.9 | 27.7 | 79.9 |
| UTK | Greedy | 246.5 | 26.7 | 275.1 |
| UTK | Graph planning | 183.6 | 41.0 | 225.3 |

### Graph storage and reset costs

The previous custom workflow allocated dense adjacency and all-pairs distances, then recomputed distances on the editable region. The release builds periodic bonds from nearby pairs, uses a sparse adjacency graph and caches editable distances only to the K selected target sites. The participant simulator computes matching and legal commands directly. It avoids constructing legacy observation features that a compact policy never reads. Endpoint checking still evaluates all pairwise geometric constraints, in bounded row blocks.

The profile used the same installed-package harness, drawings, CPU affinity, three reset seeds and up to 12 greedy steps per seed on both builds. Generation is the median of seven additional seeded draws. Reset, step and controller entries are medians measured separately. Graph storage counts distinct retained NumPy graph buffers after sampling, excluding policy caches, model weights, observations and runtime overhead. The constructor peak measures traced allocations. Process RSS includes other memory. [Profiler](../examples/large/profile_workflow.py) · [Previous measurements](../examples/large/profile-before.json) · [Release measurements](../examples/large/profile-after.json)

| Design | Graph KiB, before → after | Generate ms | Reset ms | Simulator step ms | Greedy inference ms |
|---|---|---|---|---|---|
| Fused hexagons | 159.8 → 11.5 | 1.59 → 0.22 | 6.58 → 1.18 | 0.56 → 0.21 | 1.65 → 0.31 |
| Letter H | 678.1 → 39.7 | 4.74 → 0.52 | 20.34 → 1.62 | 1.25 → 0.22 | 5.27 → 0.95 |
| Ring | 625.5 → 50.1 | 4.91 → 0.96 | 22.89 → 2.29 | 1.57 → 0.23 | 5.25 → 1.15 |
| UTK | 6,508.1 → 270.0 | 38.06 → 2.33 | 182.77 → 8.05 | 5.46 → 0.28 | 41.09 → 4.03 |

For UTK, retained graph buffers fell from 6,664,320 to 276,436 bytes. Storage scales as O(N + NK) for N sites and K targets. With a fixed silicon fraction, NK still grows quadratically. Legacy science interfaces can materialize dense arrays on demand. The weighted planner caches up to four distance tables and computes forward paths in row batches to preserve tie breaking. Pairwise endpoint verification still costs quadratic work even though its temporary memory is bounded.

Randomized start generation keeps unexplored alternatives when a reverse-swap walk reaches a dead end. The search remembers explored states and returns a start only at the declared displacement. Every accepted step is legal and raises exact matching distance by one. This samples randomized constructions without guaranteeing a uniform draw over configurations at that distance. Manual initial states still require a construction witness. An exhausted search reports impossibility when exhaustive, or a distinct search-limit error when bounded. Impossibility here concerns the monotone construction search. For old, external results, keep the original code version with the seed since generator changes can change a draw. The three previously shipped demonstrations replayed successfully.

## Regression and participant checks

The sole committed repository snapshot, `fdd55ab`, collected **220** distinct pytest cases. The previous open-ended tree contained all 220 plus nine showcase cases, totaling **229**. All 26 committed test files are byte-identical to the originals. The archived 0.5.1rc2 environment run recorded 219 passes and separately counted its research suite. The standalone baseline added a beam-geometry test and strengthened a replay assertion. No historical 238-case collection manifest was located, so the source of that earlier reported count is unresolved.

This release independently reaches **238 unique passing cases**, with zero failures, skips or deselections. The four disjoint test runs emitted 74 warnings. Its nine new cases check sparse topology and protected paths against a dense reference, exact-start backtracking, all four large designs and geometric verification across block boundaries. Every case in the available 220- and 229-case inventories was exercised. The test inventory records the additions and the collection fingerprints. [Test inventory](test-inventory.json)

The participant notebook executed all nine code cells outside the checkout using a clean install. The default run trained the exposure starter. Two more notebook runs imported the 10-Si drawing and completed the workflow using masked PPO and a custom observation-only policy. A live JupyterLab check imported the 50-Si UTK design, added a 51st silicon site, generated and validated an exact-distance start, and exported the edited drawing through the widget.

Reloading all eight large-design checkpoints reproduced all 288 reported controller episodes, including the two shared baselines repeated for pairing checks. There were 192 distinct design/controller/seed combinations. The three earlier demonstrations also reproduced their 90 episode records. Every recorded trajectory and non-timing episode metric matched. An independent frame-based audit checked distances, occupancies, exposure, actions, efficiencies, damage, reliability, seed pairing and timing consistency across all 378 records. Offline browser checks opened all eight new HTML reports and exercised playback, episode selection and scrubbing. [Metric audit](../examples/large/audit_reports.py)

## Participant setup and reproduction

From the repository root with Python 3.11, run the following commands to start designing. CPU-only participants can use the default learned-exposure starter or their own policy.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install ".[notebook]"
python -m jupyter lab notebooks/hackathon.ipynb
```

Draw in the target layer or import a JSON drawing. When Jupyter starts inside `notebooks/`, for example, enter `../examples/large/utk/structure.json` in **JSON path** and click **Import design**. Choose start hops and budgets, generate and validate a preview, then run the remaining cells. Use the participant notebook’s training cell to supply your own policy. A trained custom model can use the same observation and integer-action interface. [Participant notebook](../notebooks/hackathon.ipynb) · [API and submission instructions](../README.md)

To reproduce these CPU PPO and exposure demonstrations from the saved checkpoints, install the optional PPO dependencies. The first command below selects the CPU build of PyTorch. The replay script reloads the declarations and checkpoints, verifies their hashes and compares every trajectory and non-timing episode metric with the reference. Use `train` with a new output directory to repeat fitting. Use `--design utk` to select just the lettering.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[notebook,test,ppo]"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
python examples/large/validate.py replay runs/large-replay
python examples/large/audit_reports.py examples
python -m pytest -q
```

## Scope and limitations

The fast simulator samples synthetic substitutional exchanges and damage. It supplies an editable-graph reachability check. Experimental feasibility, thermal stability and physical fabrication time require independent evidence. Exposure units have no calibrated duration, and physical time is null in every synthetic report. Local evaluation assumes trusted policy code. Historical beam physics, fixed benchmarks and research records retain their separate domains. The existing distribution hold for the original code still applies. [Scientific backends](scientific-backends.md) · [Third-party notices](../licenses/NOTICES.txt)
