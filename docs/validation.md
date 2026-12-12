# CPU regression and reproducibility

## Scope

The reference tree was the clean local commit `a5ac89b8121d1bc3d6c57df010a6fc13a10ca85e`. The baseline ran before the package move. The comparison used Linux on CPU, Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1, ASE 3.30.0 and Gymnasium 1.4.0. The extended environment used JAX 0.8.3, JAX MD 0.2.29, CPU PyTorch 2.15.0 and sb3-contrib 2.9.2.

| Check | Result |
|---|---|
| Original suite | 249 passed, 74 warnings |
| AtomFab Gym 0.6.0 | 252 passed, 74 warnings. The 243 retained cases passed after namespace, API and notebook renames, alongside nine new regressions. |
| External application | 7 passed. Six scoring cases moved intact. The vacancy-product test runs in both projects so the Gym checks structure and replay and the application also verifies the score. |
| Gymnasium | Registered and direct trajectories matched. The environment checker exercised seeded resets, space membership, stepping, close and both rendering modes. |
| Base wheel | Installed outside the repository in a fresh Python 3.11 environment. Trained on fixed and varying targets, rendered, evaluated and wrote offline reports with JAX, JAX MD, PyTorch and sb3-contrib absent. |
| Installation data | Verified both potential files byte for byte. Compared all JSON inputs to the reference after updating the compact catalog version and two source paths. |
| Notebooks | Executed all four examples, the interactive fabrication editor, the atomistic guide and beam physics in separate working directories. The three smaller examples and editor ran without the optional physics and PPO stacks. |
| Independent report audit | Reconstructed graph distances, occupancy, action and exposure ledgers, event counts, efficiencies, reliability, timing bounds and paired starts for 216 episode records in six reports. All six offline HTML replays passed controller selection, episode selection, playback and scrubbing in Chromium. |

### Historical replay

The trimer Q-table refit reproduced SHA-256 `142687b1db0a535da8e2d796a9fe950c40d3675b85231ec040df37be2081f4e0`. All 168 original example episode records matched the archived frames and non-timing metrics. The new trimer and ring comparisons added 18 records, and the interactive notebook produced 30.

Separately, reloading the reference checkpoints reproduced all 414 controller episode records from 12 frozen reports, including the four larger PPO policies. This count overlaps the example checks. Comparisons normalized renamed JSON fields and excluded wall times.

Eight before-and-after fingerprints matched. They cover greedy trimer and 50-Si UTK episodes at seeds 7, 31 and 1729, plus fast research and impact-MD steps at seed 42. A two-Si archived full-observation benchmark checkpoint from the original tree resumed with the same next observation, reward and stopping flags. Its action receipt differed only in the renamed reward profile. The hashes include observation array bytes, commands, rewards, event labels and stopping flags, with atomistic trajectory coordinates for the research cases. The CPU impact scan again produced 0 verified exchanges in 87 classifiable dwells, 61 unknown exchange outcomes and 54 persistent damage events in 148 simulated exposures. These counts describe the model and its finite verification window.

### Training objective comparison

The [trimer notebook](../examples/trimer.ipynb) trained each tabular agent with seed 17 for 1,024 interactions. The common evaluation seed was 845319. Each of the 12 trials began two matching hops away and allowed 18 actions and 32 exposure units.

| Objective | Exact builds | Mean accuracy | Mean final hops | Damage events | Mean actions | Mean exposure |
|---|---:|---:|---:|---:|---:|---:|
| Default shaped | 10/12 | 88.9% | 0.92 | 0 | 6.42 | 7.58 |
| Completion only | 1/12 | 50.0% | 2.08 | 4 | 11.92 | 13.08 |

This is a single fit per objective on one small task. Across 25 separate seeds, replaying identical commands under the default reward, different weights and a custom callback gave identical observations, events, budgets, displacements and stopping flags. Training can change an agent's actions. Evaluation uses the same [metrics](evaluation.md) for all agents.

### Performance

The original and migrated fast environments ran in alternating order on the same pinned CPU with single-threaded numerical libraries. After warming up, each design used 100 paired reset seeds and up to 18 first-legal commands per episode. The table reports median reset and median per-episode median step times in microseconds. Timings include the new default diagnostics. The table excludes policy selection and user callbacks.

| Design | Reset before | Reset after | Step before | Step after |
|---|---:|---:|---:|---:|
| Trimer, 16 sites | 814.8 | 817.6 | 177.2 | 183.1 |
| UTK, 624 sites | 4765.7 | 4760.0 | 247.6 | 252.2 |

On this run reset times changed by less than 1%. Steps took approximately 3.3% longer on the trimer and 1.9% longer on UTK. These are local measurements. Custom callbacks incur additional snapshot copies and user computation.

## Repeat the checks

From a Python 3.11 environment in the checkout, run

```sh
python -m pip install ".[test,notebook,ppo]" build
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q
python -m build --wheel --outdir ../atomfab-dist
```

Install the wheel in a separate virtual environment and change to a directory outside the checkout for the [quick start](../README.md#quick-start). For notebook verification, install the matching extras and run the files installed under `share/atomfab-gym`. The examples use temporary output directories. Save files from `out` before closing the kernel to retain them.

The repository tests include the trimer refit, hashes of the four fixed evaluation plans, large connected and disconnected drawings, target sampling, mask and command checks, read-only callback isolation and physics regressions. The broader historical comparisons used a separate local validation archive. The Gym and its tests require no archive. Live experimental workers, independent experimental calibration, GPU performance and platforms other than Linux were outside this validation. Synthetic exposure has no physical duration.
