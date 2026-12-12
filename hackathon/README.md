# AtomFab hackathon

Train an autonomous agent to build a silicon structure of your own design in graphene. Aim for reliable, accurate fabrication while minimizing beam exposure, unnecessary actions and structural damage. Choose your target, reward function and learning algorithm.

Start with [challenge.ipynb](challenge.ipynb) to run your experiment. Open [example_run.ipynb](example_run.ipynb) to see a complete CPU run on the three-silicon target. The example includes the evaluation tables, an interactive replay and a downloadable experiment archive.

## Installation

Use a fresh Python 3.11 environment. Run these commands in a terminal.

```sh
git clone https://github.com/glorenz1/atomfab-gym.git
cd atomfab-gym
python -m pip install -e ".[notebook]"
python -m jupyter lab hackathon/challenge.ipynb
```

If you already have the repository, run the last two commands from its root. The notebook extra includes pandas, JupyterLab, plotting libraries and widgets. Both starter agents run on a CPU without JAX, JAX MD, PyTorch or tblite.

## Getting started

1. Use **Run All** once with the default settings. For live controls and the download link, run the cells in JupyterLab. Static previews may omit interactive outputs.
2. In sections 2–3, choose a preset or draw your own targets, protected sites and sensitive sites. **Generate start** fixes a starting layout for training. **Clear start** restores randomized starts. Set the budgets and click **Validate**, then continue from the cell below the editor. Rerunning the editor resets your drawing. To use site lists alone, set `USE_DESIGNER = False`.
3. In sections 4–6, inspect legal commands and edit the cells marked **EDIT**. The Q learner controls silicon selection, carbon selection and exposure. The hybrid uses greedy spatial decisions and learns exposure.
4. In sections 7–8, compare repeated trials against the reference controllers. Keep the target, starting conditions, budgets and evaluation panel fixed across policies. Inspect a failure in the replay and explain any trade-off between accuracy, exposure and damage.
5. In section 9, download **fabrication.zip** before closing the kernel. The temporary paths printed in the example belong to the recorded run.

## Expected submission

Submit your **fabrication.zip** and a short explanation of your target, starting difficulty, reward, policy and findings. Include the number of training steps, seeds, evaluation episodes and distinct starts. Report completion, accuracy, damage, exposure and action counts alongside the baselines. Explain a failure or limitation. Use fresh evaluation scenarios after tuning.

The archive contains your structure, training configuration, evaluation plan and results, reward and policy source, checkpoints and offline replay. If you replace the starter learner, include the dependencies and loading code for your model. Verify your own submission by extracting the archive, opening `report.html` and running `python fabrication_policy.py` in the extracted folder with the same environment. This checks that the reloaded policies reproduce the recorded trajectories.

## Optional extensions

Install any additional dependencies in the same environment from the repository root, then restart the kernel.

```sh
python -m pip install -e ".[notebook,ppo]"       # Masked PPO
python -m pip install -e ".[notebook,physics]"   # Section 10 beam physics and MD
python -m pip install tblite==0.8.0               # GFN1-xTB reference only
```

Enable `RUN_IMPACT` for the isolated-silicon investigations. Add `RUN_SWEEPS` for parameter scans or `RUN_REFERENCE` for prescribed impulses and zero-impulse controls. These investigations are optional. Synthetic exposure has no physical time conversion, and graph reachability alone cannot establish experimental stability. See [simulation models and limitations](../docs/scientific-backends.md).
