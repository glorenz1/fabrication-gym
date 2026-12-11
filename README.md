# Open-ended atomic fabrication in graphene

**Train an autonomous agent to construct an atomic structure of your choice by manipulating silicon dopants in graphene using a simulated electron beam.**

You choose the sheet size, silicon pattern, learning algorithm and training budget. A single structure can be your entire project. Share what your agent built, where it struggled and the resources it used. The showcase leaves complexity, creativity and scientific usefulness to human judgment.

## Design, train, and submit a structure

From the repository root, create a Python 3.11 environment and open the interactive structure designer.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install ".[notebook]"
python -m jupyter lab notebooks/structure_showcase.ipynb
```

1. **Draw.** Run the first cell and click sites on the **Target Si** layer. To resize the sheet, set **Cells x/y** and click **Create blank cell** before drawing. Use **Import design** to open a saved structure.
2. **Choose the starting difficulty.** Set **Start hops**, the action limit and the exposure budget. Mark protected or sensitive sites if desired. **Generate start** previews a randomized configuration. **Validate** checks graph reachability.
3. **Train and submit.** Run the remaining cells with the small exposure learner or replace the training cell with your own policy. The notebook saves the drawing, declaration, training record, checkpoint, JSON results and playable HTML under `runs/my-structure` in the kernel’s working directory. Include any code or dependencies needed to reload your policy. [Structure showcase notebook](notebooks/structure_showcase.ipynb) · [Implement your own agent](docs/custom-agents.md)

## Use the Python API

For headless training, install `python -m pip install .`. Define a pattern using integer site IDs or load the same drawing from the designer with `StructureDesign.load("structure.json")`.

```python
from fabrication_gym import FabricationEnv, RunSettings, StructureDesign

design = StructureDesign("My trimer", nx=4, ny=4, target=(4, 5, 6), protected=(12,))
settings = RunSettings(displacement=2, actions=24, exposure=40)
with FabricationEnv(design, settings) as env:
    obs, info = env.reset(seed=17)
    action = int(obs["action_mask"].nonzero()[0][0])  # Replace with your policy.
    obs, reward, terminated, truncated, info = env.step(action)
```

After importing `fabrication_gym`, Gymnasium also accepts `gym.make("fabrication_gym/Fabrication-v0", design=design, settings=settings)`. The site graph, transition laws, controllers, evaluation, visualization and atomistic physics now live under one package. The default environment runs with NumPy, SciPy, ASE and Gymnasium. Add `ppo` for the optional masked PPO starter or `physics` for the atomistic stack. [Package layout and migration guide](docs/package-migration.md) · [Policy interface and training recipes](docs/custom-agents.md)

## What the structure showcase measures

Silicon substitutes for carbon on a periodic sheet. Each command selects one silicon, a neighboring carbon and 1–3 units of exposure. A synthetic event can produce an intended or unintended exchange, a miss or damage. Protected sites stay carbon. Separate silicon islands are valid when legal exchanges can reach the drawing.

Formal evaluation freezes the target and settings, generates new starts and compares any selected reference controllers on the same stochastic scenarios. The report shows accuracy, exact completion, target geometry, initial and final matching distance, damage, exposure, actions, efficiency and computational time across trials. A graph-reachable pattern can still fail under stochastic dynamics. Experimental stability, feasibility and physical fabrication time require independent evidence. [Metric definitions and policy inputs](docs/evaluation.md)

## Run a fabrication example

Each example starts with editable target sites and budgets. Run the cells in order to see a randomized start, train an agent, compare it with reference controllers, and play any evaluation trial inside the notebook.

| Notebook | Experiment |
|---|---|
| [Bent silicon trimer](examples/trimer.ipynb) | Learn all three beam decisions using tabular Q-learning. |
| [Six-site hexagon](examples/hexagon.ipynb) | Learn exposure while a greedy rule selects each neighboring site. |
| [Two silicon islands](examples/islands.ipynb) | Build two disconnected pairs under the stochastic exchange scenario. |
| [UTK lettering](examples/utk.ipynb) | Compare learned exposure and masked PPO on the same 12 starts for a 50-Si drawing. |

From a Python 3.11 environment at the repository root, the following runs the trimer. The hexagon and islands use the same dependencies. For UTK, install `python -m pip install ".[notebook,ppo]"`.

```sh
python -m pip install ".[notebook]"
python -m jupyter lab examples/trimer.ipynb
```

The four examples display results and playable animations inline. Checkpoints and reports use a temporary directory that is cleaned up when the kernel closes. To keep a particular file, copy it from the notebook's `out` directory while the kernel is open. [Release checks](docs/release-readiness.md)

Historical benchmarks, atomistic simulations and research notebooks have a separate guide. [Scientific backends](docs/scientific-backends.md)

## Explore the atomistic beam experiment

From the repository root, use Python 3.11 and install the physics and notebook dependencies. The impact model runs on a CPU.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install ".[physics,notebook]"
python -m jupyter lab notebooks/hackathon.ipynb
```

The first cell configures the graphene sheet, silicon sites, beam, molecular dynamics, and number of trials. Select a carbon atom, set the beam offset in Å and the dwell in seconds, and send the command through Gymnasium. The same action dictionary can come from your policy. Run the remaining cells for a Si–C alignment scan, two-dimensional exchange and damage maps, energy/current/width/dwell sweeps, recoil energies and momenta, and a 3D trajectory. The probabilities are estimates from repeated impact simulations. [Beam experiment notebook](notebooks/hackathon.ipynb)

## License

The project uses the MIT License for its original code. The two bundled LAMMPS parameter tables and the rate formulas adapted from Putting Dune retain their upstream terms. The source files and accompanying licenses are listed in the third-party notices. [MIT License](LICENSE) · [Third-party notices](licenses/NOTICES.txt)
