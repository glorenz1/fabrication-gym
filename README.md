# Open-ended atomic fabrication in graphene

**Train an autonomous agent to construct an atomic structure of your choice by manipulating silicon dopants in graphene using a simulated electron beam.**

You choose the sheet size, silicon pattern, learning algorithm and training budget. A single structure can be your entire project. Share what your agent built, where it struggled and the resources it used. The showcase leaves complexity, creativity and scientific usefulness to human judgment.

## Start designing

From the repository root, create an environment with Python 3.11. The default workflow runs on a CPU.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install ".[notebook]"
python -m jupyter lab notebooks/hackathon.ipynb
```

1. **Draw.** Run the first cell and click sites on the **Target Si** layer. To resize the sheet, set **Cells x/y** and click **Create blank cell** before drawing. Use **Import design** to open a saved structure.
2. **Choose the starting difficulty.** Set **Start hops**, the action limit and the exposure budget. Mark protected or sensitive sites if desired. **Generate start** previews a randomized configuration. **Validate** checks graph reachability.
3. **Train and submit.** Run the remaining cells with the small exposure learner or replace the training cell with your own policy. The notebook saves the drawing, declaration, training record, checkpoint, JSON results and playable HTML under `runs/my-structure` in the kernel’s working directory. Include any code or dependencies needed to reload your policy. [Participant notebook](notebooks/hackathon.ipynb) · [Implement your own agent](docs/custom-agents.md)

## What the simulator measures

Silicon substitutes for carbon on a periodic sheet. Each command selects one silicon, a neighboring carbon and 1–3 units of exposure. A synthetic event can produce an intended or unintended exchange, a miss or damage. Protected sites stay carbon. Separate silicon islands are valid when legal exchanges can reach the drawing.

Formal evaluation freezes the target and settings, generates new starts and compares any selected reference controllers on the same stochastic scenarios. The report shows accuracy, exact completion, target geometry, initial and final matching distance, damage, exposure, actions, efficiency and computational time across trials. A graph-reachable pattern can still fail under stochastic dynamics. Experimental stability, feasibility and physical fabrication time require independent evidence. [Metric definitions and policy inputs](docs/evaluation.md)

## Reproduce a submission

The bent silicon trimer includes the participant’s Q-learning code, trained weights, custom drawing and evaluation. This command refits it, reloads the checkpoint, verifies recorded trajectories and writes a new offline animation.

```sh
python examples/submission/reproduce.py runs/reproduced-trimer
```

[Fabrication animation](examples/submission/showcase.html) · [JSON results](examples/submission/showcase.json) · [Submission files](examples/submission) · [Release checks and larger designs](docs/release-readiness.md)

Historical benchmarks, atomistic simulations and research notebooks have a separate guide. [Scientific backends](docs/scientific-backends.md)

## License

The project uses the MIT License for its original code. Third-party materials retain their own terms. Public release is pending confirmation of redistribution rights. [MIT License](LICENSE) · [Third-party notices](licenses/NOTICES.txt)
