# Graphene atomic fabrication environment

Aim an electron beam at graphene and measure how often a silicon atom exchanges places with a neighboring carbon or the sheet sustains damage. In the impact experiment, a Gymnasium policy chooses an anchor atom, a continuous beam offset in the sheet plane (Å), and a dwell time (s). The environment records recoil momentum, energy transfer, and atomic motion over time (fs).

## Participant notebooks

- **Run the experiment.** Set the specimen, beam, MD parameters, and number of realizations in section 1. Edit `beam_policy` to control the exposure, then inspect a Si–C line scan, two-dimensional probability maps, and a 3D trajectory. An optional scored dimer challenge follows. [Hackathon notebook](notebooks/hackathon.ipynb)
- **Understand the models.** Follow a dimer episode and a carbon-vacancy event to see how the hybrid model samples transitions, verifies structures, and scores a policy. The guide also explains how to interpret the validation results. [Environment guide](notebooks/graphene_environment_guide.ipynb)

## Install

From the directory containing `pyproject.toml`, create a Python 3.11 environment and open the hackathon notebook in JupyterLab.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[notebook,test]"
python -m jupyter lab notebooks/hackathon.ipynb
```

The environment can be developed and installed from this directory alone. The Python modules named `graphene_rl.research_env`, `research_config` and `research_io` implement the registered environment, configuration and checkpoint format inside the package. Research notebooks and campaign scripts are downstream consumers. The full workspace indexes those materials in `research/README.md`.

The hackathon notebook displays results inline. To save a run, set `output_directory` in section 1. It exports the recorded trajectory (`impact_trajectory.npz`), an offline 3D replay (`impact_replay.html`), and the per-trial scan data (`beam_scan.json`). For headless agents, install with `python -m pip install -e .`.

For continuous beam placement, select `FabricationConfig(mode="impact_motion", relative_beam=RelativeBeam())`. Pass that config to the same registered environment and call `reset(seed=...)`. A policy can then call `env.step({"atom_id": 4, "offset_A": [0.25, -0.1], "dwell_s": 0.002})`. The offset is measured in the lab xy plane from atom 4 at command time. The probe can scatter from any illuminated nucleus. The step receipt contains the focus, delivered dwell, struck IDs, momentum transfers and kinetic work. The notebook’s probabilities describe simulated exposures with the chosen force field and verification window. The compact participant tasks below retain their discrete action spaces.

For a RelativeBeam baseline, use `controller(env.unwrapped, rng, "random")` or `"heuristic"` from `graphene_rl.benchmarks`. The random controller samples offsets and affordable dwell times. The heuristic aims at a bonded carbon toward a vacant target and usually requests one configured dwell unit. Both consult the same full-command protection check used by the simulator. `env.unwrapped.is_relative_beam_action_legal(action)` checks an exact-state command without taking a step. Legality does not guarantee a collision or an exchange.

## Run an episode

```python
import numpy as np
from graphene_rl import make_hackathon_env

rng = np.random.default_rng(7)
with make_hackathon_env("single_si_exchange_v1") as env:
    observation, info = env.reset(seed=7)
    while True:
        choices = np.flatnonzero(info["model_applicability_mask"])
        if not len(choices):
            break
        action = int(rng.choice(choices))
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(info["termination_reason"], info["goal_complete"])
            break
```

| Task | Objective | Transition model |
|---|---|---|
| `single_si_exchange_v1` | Move Si to an adjacent site | Stochastic distance-based Putting Dune prior and atomistic product checks |
| `single_si_navigation_v1` | Reach a site several hops away under a dwell budget | Same single-Si prior |
| `multi_si_fabrication_v1` | Assemble a two- or three-Si pattern while respecting protected sites | Synthetic exchange, miss, unintended exchange and damage |
| `single_si_navigation_v2` | Navigate one Si over a longer route | Synthetic, 9 actions |
| `two_si_fabrication_v2` | Place two Si on a substitutional pattern | Synthetic, 18 actions |
| `three_si_fabrication_v2` | Place three Si under a finite exposure budget | Synthetic, 27 actions |

The single-Si tasks have nine compact actions. Multi-Si uses up to 27. The structural mask marks legal commands and the applicability mask also checks model support. Pass `observation="full"` for atomic state or `record=True` to render or save your episode. Each step's `info["action_receipt"]` distinguishes the command, sampled event, structural verification, exposure budget and simulation clock.

### Versioned benchmark layouts

Each v2 task provides eight `train`, four `validation` and six `held_out` layouts. Select one with `make_hackathon_env(task, split="validation", variant=1)`. The packaged catalog records the specimen, target, protected and sensitive sites, exposure budget, scenario, generation seed and an explicit route of legal unit-cost Si–C swaps. Each layout requires at least four successful hops. Starts and target patterns are distinct across splits within a task. Fixed-layout evaluation pairs the same seeds and conditions across controllers. A witness establishes graph reachability; stochastic runs can still exhaust the budget or incur damage.

The two ordinary-site scenarios reuse the project's existing probabilities. Each tuple below corresponds to one, two and three synthetic exposure units. The remaining probability is a miss.

| Scenario or site | Intended exchange | Unintended exchange | Synthetic damage |
|---|---|---|---|
| fabrication | .38, .80, .92 | .17, .085, .035 | .008, .016, .035 |
| stochastic | .55, .70, .80 | 0, 0, 0 | .01, .025, .06 |
| sensitive site in either scenario | .22, .47, .52 | .19, .12, .05 | .23, .32, .42 |

For v2 the compact and full observations include `site_rates[focus_site, exposure_level, outcome]`, with columns intended, unintended, synthetic damage and miss. These are public pre-action assumptions. The legal mask handles occupied and protected sites. A sampled unintended hop becomes a miss when there is no alternative legal neighbor. The calibrated physical models remain gated.

### Reading damage and exposure

Use `damage_budget_increment`, `damage_budget_used` and `damage_limit` to interpret penalties and stopping. A synthetic damage draw can spend budget while the graph remains intact. For MD inspect `transient_broken_and_reformed_bonds` (starting bonds lost and restored within the recorded action), `persistent_broken_bonds`, `persistent_structural_damage` and `ejected_atom_ids`. Persistence is limited to the force-off verification window. `registration_ambiguous`, `topology_valid` and `numerically_stable` report separate conditions. A null hold field means the required evidence was unavailable. The atomistic damage limit counts new endpoint defects or a collision, so a budget event and persistent bond loss can differ.

The exposure ledger separately records requested, charged and delivered units, modeled dwell seconds and physical beam-on seconds when applicable. Synthetic units and guide settings have no physical beam-on time. Read the termination/truncation reason alongside this ledger. `DamageRateProvider.estimate(DamageQuery)` is an extension point for a documented domain and evidence source. The shipped provider describes the synthetic tables; there is no released experimental knock-on damage law.

## Configure an environment

The registered ID is `graphene_rl/AtomicFabrication-v0`. For a custom specimen and target:

```python
import gymnasium as gym
from graphene_rl import CompactBeamActions, FabricationConfig, FabricationGoal, Specimen

config = FabricationConfig(mode="guided_motion", specimen=Specimen(si_sites=(5,)))
goal = FabricationGoal(si_sites=(4,))
base = gym.make("graphene_rl/AtomicFabrication-v0", config=config, goals=goal)
with CompactBeamActions(base, si_slots=1) as env:
    observation, info = env.reset(seed=7)
```

Guided MD applies artificial restraints. Impact MD samples momentum transfer and integrates the response. Unbiased MD and direct-force control are available for custom tasks. The optional `reactive` extra installs the GFN1-xTB force provider. The `multislice` extra supplies abTEM for coherent STEM illumination. The participant tasks use the bundled Putting Dune distance formula. The optional upstream predictor requires a separately configured `PUTTING_DUNE_PYTHON` interpreter. Synthetic outcomes and distance-prior transitions are approximations. Experimental model interfaces abstain without a supported model. To supply your own STEM model artifact use `FabricationConfig.experimental(stem_model_path=...)`. Participant tasks run entirely from the installed package.

For a live target editor, display `EnvironmentWorkbench().widget` from `graphene_rl.environment_editor` in Jupyter. To evaluate the supplied legal-random, greedy and dose-aware controllers, run:

```sh
JAX_PLATFORMS=cpu python -m pytest -q
graphene-hackathon-evaluate --seeds 7 --output runs/controllers.json
graphene-hackathon-evaluate --suite all --split held_out --seeds 901 902 903 904 --output runs/paired.json
```

The all-profile comparison uses the same compact observation, applicability mask and declared task law for every policy. It reports final matching-distance error in hops, completion, exposure, damage, invalid commands and timing inclusive of reset and policy selection. The historical v1-only evaluator remains available.

Public distribution is on hold pending confirmation of redistribution rights for the original code. The third-party notices identify the sources of the numerical parameter files and distance prior. [Notices](licenses/NOTICES.txt)

### Literature-based single-Si beam physics (v0.5.0)

Use `make_hackathon_env("single_si_physical_exchange_v1")` or `make_hackathon_env("single_si_physical_navigation_v1")` for compact 1, 5 and 10 s actions. Use `single_si_relative_beam_v1` for a bonded carbon ID, continuous xy offset in Å and a 0.1–10 s dwell. All three use the registered environment at fixed normal incidence. The defaults are 60 keV, 35 pA and the 300 K neighboring-carbon velocity distribution. Set 55–60 keV with `reset(seed=42, options={"beam_keV": 55})`. Inspect `info["action_receipt"]["sampled_events"]`, `exposure`, `incident_electrons` and `modeled_knock_on` after stepping. Compact actions expose a model-applicability mask. Continuous controls expose a model-anchor mask and a whole-command legality check.

The rates reproduce the fitted Tripathi threshold curves. The spatial extension approximates the measured target-area dose using a normalized effective Gaussian. Exchange and knock-on use exclusive transfer windows on the three nearest carbons. Accepted exchange endpoints undergo minimization and four unforced verification steps. A sampled knock-on stops irradiation with the atomistic product unresolved. Other damage channels and interacting dopants require independent evidence. [Experimental source](https://doi.org/10.1021/acs.nanolett.8b02406)

## Hybrid beam tasks

`hybrid_single_si_exchange_v1` and `hybrid_single_si_navigation_v1` use the existing single-Si literature rates at fixed normal beam incidence. A sampled exchange commits a verified relaxed product. A sampled knock-on ends the episode. The last intact observation keeps its usual dimensions. For an observable-state task, `info["terminal_damage_product"]` holds the removed carbon ID, the surviving nuclei, their sites, bonds, energies and reduced-system relaxation frames. Check `verified` before using the product. The terminal checkpoint retains it even when ordinary frame recording is disabled.

```python
import numpy as np
from graphene_rl import make_hackathon_env
from graphene_rl.hackathon import choose_action

with make_hackathon_env("hybrid_single_si_navigation_v1", record=True) as env:
    obs, info = env.reset(seed=17)
    policy_rng = np.random.default_rng(3)
    while True:
        action = choose_action(env, "dose_aware", policy_rng)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    receipt = info["action_receipt"]
```

For continuous offsets and dwell in seconds, use `AtomicFabricationEnv(FabricationConfig.hybrid(relative_beam=RelativeBeam(1.5, (0.1, 10.0))))`. Use `info["model_anchor_mask"]` to choose an eligible carbon. Physical beam-on seconds and endpoint verification femtoseconds have separate receipt fields.

`hybrid_multi_si_independent_v1` is an opt-in two-Si research approximation. Its default minimum separation is eight periodic graph bonds, with additional local geometry and image checks. A sampled hop leaving its domain is retained and truncates the episode. The separation criteria have no independent irradiation-rate calibration. Guided and synthetic profiles remain available for closer patterns.

### Multi-Si hybrid research tasks

Use the existing Gymnasium factory for the physical-rate benchmarks. Each profile has distinct train, validation and held-out layouts. One action chooses a persistent Si slot, one of three lattice-neighbor slots, and a dwell of 1, 5 or 10 seconds.

```python
from graphene_rl import make_hackathon_env

with make_hackathon_env("hybrid_two_si_fabrication_v2", split="train", variant=0) as env:
    obs, info = env.reset(seed=17)
    action = env.action_space.sample(mask=info["model_applicability_mask"])
    obs, reward, terminated, truncated, info = env.step(action)
    receipt = info["action_receipt"]
```

The other task names are `hybrid_single_si_exchange_v2`, `hybrid_single_si_navigation_v2` and `hybrid_three_si_independent_v1`. Use `graphene_rl.hackathon.variant_count(task, split)` for layout counts. Training defaults to compact observations and recording off. Use `observation="full"` for atomistic observations, `record=True` for replay, or pass a `RelativeBeam` for continuous offset and dwell. Stop stepping on termination or truncation. A zero applicability mask means that the physical-rate model abstains.

The new tasks use the versioned compact Tersoff minimization kernel. Pass `optimized=False` for the historical force-evaluation order. Both versions verify reciprocal occupancy, bonding and four unbiased MD steps after each realized exchange. The optional `background_damage="pristine_c12_v1"` adds an extrapolated room-temperature knock-on channel for pristine-like carbon. Vacancy products are terminal. The two- and three-Si profiles assume isolated-dopant rates in separated local environments. Their joint exchange and damage rates still need independent experimental validation.

### Compact substitutional silicon fabrication

Use `make_hackathon_env("compact_si_dimer_v1", split="held_out", variant=0, interaction_scenario="nominal")` for an adjacent dimer. The other published tasks are `compact_si_trimer_v1` and `silicon_chevron_v1`. Each has two distinct layouts per split. Use `train`, `validation` or `held_out`, and choose a `favorable`, `nominal` or `conservative` interaction scenario. All use the registered AtomicFabrication Gymnasium environment. Actions select a dopant/neighbor slot and a 1, 5 or 10 second dwell. Sample available actions with `env.action_space.sample(mask=info["model_applicability_mask"])`.

For a custom layout, call `make_hackathon_env("custom_si_structure_v1", initial_sites=(13,38), target_sites=(1,2), protected_sites=(8,), exposure_budget=160)`. Construction checks a legal sequence of relaxed reciprocal exchanges and an independently prepared target before returning the environment. The interacting transition probabilities are hypothetical benchmark scenarios. Damage ends the episode. Each accepted product undergoes full-specimen Tersoff minimization and a four-step unbiased hold. An experimental rate calibration would require independent dose-resolved multi-Si recordings.

### Compact fabrication challenge

This standalone packaging of the frozen 0.5.1rc2 simulator includes 60 fixed challenge layouts and a standalone participant notebook. Install `.[viewer]` for trajectory rendering or `.[notebook]` for the interactive target editor.

```python
import numpy as np
from graphene_rl.challenge import make_challenge_env

with make_challenge_env("adjacent_dimer", split="train", variant=0) as env:
    observation, info = env.reset(seed=31)
    action = int(np.flatnonzero(info["model_applicability_mask"])[0])
    observation, reward, terminated, truncated, info = env.step(action)
    print(info["action_receipt"]["exposure"])
```

Choose `adjacent_dimer`, `connected_trimer`, `linear_trimer` or `chevron`. The three sensitivity scenarios use hypothetical interacting-dopant factors. The optional challenge at the end of the notebook shows the policy interface, custom targets and recording controls. [Hackathon notebook](notebooks/hackathon.ipynb)
