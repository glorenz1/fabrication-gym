# Declaring and evaluating a drawing

A sheet has `4 × nx × ny` sites numbered from zero, with `nx ≥ 2` and `ny ≥ 1` to give each site three distinct neighbors. Select one or more target sites and leave editable carbon for exchange. Target sites may be disconnected. Manual starts must contain the same silicon count in each connected editable region as the target. The specified action and exposure budgets must admit a construction route.

The designer previews starts using legal reverse exchanges from the target. Each accepted move increases the minimum matching distance by one. The bounded search can backtrack. It returns a configuration at the declared distance or reports a failure. Easy and hard starts need not be uniformly likely. **Validate** checks a graph construction. The probability of finishing depends on the policy, stochastic events and budgets.

## What a policy sees

| Observation field | Meaning |
|---|---|
| `si_at_site`, `target_si`, `protected` | Current silicon occupancy, declared target (one row), protected carbon |
| `atom_at_site`, `neighbors` | Public atom ID at each site and the three neighbor IDs in action order |
| `budget`, `action_mask` | Remaining action and exposure budgets, and legal joint commands |
| `site_rates` | For each site and exposure, the public probabilities of intended exchange, unintended exchange, damage and miss |

The formal evaluator calls `policy(obs)` with fresh arrays. The training API also returns rewards and diagnostics. Formal callbacks receive only the observation and an optional zero-argument episode reset. Construction paths, evaluation seeds, simulator objects, future events and other controllers’ decisions are outside the callback interface. Atom IDs at reset are assigned from the sorted starting occupancy. The hidden path used to generate that occupancy is discarded.

A declaration fixes the target and evaluation settings before trials begin. The evaluator checks its fingerprint and target occupancy, ignores any hand-drawn initial layer, and generates randomized nontrivial starts. Each policy faces the same start and per-action stochastic stream as its references. Baseline RNGs are separate. Fresh evaluations draw a seed internally. Completed exports publish seeds for reproducible replays. Reusing a published seed is a replay. Run a new evaluation after tuning on a report.

Evaluation uses trusted Python in one process. The callback boundary is an API guarantee. Hostile code with access to the interpreter, a notebook’s variables, files or previously published seeds can circumvent local evaluation. A public adversarial leaderboard would require isolation and independent seed handling.

## Reading a report

| Measurement | Interpretation |
|---|---|
| Target geometry | Number of silicon atoms, adjacent Si pairs, connected Si groups and largest group size on the periodic target graph. These describe the drawing and can be considered separately in human judging. |
| Difficulty | Sheet size, protected and sensitive site counts, initially occupied target percentage, initial matching distance and its fraction of both budgets. |
| Accuracy and progress | Accuracy is the percentage of target sites occupied. Matching distance is the minimum sum of editable-graph hops over one-to-one silicon assignments. Progress is `(initial − final) / initial` and may be negative. Exact completion requires a verified complete target in a valid trial. |
| Damage | Count of synthetic damage events, damage-free completion and attempted beams at protected sites. Protected attempts are blocked and reported as invalid. |
| Beam exposure | Total synthetic units delivered by charged commands, fraction of the budget consumed, and initial matching distance per unit on completed builds. |
| Actions | Total commands, intended and unintended exchanges, unsuccessful irradiations and invalid commands. Action efficiency is initial matching distance divided by command count on completed builds. |
| Computational time | Wall seconds in inference, simulator reset and steps, and the entire episode including bookkeeping. Report generation and training are outside episode time. Physical fabrication time is null in this simulator. |
| Reliability | Exact and damage-free completion rates over **all declared trials**. Means and population standard deviations for accuracy, actions, exposure, damage and computation use valid trials, including partial builds. Completed-build efficiencies use qualifying trials only. |

An illegal command or policy exception records the last observed configuration and reason. An incomplete build or zero denominator yields JSON `null` for the relevant efficiency. Baseline comparisons use paired valid trials, including incomplete builds. Positive differences denote greater accuracy, or lower exposure, action count or damage. Read these differences alongside completion and damage rates. Absolute values remain available when the reference mean is zero.

The fast model samples substitutional exchanges and damage from synthetic rates on a fixed lattice. Adjacent sites indicate geometric neighbors. Experimental bonding, stability, kinetic feasibility and physical timing require independent evidence. The optional atomistic backends have their own domain restrictions. [Scientific backends](scientific-backends.md)
