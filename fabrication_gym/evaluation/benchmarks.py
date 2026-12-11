"""Small reference tasks and paired CPU rollouts. No learned controller is required."""
from .provenance import RATE_MODES

from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from fabrication_gym.physics.atomic_motion import MotionConfig
from fabrication_gym.environments.goals import FabricationGoal
from fabrication_gym.environments.research_config import FabricationConfig, Specimen
from fabrication_gym.simulation.training_transitions import ExchangeRates


def tasks():
    single = Specimen(si_sites=(5,))
    common = FabricationConfig(specimen=single)
    fast = replace(common, mode="fast", rates=ExchangeRates())

    def entry(config, name, **goal):
        return config, FabricationGoal(name=name, **goal)

    return {
        "thermal": entry(
            replace(
                common,
                mode="unbiased_md",
                motion=MotionConfig(temperature_K=300),
                ensemble="nve",
                episode_steps=8,
            ),
            "300 K initial velocities, intact for 96 fs",
            min_time_fs=96,
            maintain=True,
        ),
        "displacement": entry(
            replace(common, mode="direct_force"),
            "Raise silicon by 0.30 Å",
            offsets=((5, 0, 0, 0.30),),
            tolerance_A=0.09,
            coordination=((5, 3),),
        ),
        "inversion": entry(
            replace(common, mode="direct_force"),
            "Invert silicon buckling",
            buckling=((5, -1, 0.20),),
            si_sites=(5,),
        ),
        "guided": entry(common, "One neighboring guided exchange", si_sites=(4,)),
        "navigation": entry(fast, "Navigate to a distant reference site", si_sites=(23,)),
        "pair": entry(
            replace(fast, specimen=Specimen(si_sites=(5, 21))),
            "Assemble two silicon atoms",
            si_sites=(6, 22),
        ),
        "triple": entry(
            replace(fast, specimen=Specimen(si_sites=(5, 21, 36)), episode_steps=16, exposure_budget=32),
            "Assemble a bent three-site pattern",
            si_sites=(17, 18, 19),
        ),
        "protected": entry(
            replace(fast, rates=FabricationConfig().rates, episode_steps=10, exposure_budget=12),
            "Reach the target around protected sites",
            si_sites=(23,),
            protected_sites=(6, 7, 16),
        ),
        "impact": entry(
            replace(common, mode="impact_motion", episode_steps=3),
            "Attempt exchange with a 60 keV probe",
            si_sites=(4,),
        ),
    }


def _relative_beam_action(env, rng, policy):
    from .beam_experiment import BeamSetting

    atoms = np.flatnonzero(env.legal_action_mask())
    if env.mode in RATE_MODES:
        atoms = np.flatnonzero(env._info(False)["model_anchor_mask"])
    beam = env.config.relative_beam
    unit_s = env.config.probe.dwell_s_per_unit
    low, high = beam.dwell_bounds_s
    high = min(high, (env.config.exposure_budget - env.exposure) * unit_s)
    if not len(atoms) or high < low and not np.isclose(high, low, rtol=1e-13, atol=0):
        raise ValueError("No affordable legal relative-beam command")
    high = max(low, high)
    if policy == "random":
        dwell = rng.uniform(low, high)
        for atom in rng.permutation(atoms):
            offset = rng.uniform(-beam.max_offset_A, beam.max_offset_A, size=2)
            action = BeamSetting(offset, dwell).action(int(atom))
            if env.is_relative_beam_action_legal(action):
                return action
        order = rng.permutation(atoms)
    else:
        # Prefer a bonded carbon closest to an unoccupied Si target in graph hops.
        # Center on the current nucleus, including when the slab translates.
        silicon = np.flatnonzero((env.species == 14) & ~env.locked)
        occupied = set(env.structure.site[env.species == 14])
        goal = env.goals[0]
        targets = sorted((set(goal.si_sites or ()) | {s for s,z in goal.occupancy if z == 14}) - occupied)
        bonded = env.structure.graph[silicon].any(axis=0)

        def rank(atom):
            site = env.structure.site[atom]
            distance = min(env.graph_hops[site, targets]) if targets and site >= 0 else np.inf
            return (not (env.species[atom] == 6 and bonded[atom]), distance, int(atom))

        order = sorted(atoms, key=rank)
        dwell = np.clip(unit_s, low, high)
    for atom in order:
        action = BeamSetting((0., 0.), dwell).action(int(atom))
        if env.is_relative_beam_action_legal(action):
            return action
    raise ValueError("No legal beam focus found among the controller's candidates")


def controller(env, rng, policy="heuristic"):
    """Privileged diagnostic policies use public exact-state observations and legal masks."""
    if policy not in ("random", "heuristic"):
        raise ValueError("Use random or heuristic")
    if env.config.observation == "image":
        raise ValueError("These baselines require an exact-state observation")
    if env.config.relative_beam is not None:
        return _relative_beam_action(env, rng, policy)
    if env.mode == "unbiased_md":
        return 0
    if env.mode == "direct_force":
        if policy == "random":
            x = rng.uniform(-1, 1, 6)
            ids = np.flatnonzero(env.legal_action_mask())
            if not len(ids):
                raise ValueError("No unprotected atom")
            atom = rng.choice(ids)
            x[0] = 2 * (atom + 0.5) / len(env.species) - 1
            return x.astype(np.float32)
        goal = env.goals[0]
        points = goal.points(env.initial["unwrapped"])
        if points:
            atom, dest = points[0]
            delta = env.lattice.delta(dest - env.md["unwrapped"][atom])
        elif goal.buckling:
            atom, sign, height = goal.buckling[0]
            delta = np.array([0.0, 0.0, sign * max(0.7, height) - env.structure.height[atom]])
        elif goal.si_sites:
            ids = np.flatnonzero((env.species == 14) & ~env.locked)
            desired = [s for s in goal.si_sites if s not in env.structure.site[env.species == 14]]
            if not len(ids) or not desired:
                return controller(env, rng, "random")
            offsets = env.lattice.delta(
                env.lattice.positions[desired][None, :] - env.md["positions"][ids, None]
            )
            row, col = np.unravel_index(np.argmin(np.linalg.norm(offsets, axis=2)), offsets.shape[:2])
            atom, delta = int(ids[row]), offsets[row, col]
        else:
            return controller(env, rng, "random")
        if env.locked[atom]:
            return controller(env, rng, "random")
        force = 20 * delta - 240 * env.md["velocities"][atom]
        length = np.linalg.norm(force)
        return np.array(
            [
                2 * (atom + 0.5) / len(env.species) - 1,
                *(force / max(length, 1e-9)),
                2 * min(1, length / env.config.max_force) - 1,
                1,
            ],
            np.float32,
        )
    legal = np.argwhere(env.legal_action_mask())
    if not len(legal):
        return env.action_space.sample()
    if policy == "random":
        return legal[rng.integers(len(legal))]
    if env.mode == "impact_motion":
        goal = env.goals[0]
        targets = list(goal.si_sites or ()) + [s for s, z in goal.occupancy if z == 14]
        if not targets:
            return controller(env, rng, "random")
        target = next((s for s in targets if s not in env.structure.site[env.species == 14]), targets[0])
        atoms = np.flatnonzero(env.structure.site == target)
        atom = int(atoms[0]) if len(atoms) else 0
        options = legal[(legal[:, 0] == atom) & (legal[:, 1] == target)]
        return options[-1] if len(options) else legal[0]
    if not env.goals[0].si_sites:
        return controller(env, rng, "random")
    moves = legal[(legal[:, 2] == 0) & (legal[:, 3] == 0)]
    si = np.flatnonzero(env.species == 14)
    allowed = tuple(np.flatnonzero(~np.isin(env.lattice.ids, env.initial_sites[env.locked])))
    hops = env.lattice.graph(allowed)

    def score(move):
        sites = env.structure.site[si].copy()
        sites[si == move[0]] = move[1]
        cost = hops[np.ix_(sites, env.goals[0].si_sites)]
        i, j = linear_sum_assignment(cost)
        return cost[i, j].sum()

    action = moves[min(range(len(moves)), key=lambda i: score(moves[i]))].copy()
    # Use the middle dose for the stochastic table when affordable.
    if legal[:, 2].max() and env.mode == "fast" and env.config.rates.exchange[0] < 1:
        action[2] = 1
    return action
