"""Versioned, pickle-free, action-boundary archives with an optional sampled trajectory."""
from fabrication_gym.evaluation.provenance import HYBRID_MODES, RATE_MODES

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from fabrication_gym.physics.geometry import masses
from fabrication_gym.physics.units import FS
from fabrication_gym.physics.atomic_motion import AtomicMotion
from .goals import FabricationGoal
from .research_config import FabricationConfig
from fabrication_gym.evaluation.provenance import MOTION_KINDS, frame_dynamics
from .atomistic import AtomicFabricationEnv


FRAME_ARRAYS = (
    "positions",
    "unwrapped",
    "velocities",
    "forces",
    "guiding_forces",
    "control_forces",
    "displacement",
    "coordination",
    "site_of_atom",
    "time_fs",
    "potential_eV",
    "kinetic_eV",
    "guiding_eV",
    "external_work_eV",
    "impulse_work_eV",
)
SCHEMA = "atomic-fabrication-1"
COUNTERS = (
    "selected",
    "steps",
    "exposure",
    "damage",
    "synthetic_damage",
    "steps_md",
    "total_reward",
    "work",
    "impulse_work",
    "effort",
)


def _json(value):
    def convert(v):
        if isinstance(v, FabricationGoal):
            return asdict(v)
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)

    return json.dumps(value, default=convert, allow_nan=False)


def save_episode(env, path, *, compact_interface=None):
    if getattr(env, "last_observation", None) is None:
        raise ValueError("Reset the specimen before saving")
    meta = dict(
        schema=SCHEMA,
        checkpoint_version=2,
        mode=env.mode,
        motion_kind=MOTION_KINDS[env.mode],
        current_phase=env.md.get("phase"),
        engine_dynamics=env.engine.last_dynamics,
        energy_accounting_version=1,
        energy_transfers=env.energy_transfers,
        default_goals=env.default_goals,
        gym_seed=env.np_random_seed,
        config=asdict(env.config),
        render_mode=env.render_mode,
        goals=[asdict(g) for g in env.goals],
        commands=env.commands,
        done=env._done,
        initial_sites=env.initial_sites,
        initial_si=env.initial_si,
        maintained=env.maintained.tolist(),
        damaged=sorted(env.damaged),
        last_event=env.last_event,
        progress_anchor=env.progress_anchor,
        counters={k: getattr(env, k) for k in COUNTERS},
        rng=[
            r.bit_generator.state
            for r in (env.np_random, env.engine.rng, env.sensor_rng, env.action_space.np_random)
        ],
        units=dict(
            length="angstrom",
            velocity="angstrom/fs",
            force="eV/angstrom",
            energy="eV",
            time="fs",
            mass="amu",
        ),
        frames=[{k: v for k, v in f.items() if k not in FRAME_ARRAYS} for f in env.frames],
    )
    arrays = {k: np.stack([f[k] for f in env.frames]) for k in FRAME_ARRAYS} if env.frames else {}
    if env.mode == "beam_surrogate":
        meta.update(surrogate_beam_keV=env.beam_keV, surrogate_model_version=env.beam_model.version)
    if env.mode == "experimental_stem":
        meta.update(stem_model_digest=env.stem_model.digest, stem_beam_keV=env.beam_keV)
    if env.mode == "putting_dune":
        from fabrication_gym.simulation.putting_dune_adapter import REVISION
        meta.update(dune_revision=REVISION, dune_beam_keV=env.beam_keV)
    if env.mode in HYBRID_MODES:
        meta["terminal_damage_product"] = env.terminal_damage_product
    if env.mode in RATE_MODES:
        meta.update(literature_beam_keV=env.beam_keV,modeled_knock_on=env.modeled_knock_on)
    if compact_interface is not None:
        meta["compact_interface"] = compact_interface
    if env.config.relative_beam is not None:
        meta["relative_action_rng"] = {k: space.np_random.bit_generator.state
                                       for k, space in env.action_space.spaces.items()}
    arrays.update({"initial_" + k: v for k, v in env.initial.items()})
    arrays.update({"current_" + k: v for k, v in env.engine.snapshot().items()})
    arrays.update({"obs_" + k: v for k, v in env.last_observation.items()})
    arrays.update(
        env.engine.checkpoint_arrays(),
        metadata=_json(meta),
        history=env.history,
        last_intact_graph=env.last_intact_graph,
        atom_id=env.lattice.ids,
        species=env.species,
        mass_u=env.mass,
        box=env.lattice.box,
        pbc=env.lattice.pbc,
    )
    if hasattr(path, "write"):
        np.savez_compressed(path, **arrays)
        return
    destination = Path(path)
    if destination.suffix != ".npz":
        destination = Path(str(destination) + ".npz")
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            np.savez_compressed(tmp, **arrays)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp_path, destination)
    finally:
        tmp_path.unlink(missing_ok=True)


def read_episode(path):
    """Return metadata and named arrays in persistent atom-ID order."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta.get("schema") != SCHEMA:
            raise ValueError("Unknown atomic fabrication archive")
        arrays = {k: data[k] for k in data.files if k != "metadata"}
    base = {"species", "mass_u", "box", "pbc", "atom_id", "history"}
    for prefix in ("initial_", "current_"):
        base.update(
            prefix + k
            for k in (
                "positions",
                "unwrapped",
                "velocities",
                "forces",
                "guiding_forces",
                "potential_eV",
                "kinetic_eV",
                "guiding_eV",
                "time_fs",
            )
        )
    if (
        not base <= arrays.keys()
        or not {"frames", "goals", "config", "counters", "rng", "commands"} <= meta.keys()
    ):
        raise ValueError("Incomplete episode archive")
    n = len(arrays["species"])
    if not np.array_equal(arrays["atom_id"], np.arange(n)) or not all(
        np.isfinite(v).all() for v in arrays.values()
    ):
        raise ValueError("Invalid atomic IDs or nonfinite archive data")
    version = meta.get("checkpoint_version", 1)
    if version not in (1, 2):
        raise ValueError("Unsupported checkpoint version")
    if version == 2 and not {"native_momentum", "native_force", "neighbor_leaves"} <= arrays.keys():
        raise ValueError("Incomplete exact checkpoint")
    if (
        version == 2
        and not {"mode", "motion_kind", "engine_dynamics", "default_goals", "gym_seed"} <= meta.keys()
    ):
        raise ValueError("Missing checkpoint provenance or reset state")
    counters = meta["counters"]
    if (
        set(counters) != set(COUNTERS)
        or len(meta["rng"]) != 4
        or not all(np.isfinite(counters[k]) for k in COUNTERS)
        or counters["steps"] != len(meta["commands"])
        or arrays["history"].shape != (meta["config"]["history_length"], 9)
    ):
        raise ValueError("Inconsistent checkpoint counters, history or random streams")
    mode = meta["config"]["mode"]
    if "energy_accounting_version" in meta:
        if meta["energy_accounting_version"] != 1 or "energy_transfers" not in meta:
            raise ValueError("Unsupported or incomplete energy accounting")
        transfers = meta["energy_transfers"]
        if transfers is not None and (
            mode in ("fast","beam_surrogate","experimental_stem","putting_dune")
            or set(transfers) != {"guide_protocol_eV", "bath_heat_eV", "direct_work_eV"}
            or not all(np.isfinite(v) for v in transfers.values())
        ):
            raise ValueError("Invalid cumulative energy transfers")
    if (
        mode not in MOTION_KINDS
        or meta.get("mode", mode) != mode
        or meta.get("motion_kind", MOTION_KINDS[mode]) != MOTION_KINDS[mode]
    ):
        raise ValueError("Inconsistent dynamics provenance")
    box, pbc = arrays["box"], arrays["pbc"]
    if (
        n < 1
        or arrays["species"].shape != (n,)
        or not np.array_equal(masses(arrays["species"]), arrays["mass_u"])
        or box.shape != (3,)
        or np.any(box <= 0)
        or pbc.shape != (3,)
        or pbc.dtype != bool
    ):
        raise ValueError("Invalid cell, species or mass in checkpoint")
    for prefix in ("initial_", "current_"):
        for key in ("positions", "unwrapped", "velocities", "forces", "guiding_forces"):
            if arrays[prefix + key].shape != (n, 3):
                raise ValueError(f"Invalid {prefix}{key} shape")
        wrapped = np.where(pbc, arrays[prefix + "unwrapped"] % box, arrays[prefix + "unwrapped"])
        if not np.array_equal(wrapped, arrays[prefix + "positions"]):
            raise ValueError("Wrapped checkpoint coordinates disagree with continuous positions")
        kinetic = 0.5 * np.sum((arrays[prefix + "velocities"] * FS) ** 2 * arrays["mass_u"][:, None])
        if not np.isclose(kinetic, arrays[prefix + "kinetic_eV"], rtol=1e-12, atol=1e-12):
            raise ValueError("Checkpoint velocities disagree with kinetic energy")
    count = len(meta["frames"])
    if count:
        if not set(FRAME_ARRAYS) <= arrays.keys():
            raise ValueError("Incomplete sampled trajectory")
        for k in FRAME_ARRAYS:
            shape = (
                (count, n, 3)
                if k in FRAME_ARRAYS[:7]
                else (count, n)
                if k in ("coordination", "site_of_atom")
                else (count,)
            )
            if arrays[k].shape != shape:
                raise ValueError(f"Invalid {k} trajectory shape")
        if np.any(np.diff(arrays["time_fs"]) < 0):
            raise ValueError("Trajectory time moved backward")
        if np.any((arrays["site_of_atom"] < -1) | (arrays["site_of_atom"] >= n)):
            raise ValueError("Invalid trajectory site assignment")
        if not np.allclose(
            arrays["displacement"], arrays["unwrapped"] - arrays["initial_unwrapped"], rtol=0, atol=1e-12
        ):
            raise ValueError("Trajectory displacement disagrees with coordinates")
        if not np.array_equal(
            arrays["positions"], np.where(pbc, arrays["unwrapped"] % box, arrays["unwrapped"])
        ):
            raise ValueError("Inconsistent periodic images in trajectory")
        kinetic = 0.5 * np.sum(
            (arrays["velocities"] * FS) ** 2 * arrays["mass_u"][None, :, None], axis=(1, 2)
        )
        if not np.allclose(kinetic, arrays["kinetic_eV"], rtol=1e-12, atol=1e-12):
            raise ValueError("Trajectory velocities disagree with kinetic energy")
        if (
            not np.array_equal(arrays["unwrapped"][-1], arrays["current_unwrapped"])
            or arrays["time_fs"][-1] != arrays["current_time_fs"]
        ):
            raise ValueError("Final trajectory frame differs from checkpoint")
        for frame in meta["frames"]:
            expected = frame_dynamics(mode, frame["phase"])
            if version == 1:
                frame.setdefault("dynamics", expected)
            if frame.get("dynamics") != expected:
                raise ValueError("Inconsistent frame dynamics labels")
    return meta, arrays


def resume_episode(path):
    meta, a = read_episode(path)
    cfg = FabricationConfig.from_dict({"site_registration": "laboratory", **meta["config"]})
    env = AtomicFabricationEnv(
        replace(cfg, specimen=replace(cfg.specimen, relax=False)),
        [FabricationGoal.from_dict(g) for g in meta["goals"]],
        render_mode=meta["render_mode"],
    )
    if env.mode == "beam_surrogate" and meta.get("surrogate_model_version") != env.beam_model.version:
        raise ValueError("Checkpoint requires a matching beam-response model version")
    if env.mode == "putting_dune":
        from fabrication_gym.simulation.putting_dune_adapter import REVISION
        if meta.get("dune_revision") != REVISION:
            raise ValueError("Putting Dune version mismatch")
    if env.mode == "experimental_stem" and meta.get("stem_model_digest") != env.stem_model.digest:
        raise ValueError("STEM checkpoint requires the same calibration artifact")
    env.reset(
        seed=0,
        options=dict(
            coordinates=a["initial_unwrapped"],
            velocities=a["initial_velocities"],
            si_sites=meta["initial_si"],
            reference_sites=meta["initial_sites"],
            **({"beam_keV":meta["literature_beam_keV"]} if env.mode in RATE_MODES else {}),
            **({"beam_keV":meta["dune_beam_keV"]} if env.mode=="putting_dune" else {}),
            **({"beam_keV":meta["stem_beam_keV"]} if env.mode=="experimental_stem" else {}),
            **({"beam_keV":meta["surrogate_beam_keV"]} if meta.get("surrogate_beam_keV") is not None else {}),
        ),
    )
    if not (
        np.array_equal(env.species, a["species"])
        and np.array_equal(env.mass, a["mass_u"])
        and np.array_equal(env.lattice.box, a["box"])
        and np.array_equal(env.lattice.pbc, a["pbc"])
    ):
        raise ValueError("Archive does not match the configured cell or species")
    env.config = cfg
    env.engine = AtomicMotion(
        a["current_unwrapped"],
        env.species,
        env.lattice.box,
        env.engine.config,
        velocities=a["current_velocities"],
    )
    env.engine.time_fs = float(a["current_time_fs"])
    env.engine.bias = float(a["current_guiding_eV"])
    env.engine.bias_force = a["current_guiding_forces"]
    if meta.get("checkpoint_version", 1) == 2:
        frame = {k.removeprefix("current_"): v for k, v in a.items() if k.startswith("current_")}
        env.engine.restore_checkpoint(a, frame)
        env.engine.last_dynamics = meta["engine_dynamics"]
        env.initial = {
            k.removeprefix("initial_"): v.copy() if v.ndim else v.item()
            for k, v in a.items()
            if k.startswith("initial_")
        }
        env.default_goals = meta["default_goals"]
        env._np_random_seed = meta["gym_seed"]
    env.md = env.engine.snapshot()
    if meta.get("current_phase") is not None:
        env.md["phase"] = meta["current_phase"]
    env.structure = env._structure_at(env.md["unwrapped"], env.reference_graph)
    env.metrics = env._metrics(env.structure, env.md)
    for r, state in zip(
        (env.np_random, env.engine.rng, env.sensor_rng, env.action_space.np_random), meta["rng"]
    ):
        r.bit_generator.state = state
    for k, state in meta.get("relative_action_rng", {}).items():
        env.action_space[k].np_random.bit_generator.state = state
    env.modeled_knock_on=meta.get("modeled_knock_on",0)
    if env.mode in HYBRID_MODES:
        env.terminal_damage_product = meta.get("terminal_damage_product")
        if env.modeled_knock_on:
            from fabrication_gym.simulation.hybrid_products import validate_saved_product
            validate_saved_product(env, env.terminal_damage_product)
    for k, v in meta["counters"].items():
        setattr(env, k, v)
    # Historical archives did not measure bath heat. Propagate that missing
    # history rather than assigning zero to the unmeasured part of the episode.
    env.progress_anchor = meta.get("progress_anchor", env.progress_anchor)
    env.energy_transfers = meta.get("energy_transfers")
    env.maintained = np.asarray(meta["maintained"], bool)
    if "last_intact_graph" in a:
        graph = a["last_intact_graph"]
        if (graph.shape != env.reference_graph.shape or graph.dtype != bool or
                not np.array_equal(graph, graph.T) or np.any(np.diag(graph))):
            raise ValueError("Invalid archived last-intact bond graph")
        env.last_intact_graph = graph
    elif env.structure.intact:
        env.last_intact_graph = env.structure.graph
    else:
        for i in reversed(range(len(meta["frames"]))):
            if "terminated" in meta["frames"][i]:
                endpoint = env._structure_at(a["unwrapped"][i])
                if endpoint.intact and not endpoint.collision:
                    env.last_intact_graph = endpoint.graph
                    break
    env.damaged = env._damaged_atoms()
    env.frames = [dict(**f, **{k: a[k][i] for k in FRAME_ARRAYS}) for i, f in enumerate(meta["frames"])]
    env._done, env.last_event, env.commands, env.history = (
        meta["done"],
        meta["last_event"],
        meta["commands"],
        a["history"],
    )
    env.last_observation = {k[4:]: v for k, v in a.items() if k.startswith("obs_")}
    if not env.observation_space.contains(env.last_observation):
        raise ValueError("Checkpoint observation violates the configured Gym space")
    if env.frames and env.energy_transfers is not None:
        logged = env.frames[-1].get("energy_balance", {})
        expected = env.energy_balance()
        if (
            logged.keys() != expected.keys()
            or logged.get("scope") != expected["scope"]
            or any(
                not np.isclose(logged[k], v, rtol=1e-12, atol=1e-12)
                for k, v in expected.items()
                if k != "scope"
            )
        ):
            raise ValueError("Endpoint energy balance disagrees with checkpoint")
    return env


def write_extxyz(env, path):
    """Write ASE-readable visualization frames. NPZ retains exact restart state."""
    from ase import Atoms
    from ase.io.extxyz import write_xyz

    if not env.frames:
        raise ValueError("Trajectory recording must be enabled")

    def images():
        for f in env.frames:
            atoms = Atoms(
                numbers=env.species,
                positions=f["positions"],
                cell=env.lattice.box,
                pbc=env.lattice.pbc,
                masses=env.mass,
            )
            atoms.new_array("atom_id", env.lattice.ids.copy())
            for key in FRAME_ARRAYS[1:9]:
                atoms.new_array(key, f[key].copy())
            atoms.info.update({key: f[key] for key in FRAME_ARRAYS[9:]})
            atoms.info.update(f.get("energy_balance", {}))
            atoms.info.update(
                mode=env.mode,
                motion_kind=MOTION_KINDS[env.mode],
                dynamics=frame_dynamics(env.mode, f["phase"]),
                phase=f["phase"],
                event=f["event"],
                step=f["action"],
                success=f["success"],
                command=_json(f["command"]),
                reward=f["reward"],
                velocity_unit="Angstrom/fs",
                force_unit="eV/Angstrom",
            )
            yield atoms

    with open(path, "w") as file:
        for atoms in images():
            write_xyz(file, atoms, write_results=False)
