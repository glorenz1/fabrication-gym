"""Portable direct-control MD records. Forces are in eV/Å; velocities are in Å/fs."""

import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.io import write
from fabrication_gym.physics.atomic_motion import PBC
from .provenance import MOTION_KINDS, frame_dynamics


def save_control_episode(env, prefix):
    if not env.frames:
        raise ValueError("Enable recording before reset")
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    tr = env.transitions
    vectors = (
        "positions",
        "unwrapped",
        "velocities",
        "forces",
        "control_forces",
        "guiding_forces",
        "target_shift_A",
    )
    scalar = (
        "time_fs",
        "potential_eV",
        "kinetic_eV",
        "guiding_eV",
        "control_work_eV",
        "target_error_A",
        "bad_bonds",
        "buckling_A",
        "step_reward",
        "episode_reward",
        "steps",
        "phase",
        "event",
        "damage",
        "success",
    )
    arrays = {key: np.asarray([f[key] for f in env.frames]) for key in (*vectors, *scalar)}
    arrays["dynamics"] = [frame_dynamics(env.mode, f["phase"]) for f in env.frames]
    actions = [json.dumps(f["beam"]) for f in env.frames]
    metadata = dict(
        seed=env.episode_context.get("seed"),
        mode=env.mode,
        motion_kind=MOTION_KINDS[env.mode],
        policy=env.episode_context.get("policy"),
        control=asdict(env.config),
        initial_sign=tr.config.initial_buckling_sign,
        pair_atom_ids=env.pair.tolist(),
        initial_site_of_atom=env.original.tolist(),
        target=env.target.as_dict(),
        units=dict(position="Å", velocity="Å/fs", force="eV/Å", energy="eV", time="fs", mass="amu"),
        external_work="integral of applied F dot unwrapped dx. The bath exchanges energy during the pulse.",
    )
    np.savez_compressed(
        prefix.with_suffix(".npz"),
        **arrays,
        action=actions,
        species=tr.species,
        mass_u=tr.mass_u,
        pbc=PBC,
        ids=env.lattice.ids,
        box=env.lattice.box,
        metadata=json.dumps(metadata),
    )

    def snapshots():
        for f, action in zip(env.frames, actions):
            atoms = Atoms(
                numbers=tr.species, positions=f["positions"], cell=env.lattice.box, pbc=PBC, masses=tr.mass_u
            )
            for k in ("unwrapped", "velocities", "forces", "control_forces"):
                atoms.new_array(k, f[k].copy())
            atoms.new_array("id", env.lattice.ids.copy())
            atoms.info.update(
                {key: f[key] for key in scalar},
                action=action,
                mode=env.mode,
                motion_kind=MOTION_KINDS[env.mode],
                dynamics=frame_dynamics(env.mode, f["phase"]),
            )
            yield atoms

    write(prefix.with_suffix(".extxyz"), list(snapshots()), format="extxyz", write_results=False)
    return prefix
