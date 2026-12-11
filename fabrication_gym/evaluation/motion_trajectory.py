"""Export complete aligned MD records, including invalid endpoints, in stable atom order."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write
from fabrication_gym.physics.atomic_motion import PBC
from .provenance import MOTION_KINDS, frame_dynamics

ARRAYS = (
    "positions",
    "unwrapped",
    "velocities",
    "forces",
    "guiding_forces",
    "site_of_atom",
    "potential_eV",
    "kinetic_eV",
    "guiding_eV",
    "time_fs",
    "phase",
    "event",
    "validation",
    "accepted_endpoint",
    "steps",
    "reward",
    "episode_reward",
    "distance",
    "damage",
    "exposure",
    "success",
)


def save_motion_episode(env, prefix):
    if env.mode == "continuous_control":
        from .control_trajectory import save_control_episode

        return save_control_episode(env, prefix)
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    tr = env.transitions
    if not env.frames:
        raise ValueError("Enable trajectory recording before reset")
    arrays = {key: np.asarray([f[key] for f in env.frames]) for key in ARRAYS}
    dynamics = [frame_dynamics(env.mode, f["phase"], impulse=f.get("impulse", False)) for f in env.frames]
    beams = [json.dumps(f["beam"]) for f in env.frames]
    np.savez_compressed(
        prefix.with_suffix(".npz"),
        **arrays,
        beam=beams,
        species=tr.species,
        mass_u=tr.mass_u,
        ids=env.lattice.ids,
        box=env.lattice.box,
        pbc=PBC,
        target=json.dumps(env.target.as_dict(), default=int),
        config=json.dumps(asdict(tr.config)),
        seed=json.dumps(env.episode_context.get("seed")),
        mode=env.mode,
        motion_kind=MOTION_KINDS[env.mode],
        dynamics=dynamics,
    )

    def frames():
        for f, beam, kind in zip(env.frames, beams, dynamics, strict=True):
            atoms = Atoms(
                numbers=tr.species, positions=f["positions"], cell=env.lattice.box, pbc=PBC, masses=tr.mass_u
            )
            for key in ("unwrapped", "velocities", "forces", "guiding_forces", "site_of_atom"):
                atoms.new_array(key, f[key].copy())
            atoms.new_array("id", env.lattice.ids.copy())
            atoms.info.update({key: f[key] for key in ARRAYS[6:]})
            atoms.info.update(
                mode=env.mode,
                motion_kind=MOTION_KINDS[env.mode],
                dynamics=kind,
                beam=beam,
                velocity_unit="Angstrom/fs",
                force_unit="eV/Angstrom",
            )
            yield atoms

    write(prefix.with_suffix(".extxyz"), list(frames()), format="extxyz", write_results=False)
    if not np.any(tr.engine.bias_force) and tr.engine.bias == 0:
        tr.engine.save(prefix.with_suffix(".restart.npz"), mode=env.mode)
    return prefix
