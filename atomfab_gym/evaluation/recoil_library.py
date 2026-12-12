"""Read immutable archived mechanism references independently of a live environment."""
import hashlib
import json
from pathlib import Path
import numpy as np


def search(index, *, backend=None, outcome=None, preparation=None):
    entries=json.loads(Path(index).read_text())["recordings"]
    return [row for row in entries if (backend is None or row["backend"]==backend)
            and (outcome is None or row["verified_outcome"]==outcome)
            and (preparation is None or row["preparation"]==preparation)]


def recording(index, name, *, initial=None):
    """Return one complete archived primary recording. An optional exact match checks initial data."""
    row=next((r for r in search(index) if r["key"]==name),None)
    if row is None:
        raise KeyError(name)
    path=Path(index).resolve().parent / row["source"]
    with path.open("rb") as f:
        if hashlib.sha256(f.read()).hexdigest()!=row["sha256"]:
            raise ValueError("Archived trajectory checksum mismatch")
    with np.load(path,allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    if initial is not None:
        for key in ("unwrapped","velocities","species","atom_ids","box","pbc"):
            expected=arrays[key][0] if key in ("unwrapped","velocities") else arrays[key]
            if key not in initial or not np.array_equal(expected,initial[key]):
                raise ValueError("Incompatible recoil preparation: "+key)
    return row,arrays


def reference_recoil(potential="gfn1-xtb", *, control=False):
    """Build the 48-atom selected-collision diagnostic as (config, goal, action).

    The archived positions and velocities precede the impulse. Directions in
    controlled recoil mode are nuclear recoil vectors, not incident beam axes.
    Use control=True to integrate the same microstate with zero impulse.
    The integration time for this recording is 144 fs followed by a 16 fs hold.
    """
    from importlib.resources import files
    from atomfab_gym.environments.research import FabricationConfig, FabricationGoal, Specimen
    from atomfab_gym.physics.atomic_motion import MotionConfig

    if potential == "gfn1-xtb":
        from atomfab_gym.physics.tight_binding import enable_tight_binding
        enable_tight_binding()
    source = files("atomfab_gym.data").joinpath("selected_recoil_48.json")
    record = json.loads(source.read_text(encoding="utf-8"))
    carbon = record["carbon_id"]
    dv = np.array(record["delta_v_A_fs"])
    spec = Specimen(nx=4, ny=3, si_sites=(record["species"].index(14),),
                    vacuum_A=record["box_A"][2], relax=False,
                    coordinates=tuple(map(tuple, record["coordinates_A"])),
                    velocities=tuple(map(tuple, record["velocities_A_fs"])))
    motion = MotionConfig(potential=potential, pbc=tuple(record["pbc"]), dt_fs=1.,
                          impact_steps=144, hold_steps=16, stride=2, temperature_K=300.,
                          directions=(tuple(dv / np.linalg.norm(dv)),),
                          recoil_eV=0. if control else record["impulse_only_energy_eV"])
    config = FabricationConfig(mode="impact_motion", specimen=spec, motion=motion,
                               episode_steps=1, record=True)
    # Atom and aim indices coincide in this particular initial state.
    return config, FabricationGoal(si_sites=(carbon,)), np.array([carbon, carbon, 0, 0])
