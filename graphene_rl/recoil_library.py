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
