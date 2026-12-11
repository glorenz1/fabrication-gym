"""Render a saved showcase independently of Jupyter and the policy checkpoint."""
from html import escape
from importlib.resources import files
import json

import numpy as np

from fabrication_gym.environments.lattice import Lattice


def lattice_projection(lattice):
    """Planar coordinates and bonds visible within one periodic cell."""
    xy = lattice.positions[:, :2]
    edges = lattice.edges
    visible = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1) < 1.01*lattice.bond
    return xy, edges[visible]


def report_html(report):
    design = report["declaration"]["structure"]
    xy, bonds = lattice_projection(Lattice(design["nx"], design["ny"]))
    geometry = dict(xy=xy.round(6).tolist(), bonds=bonds.tolist())
    # JavaScript Numbers cannot represent every NumPy-generated 64-bit seed.
    browser_report = dict(report, evaluation_seed=str(report["evaluation_seed"]), runs={
        name: [dict(row, episode_seed=str(row["episode_seed"])) for row in rows]
        for name, rows in report["runs"].items()
    })
    data = json.dumps(dict(report=browser_report, geometry=geometry), separators=(",", ":"), allow_nan=False)
    template = files("fabrication_gym.data").joinpath("showcase.html").read_text(encoding="utf-8")
    header, footer = template.split("{{DATA}}")
    return header.replace("{{NAME}}", escape(design["name"])) + data.replace("<", "\\u003c") + footer
