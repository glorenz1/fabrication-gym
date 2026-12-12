"""Render a saved report independently of Jupyter and the policy checkpoint."""
from html import escape
from importlib.resources import files
import json

import numpy as np

from atomfab_gym.environments.lattice import Lattice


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
    template = files("atomfab_gym.data").joinpath("report.html").read_text(encoding="utf-8")
    header, footer = template.split("{{DATA}}")
    return header.replace("{{NAME}}", escape(design["name"])) + data.replace("<", "\\u003c") + footer


def lattice_rgb(lattice, current, target, editable, sensitive):
    """Draw the periodic cell using the same site colors as the offline report."""
    xy, bonds = lattice_projection(lattice)
    extent = np.ptp(xy, axis=0)
    scale = min(18 / lattice.bond, 980 / extent.max())
    points = np.rint((xy - xy.min(axis=0)) * scale).astype(int) + 12
    width, height = points.max(axis=0) + 13
    frame = np.full((height, width, 3), 255, np.uint8)
    a, b = points[bonds.T]
    lines = np.rint(np.linspace(a, b, 20)).astype(int)
    frame[lines[..., 1], lines[..., 0]] = (198, 208, 208)
    colors = np.tile([135, 147, 154], (len(points), 1))
    colors[~editable] = (121, 71, 129)
    colors[sensitive] = (204, 134, 30)
    colors[current] = (16, 92, 116)
    radius = max(1, round(scale * lattice.bond * .27))
    y, x = np.ogrid[-8:9, -8:9]
    for sites, size, color in ((points[target], radius + 3, (28, 128, 82)),
                               (points[target], radius + 1, (255, 255, 255)),
                               (points, radius, colors[:, None])):
        dy, dx = np.where(x*x + y*y <= size*size)
        frame[sites[:, 1, None]+dy-8, sites[:, 0, None]+dx-8] = color
    return frame[::-1].copy()
