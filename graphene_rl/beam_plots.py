"""Notebook figures for measured single-exposure outcomes (optional Matplotlib dependency)."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle


def geometry(env, pair, offset_A, *, anchor_id=None):
    """Plot the reset slab and commanded focus in the image centered on the pair's carbon."""
    si, c = pair
    x = env.lattice.delta(env.initial["positions"] - env.initial["positions"][c])
    anchor = c if anchor_id is None else anchor_id
    focus = env.lattice.delta(x[anchor] + np.r_[offset_A, 0.])[:2]
    fig, ax = plt.subplots(figsize=(6, 4.4), layout="constrained")
    a, b = np.where(np.triu(env.structure.graph, 1))
    inside = np.all(np.isclose(env.lattice.delta(x[b]-x[a]), x[b]-x[a]), axis=1)
    ax.add_collection(LineCollection(np.stack((x[a[inside], :2], x[b[inside], :2]), axis=1),
                                     colors="0.76", linewidths=1, zorder=1))
    for z, label, color in ((6, "C", "0.42"), (14, "Si", "#247ab4")):
        sites = x[env.species == z]
        ax.scatter(sites[:, 0], sites[:, 1], s=36, color=color, label=label)
    ax.plot(*x[[si, c], :2].T, color="black", linewidth=1.6, label="Scan bond")
    if anchor not in pair:
        ax.scatter(*x[anchor, :2], s=85, facecolors="none", edgecolors="crimson", label="Beam anchor")
    for atom in dict.fromkeys((*pair, anchor)):
        ax.annotate(str(atom), x[atom, :2], xytext=(4, 5), textcoords="offset points")
    ax.scatter(*focus, marker="+", s=90, color="crimson", label="Focus (+z)")
    ax.add_patch(Circle(focus, env.config.probe.fwhm_A/2, fill=False, color="crimson",
                        linestyle="--", label="Probe FWHM at waist"))
    ax.set(xlabel="x relative to C (Å)", ylabel="y relative to C (Å)", aspect="equal", title="Initial specimen and beam focus")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    return fig


def alignment_curve(points, distances):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharex=True, sharey=True, layout="constrained")
    extent = np.min(distances), np.max(distances)
    margin = max((extent[1] - extent[0]) * .06, .05)
    for ax, key, title in zip(axes, ("exchange", "damage"), ("Verified pair exchange", "Persistent damage")):
        rates = [p[key] for p in points]
        y = np.asarray([r["probability"] for r in rates], dtype=float)
        bounds = np.asarray([r["wilson95"] for r in rates], dtype=float)
        ax.plot(distances, y, "o-", color="#216889")
        ax.vlines(distances, bounds[:, 0], bounds[:, 1], color="#216889", lw=2)
        ax.set(title=title, xlabel="Distance along Si → C (Å)", ylim=(-.05, 1.08),
               xlim=(extent[0]-margin, extent[1]+margin))
        for x, r in zip(distances, rates):
            if not r["classified"]:
                ax.text(x, .5, "n/a", ha="center")
    axes[0].set_ylabel("Probability per classifiable dwell")
    return fig


def alignment_map(points, xs, ys):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, key, title in zip(axes, ("exchange", "damage"), ("Verified pair exchange", "Persistent damage")):
        # One rectangular cell per measured focus. No interpolation between trials.
        lookup = {tuple(p["setting"]["offset_A"]): p[key] for p in points}
        rows = [[lookup[x, y] for x in xs] for y in ys]
        z = np.array([[r["probability"] for r in row] for row in rows], dtype=float)
        mesh = ax.pcolormesh(xs, ys, z, shading="nearest", vmin=0, vmax=1, cmap="Blues", edgecolors="0.8")
        for y, row in zip(ys, rows):
            for x, r in zip(xs, row):
                ax.text(x, y, f"{r['events']}/{r['classified']}" if r["classified"] else "n/a",
                        ha="center", va="center", color="white" if (r["probability"] or 0) > .55 else "black")
        ax.set(xlabel="x offset from C (Å)", title=title, aspect="equal")
    axes[0].set_ylabel("y offset from C (Å)")
    fig.colorbar(mesh, ax=axes, shrink=.8, label="Probability per classifiable dwell")
    return fig


def recoil_distribution(points):
    fig, ax = plt.subplots(figsize=(6.5, 3), layout="constrained")
    energies = [hit["energy_eV"] for point in points for trial in point["trials"] for hit in trial["recoils"]]
    if energies:
        ax.hist(energies, bins="auto", color="#377b9d", edgecolor="white")
    else:
        ax.text(.5, .5, "No sampled recoils", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Nuclear kinetic-energy change per collision (eV)", ylabel="Recorded collisions",
           title=f"Si–C line scan · {len(energies)} sampled recoils")
    return fig
