"""Display custom fabrication designs and evaluator results in an optional Jupyter session."""
from html import escape
from pathlib import Path

from IPython.display import HTML, display
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection

from .report_html import lattice_projection


def plot_configurations(lattice, design, initial):
    """Show the target and a reset side by side, in the same site coordinates."""
    xy, edges = lattice_projection(lattice)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, sites, title in zip(axes, (design.target, initial), ("Target", "Randomized start")):
        ax.add_collection(LineCollection(xy[edges], colors="#c3cbd0", linewidths=0.75))
        ax.scatter(*xy.T, s=5, color="#8c989d", label="Lattice site")
        ax.scatter(*xy[list(sites)].T, s=26, color="#095b76", label="Silicon", zorder=3)
        for layer, marker, color, label in ((design.protected, "s", "#775090", "Protected"),
                                             (design.sensitive, "D", "#bb660c", "Sensitive")):
            ax.scatter(*xy[list(layer)].T, s=38, marker=marker, facecolors="none",
                       edgecolors=color, label=label)
        ax.set(title=title, aspect="equal")
        ax.axis("off")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=2)
    plt.show()


def display_comparison(summaries):
    """Format the evaluator's existing summaries, including undefined efficiencies."""
    columns = "".join(f"<th>{escape(name)}</th>" for name in summaries)
    rows = []
    for label, key, scale in (
        ("Valid trials", "valid_episodes", 1),
        ("Distinct starting configurations", "distinct_starts", 1),
        ("Exact completion (%)", "completion_rate", 100),
        ("Damage-free completion (%)", "damage_free_completion_rate", 100),
        ("Target sites occupied (%)", "accuracy_pct", 1),
        ("Initial matching distance (hops)", "initial_distance", 1),
        ("Final matching distance (hops)", "final_distance", 1),
        ("Synthetic damage events", "damage_events", 1),
        ("Trials with damage (%)", "damage_rate", 100),
        ("Beam exposure (units)", "exposure", 1),
        ("Beam actions", "actions", 1),
        ("Completed builds (hops/action)", "distance_per_action", 1),
        ("Completed builds (hops/exposure unit)", "distance_per_exposure", 1),
        ("Agent inference (ms)", "inference_s", 1000),
        ("Simulator (ms)", "simulator_s", 1000),
        ("Total computation (ms)", "episode_s", 1000),
    ):
        if any(key not in summary for summary in summaries.values()):
            continue  # Older reports omit the coverage and damage-rate fields.
        cells = []
        for summary in summaries.values():
            value = summary[key]
            if key == "valid_episodes":
                formatted = f"{value}/{summary['episodes']}"
            elif value is None:
                formatted = "—"
            elif isinstance(value, dict):
                formatted = ("—" if value["mean"] is None else
                             f"{scale * value['mean']:.3g} ± {scale * value['std']:.3g}")
            else:
                formatted = f"{scale * value:.3g}"
            cells.append(f"<td>{formatted}</td>")
        rows.append(f"<tr><th>{label}</th>{''.join(cells)}</tr>")
    display(HTML(f"<table><thead><tr><th>Metric</th>{columns}</tr></thead>"
                 f"<tbody>{''.join(rows)}</tbody></table>"))


def display_replay(viewer, title):
    """Embed the complete offline report, so playback needs no local file server."""
    page = Path(viewer).read_text(encoding="utf-8")
    display(HTML(f'<iframe title="{escape(title, quote=True)}" width="100%" height="820" '
                 f'style="border:0" srcdoc="{escape(page, quote=True)}"></iframe>'))
