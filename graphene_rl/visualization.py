"""Top view of the periodic cell in site order, suitable for Gym and Jupyter."""
from .provenance import HYBRID_MODES, RATE_MODES
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def render_frame(env):
    fig = Figure(figsize=(6.2, 4.5), dpi=100, layout="constrained")
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    xy = env.positions[:, :2]
    carbon = env.species == 6
    ax.scatter(*xy[carbon].T, color="gray", s=16, label="Carbon")
    ax.scatter(*xy[env.si_site], color="tab:blue", s=55, label="Silicon")
    ax.scatter(*env.site_xy[env.target_site], facecolors="none", edgecolors="green", s=180,
               linewidth=2.2, label="Target")
    if env.selected_site is not None:
        site, = np.flatnonzero(env.atom_at_site == env.selected_carbon_atom)
        ax.scatter(*xy[site], color="red", s=30, label="Selected carbon")
        ax.scatter(*env.site_xy[env.selected_site], marker="s", facecolors="none", edgecolors="red",
                   s=94, linewidth=1.8, label="Irradiated site")
    box = env.initial.box
    ax.set(xlim=(0, box[0]), ylim=(0, box[1]), aspect="equal", xlabel="x (Å)", ylabel="y (Å)",
           title=f"Action {env.steps}    ·    {env.distance} hops to target")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8, frameon=False)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def structure_episode_figure(env):
    """Animate discrete action endpoints with the same frame index on all diagnostics."""
    import plotly.graph_objects as go
    from .trajectory import _playback
    from .training_transitions import LABELS

    if not env.frames:
        raise ValueError("Record an episode before rendering")
    if getattr(env,"is_motion",False):
        return motion_figure(env,env.record_forces)
    lattice = env.lattice
    targets = env.target.positions(lattice)
    silicon = env.transitions.species == 14
    def points(x, **kwargs):
        return go.Scatter3d(x=x[:,0], y=x[:,1], z=x[:,2], **kwargs)
    def markers(x, name, color, size, **kw):
        return points(x, mode="markers", name=name, marker=dict(color=color, size=size, **kw))
    def segments(start, end):
        vertices = np.full((len(start), 3, 3), np.nan)
        vertices[:,0], vertices[:,1] = start, end
        return vertices.reshape(-1,3)

    metrics = [("reward","Step reward"), ("distance","Matching distance (hops)"), ("exposure","Exposure (units)"),
               ("damage","Damage events"), ("success","Complete (0/1)")]
    traces = []
    labels = []
    for k, frame in enumerate(env.frames):
        pos = frame["positions"]
        by_site = np.argsort(frame["site_of_atom"])
        ends = pos[by_site[lattice.edges]]
        visible = np.all(np.abs(ends[:,1,:2]-ends[:,0,:2]) < lattice.box[:2]/2, axis=1)
        bonds = segments(ends[visible,0], ends[visible,1])
        aim = frame["selected"]
        selected = lattice.positions[[aim]] if aim is not None else pos[:0]
        data = [
            points(bonds, mode="lines", line=dict(color="#a2aab7",width=3), name="Bonds", hoverinfo="skip"),
            markers(pos[~silicon], "Carbon", "#646e7e", 4),
            markers(pos[silicon], "Current Si", "#1664b0", 7),
            markers(targets, "Target Si", "#159354", 12, opacity=.32),
            markers(selected, "Selected beam site", "#d73a35", 8, symbol="cross"),
        ]
        if frame["forces"] is not None:
            vectors = .03*frame["forces"]
            tips = pos + vectors
            arrows = segments(pos, tips)
            data.append(points(arrows, mode="lines", name="Force (0.03 Å per eV/Å)", line=dict(color="#9c59a0",width=3)))
            data.append(go.Cone(x=tips[:,0], y=tips[:,1], z=tips[:,2],
                                u=vectors[:,0], v=vectors[:,1], w=vectors[:,2],
                                anchor="tip", sizemode="absolute", sizeref=.15, showscale=False, showlegend=False,
                                colorscale=[[0,"#9c59a0"],[1,"#9c59a0"]], hoverinfo="skip"))
        if env.target.sensitive:
            data.append(markers(lattice.positions[list(env.target.sensitive)], "Sensitive sites", "#ba741f", 5, symbol="diamond-open"))
        protected = ~env.editable
        if protected.any():
            data.append(markers(lattice.positions[protected], "Protected sites", "#704c89", 6, symbol="square-open"))
        if env.synthetic:
            actual = frame.get("actual_site")
            landed = lattice.positions[[actual]] if actual is not None and actual != aim else pos[:0]
            data.append(markers(landed, "Unintended exchange site", "#d9710a", 9, symbol="diamond-open"))
        endpoints = [f for f in env.frames[:k+1] if f.get("accepted_endpoint", True)]
        for key, name in metrics:
            data.append(go.Scatter(x=[f["steps"] for f in endpoints], y=[float(f[key]) for f in endpoints],
                                   mode="lines+markers", name=name, line=dict(shape="hv"), xaxis="x", yaxis="y"))
        traces.append(data)
        status = "complete" if frame["success"] else frame["event"]
        phase = frame.get("phase",status)
        if phase == "prescribed swap":
            phase = "Previously prescribed lattice exchange"
        time_fs = frame.get("md_time_fs")
        elapsed = "" if time_fs is None else f" · {time_fs:g} fs"
        labels.append(f"Action {frame['steps']} · {phase}{elapsed}" + (" · complete" if frame["success"] else ""))
    values = [float(f[key]) for f in env.frames for key,_ in metrics]
    figure = _playback(traces, labels, np.vstack([lattice.positions, targets]), 
                       f"{env.mode} · {env.target.pattern} · {LABELS[env.mode]}", "Frame  ")
    figure.update_layout(scene_domain=dict(x=[0,.55], y=[.1,.93]), scene_uirevision="camera",
                         xaxis=dict(domain=[.64,.99],title="Action", range=[-.2,max(1,env.steps)+.25],dtick=max(1,env.steps//12)),
                         yaxis=dict(domain=[.19,.83],title="Recorded value",range=[min(0,min(values))-.5,max(1,max(values))+.5]),
                         legend=dict(orientation="h",y=1.03,font=dict(size=10)), margin=dict(t=100,l=15,r=20,b=30))
    figure.update_scenes(camera=dict(eye=dict(x=1.85, y=-2.2, z=1.4)))
    slider = figure.layout.sliders[0]
    slider.x, slider.len = .05, .90
    for frame, label in zip(figure.frames,labels):
        frame.layout = dict(title=dict(text=f"{env.mode} · {env.target.pattern} · {label}"))
    if len(traces) > 6:
        for k, step in enumerate(slider.steps):
            step.label = str(k)
    return figure


def save_structure_episode(env, directory, name):
    """Portable interactive replay plus raw atom-ID-ordered coordinates and step metadata."""
    import json
    from pathlib import Path
    from .training_transitions import LABELS
    from .provenance import MOTION_KINDS, frame_dynamics
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / f"{name}_{env.mode}"
    figure = structure_episode_figure(env)
    figure.update_layout(meta={"mode": env.mode, "motion_kind": MOTION_KINDS[env.mode]})
    if getattr(env,"is_motion",False):
        from .motion_trajectory import save_motion_episode
        save_motion_episode(env,prefix)
        figure.write_html(prefix.with_suffix(".html"), include_plotlyjs=True, auto_play=False)
        return figure
    figure.write_html(prefix.with_suffix(".html"), include_plotlyjs=True, auto_play=False)
    arrays = {key:np.stack([f[key] for f in env.frames]) for key in ("positions","site_of_atom")}
    if env.frames[0]["forces"] is not None:
        arrays["forces_eV_A"] = np.stack([f["forces"] for f in env.frames])
    arrays.update(phase=np.array([f["phase"] for f in env.frames]), action=np.array([f["steps"] for f in env.frames]),
                  energy_eV=np.array([f["energy_eV"] for f in env.frames],dtype=float),
                  md_time_fs=np.array([f["md_time_fs"] for f in env.frames],dtype=float),
                  accepted_endpoint=np.array([f["accepted_endpoint"] for f in env.frames]))
    arrays.update(mode=env.mode, motion_kind=MOTION_KINDS[env.mode],
                  dynamics=[frame_dynamics(env.mode, f["phase"]) for f in env.frames],
                  transition_model=LABELS[env.mode], target_occupancy=env.target_mask,
                  target_positions_A=env.target.positions(env.lattice), species=env.transitions.species,
                  mass_u=env.transitions.mass_u, box_A=env.lattice.box)
    np.savez_compressed(prefix.with_suffix(".npz"), **arrays)
    from dataclasses import asdict
    metadata = dict(**env.episode_context, mode=env.mode, motion_kind=MOTION_KINDS[env.mode],
                    action_limit=env.budget, dose_limit=env.dose_limit, synthetic=env.synthetic,
                    rates=asdict(env.rates) if env.mode != "physical" else None,
                    sensitive_rates=asdict(env.sensitive_rates) if env.synthetic and env.mode!="physical" else None,
                    target=env.target.as_dict(), target_positions_A=env.target.positions(env.lattice).tolist(),
                    frames=[{k:v for k,v in f.items() if k not in ("positions","forces","site_of_atom")}
                            | {"dynamics": frame_dynamics(env.mode, f["phase"])} for f in env.frames])
    prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return figure


def motion_figure(env,show_forces=False):
    """Time-resolved view in a continuous image around the first Si; Å, fs and eV."""
    import plotly.graph_objects as go
    from scipy.optimize import linear_sum_assignment
    from .motion_observations import bonds

    frames, lattice = env.frames, env.lattice
    if not frames:
        raise ValueError("Record a motion episode first")
    tr = env.transitions
    direct = env.mode == "continuous_control"
    ids = lattice.ids
    si = ids[tr.species == 14]
    raw = np.stack([f["unwrapped"] for f in frames])
    # Keep every nucleus in its initial image relative to Si even as it crosses a periodic face.
    shifts = lattice.delta(raw[0] - raw[0, 0]) - (raw[0] - raw[0, 0])
    series = raw + shifts
    goals = series[0, 0] + lattice.delta(env.target.positions(lattice) - series[0, 0])

    def scatter(x, **kwargs):
        return go.Scatter3d(x=x[:, 0], y=x[:, 1], z=x[:, 2], **kwargs)

    def lines(a, b):
        rows = np.full((len(a), 3, 3), np.nan)
        rows[:, 0], rows[:, 1] = a, b
        return rows.reshape(-1, 3)

    def markers(x, name, color, size, atom_ids, **kwargs):
        return scatter(
            x,
            name=name,
            mode="markers",
            customdata=atom_ids,
            marker=dict(color=color, size=size, **kwargs),
            hovertemplate=name + " %{customdata}<br>(%{x:.2f}, %{y:.2f}, %{z:.2f}) Å<extra></extra>",
        )

    def path(indices, k):
        return (
            np.vstack([np.vstack([series[: k + 1, i], np.full((1, 3), np.nan)]) for i in indices])
            if len(indices)
            else np.empty((0, 3))
        )

    times = [f["time_fs"] for f in frames]
    energies = np.array([[f[k] for f in frames] for k in ("potential_eV", "kinetic_eV", "guiding_eV")])

    def timing(k):
        f = frames[k]
        beam = f["beam"]
        selected = beam.get("target_atom", "–")
        if direct:
            return (f"{f['phase']} · {f['time_fs']:g} fs · {f['event']}<br>"
                    f"<sup>Action {f['steps']} · selected atom {selected} · "
                    f"applied force {np.linalg.norm(f['control_forces']):.2f} eV/Å · "
                    f"3D goal error {f['target_error_A']:.3f} Å · U {f['potential_eV']:.2f} · "
                    f"K {f['kinetic_eV']:.2f} eV · return {f['episode_reward']:.2f}</sup>")
        dist = np.linalg.norm(
            lattice.delta(f["positions"][si, None] - env.target.positions(lattice))[:, :, :2], axis=2
        )
        rows, cols = linear_sum_assignment(dist)
        return (
            f"{f['phase']} · {f['time_fs']:g} fs · {f['event']}<br>"
            f"<sup>Action {f['steps']} · beam atom {selected} · dose {beam.get('dose', 0)} · "
            f"U {f['potential_eV']:.2f} · K {f['kinetic_eV']:.2f} · bias {f['guiding_eV']:.2f} eV · "
            f"Si–target {dist[rows, cols].sum():.2f} Å · damage {f['damage']} · return {f['episode_reward']:.2f}</sup>"
        )

    carbon = ids[tr.species == 6]

    def moving(k):
        f = frames[k]
        x = series[k]
        i, j = np.where(np.triu(bonds(lattice, x, tr.species), 1))
        visible = np.all(abs(x[i, :2] - x[j, :2]) < lattice.box[:2] / 2, axis=1)
        selected = f["beam"].get("target_atom")
        target = [] if selected is None else [selected]
        physical = f["forces"]
        # Cap only displayed arrow length; the stored forces remain unscaled.
        arrows = physical * 0.09 / np.maximum(1, np.linalg.norm(physical, axis=1, keepdims=True) / 12)
        tips = x + arrows
        entries = [
            scatter(
                lines(x[i[visible]], x[j[visible]]),
                mode="lines",
                name="Bonds",
                line=dict(color="#aab2bb", width=3),
                hoverinfo="skip",
            ),
            markers(x[carbon], "C", "#65717d", 4, carbon),
            markers(x[si], "Si", "#186dc0", 7, si),
            markers(goals + f["target_shift_A"] if direct else goals, "Target geometry" if direct else "Target site",
                    "#279e63", 12, env.pair[list(env.target.active)] if direct else env.target.sites, opacity=0.32),
            markers(x[target], "Controlled atom" if direct else "Beam target", "#ce3634", 9, target, symbol="cross"),
            scatter(path(si, k), name="Si tracks", mode="lines", line=dict(color="#186dc0", width=4)),
            scatter(
                path([env.pair[1]] if direct else target, k), name="Selected C track", mode="lines", line=dict(color="#d47830", width=4)
            ),
            go.Cone(
                x=tips[:, 0],
                y=tips[:, 1],
                z=tips[:, 2],
                u=arrows[:, 0],
                v=arrows[:, 1],
                w=arrows[:, 2],
                name="Physical forces",
                showlegend=True,
                showscale=False,
                anchor="tip",
                sizemode="raw",
                sizeref=1.0,
                colorscale=[[0, "#8c51a1"], [1, "#8c51a1"]],
            ),
            go.Scatter(
                x=[times[k], times[k]],
                y=[
                    min(0.0, energies[0].min() - energies[0, 0]),
                    max(1.0, np.max(energies[0] - energies[0, 0]), energies[1:].max()),
                ],
                mode="lines",
                line=dict(color="#aaa", dash="dot"),
                showlegend=False,
                hoverinfo="skip",
            ),
        ]

        if direct:
            active = np.flatnonzero(np.linalg.norm(f["control_forces"], axis=1) > 0)
            origin = x[active]
            arrow = .12 * f["control_forces"][active]
            entries.append(go.Cone(x=origin[:,0], y=origin[:,1], z=origin[:,2],
                u=arrow[:,0], v=arrow[:,1], w=arrow[:,2], name="Applied control force", anchor="tail",
                showscale=False, showlegend=True, sizemode="raw", sizeref=1.,
                colorscale=[[0,"#dc3c26"],[1,"#dc3c26"]]))
        return entries

    base = moving(0)
    if not show_forces:
        base[7].visible = "legendonly"
    fig = go.Figure(data=base)
    for data, name in zip(
        (energies[0] - energies[0, 0], energies[1], [f["control_work_eV"] for f in frames] if direct else energies[2]),
        ("Δ physical U", "Kinetic energy", "External work" if direct else "Guide energy"),
    ):
        fig.add_trace(go.Scatter(x=times, y=data, mode="lines", name=name))
    # Selection is independent of the advancing frames and shows a single atom's full track.
    fig.add_trace(
        scatter(
            series[:, 0],
            name="Selected atom track",
            mode="lines",
            line=dict(color="#394657", width=5),
            visible="legendonly",
        )
    )

    def play(ms):
        return dict(
            frame=dict(duration=ms, redraw=True),
            transition=dict(duration=0),
            fromcurrent=True,
            mode="immediate",
        )

    fig.frames = [
        go.Frame(
            name=str(k),
            data=moving(k),
            traces=list(range(len(base))),
            layout=dict(title=dict(text=timing(k))),
        )
        for k in range(len(frames))
    ]
    slider = [dict(method="animate", args=[[str(k)], play(0)], label=f"{t:g}") for k, t in enumerate(times)]
    pick = [
        dict(
            label=f"{'Si' if a in si else 'C'} {a}",
            method="restyle",
            args=[
                dict(x=[series[:, a, 0]], y=[series[:, a, 1]], z=[series[:, a, 2]], visible=True),
                [len(fig.data) - 1],
            ],
        )
        for a in ids
    ]
    extent = np.vstack([series.reshape(-1, 3), goals])
    ranges = np.column_stack([extent.min(axis=0) - [0.7, 0.7, 1.0], extent.max(axis=0) + [0.7, 0.7, 1.0]])
    fig.update_layout(
        title=timing(0),
        height=680,
        margin=dict(t=110, b=110, l=5, r=20),
        legend=dict(orientation="h", y=1.02, font=dict(size=10)),
        scene=dict(
            domain=dict(x=[0, 0.62], y=[0.15, 0.93]),
            aspectmode="data",
            xaxis=dict(title="x (Å)", range=ranges[0]),
            yaxis=dict(title="y (Å)", range=ranges[1]),
            zaxis=dict(title="z (Å)", range=ranges[2]),
            uirevision="motion",
            camera=dict(eye=dict(x=1.15, y=-1.5, z=0.95)),
        ),
        xaxis=dict(domain=[0.70, 0.99], title="MD time (fs)"),
        yaxis=dict(domain=[0.24, 0.84], title="Energy (eV)"),
        sliders=[dict(steps=slider, currentvalue=dict(prefix="MD time (fs)  "), x=0.08, len=0.87, y=-0.13)],
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0,
                y=0,
                xanchor="left",
                buttons=[
                    dict(label=label, method="animate", args=[None, play(ms)])
                    for label, ms in (("Play ½×", 150), ("Play", 75), ("Play 2×", 35))
                ]
                + [dict(label="Pause", method="animate", args=[[None], play(0)])],
            ),
            dict(type="dropdown", x=0.98, xanchor="right", y=0, buttons=pick),
        ],
    )
    return fig


def motion_comparison_figure(guided, impact):
    """Play recorded states at a shared MD clock, holding each run's actual final frame."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if not guided.frames or not impact.frames:
        raise ValueError("Record both motion experiments first")
    np.testing.assert_array_equal(guided.transitions.species, impact.transitions.species)
    if not np.allclose(guided.frames[0]["positions"], impact.frames[0]["positions"]):
        raise ValueError("Compare experiments with matching initial coordinates")
    sheet = guided.lattice
    species = guided.transitions.species
    first = guided.frames[0]["unwrapped"]
    shifts = sheet.delta(first - first[0]) - (first - first[0])
    pair = [0, next(f["beam"]["target_atom"] for f in guided.frames if f["beam"])]
    axes = [np.array([f["time_fs"] for f in env.frames]) for env in (guided, impact)]
    clock = np.unique(np.concatenate(axes))
    view = make_subplots(
        rows=1,
        cols=2,
        specs=[[dict(type="scene"), dict(type="scene")]],
        subplot_titles=(
            "Moving restraint",
            "Controlled recoil" if impact.transitions.config.recoil_eV is not None else "Sampled beam",
        ),
    )
    tracks = [np.stack([f["unwrapped"] + shifts for f in env.frames]) for env in (guided, impact)]
    nearby = np.linalg.norm(sheet.delta(first - first[0]), axis=1) < 4.3

    def data(side, index):
        series = tracks[side]
        x = series[index]

        def scatter(p, **kw):
            return go.Scatter3d(
                x=p[:, 0], y=p[:, 1], z=p[:, 2], scene="scene" if side == 0 else "scene2", **kw
            )

        entries = [
            scatter(
                x[nearby & (species == 6)],
                mode="markers",
                name="Local carbon",
                marker=dict(size=4, color="#8e99a5"),
            )
        ]
        for a, name, color in zip(pair, ("Si", "Targeted C"), ("#1766b5", "#c7443d")):
            entries.append(
                scatter(
                    series[: index + 1, a], mode="lines", name=name + " path", line=dict(width=5, color=color)
                )
            )
            entries.append(scatter(x[[a]], mode="markers", name=name, marker=dict(size=6, color=color)))
        return entries

    def indices(time):
        return [max(0, int(np.searchsorted(axis, time, side="right") - 1)) for axis in axes]

    def title(time, idx):
        labels = []
        for side, env in enumerate((guided, impact)):
            f = env.frames[idx[side]]
            labels.append(
                f"{f['phase']} · {f['time_fs']:g} fs"
                if time <= axes[side][-1]
                else f"Ended at {axes[side][-1]:g} fs"
            )
        return f"Same pair · {time:g} fs<br><sup>{labels[0]} &nbsp; / &nbsp; {labels[1]}</sup>"

    for side in range(2):
        for trace in data(side, 0):
            trace.showlegend = side == 0
            view.add_trace(trace, row=1, col=side + 1)
    movie = []
    for k, t in enumerate(clock):
        idx = indices(t)
        movie.append(
            go.Frame(name=str(k), data=data(0, idx[0]) + data(1, idx[1]), layout=dict(title=title(t, idx)))
        )
    view.frames = movie
    extent = np.concatenate([x[:, nearby].reshape(-1, 3) for x in tracks])
    bounds = np.column_stack([extent.min(0) - 0.6, extent.max(0) + 0.6])
    view.update_scenes(
        aspectmode="data",
        camera=dict(eye=dict(x=1.25, y=-1.5, z=0.8)),
        uirevision="pair-view",
        xaxis=dict(range=bounds[0], title="x (Å)"),
        yaxis=dict(range=bounds[1], title="y (Å)"),
        zaxis=dict(range=bounds[2], title="z (Å)"),
    )

    def playback(ms):
        return dict(
            frame=dict(duration=ms, redraw=True),
            transition=dict(duration=0),
            mode="immediate",
            fromcurrent=True,
        )

    view.update_layout(
        title=title(clock[0], [0, 0]),
        height=510,
        legend=dict(orientation="h", y=-0.02),
        margin=dict(t=88, l=10, r=10, b=85),
        sliders=[
            dict(
                currentvalue=dict(prefix="MD time (fs) "),
                x=0.13,
                len=0.85,
                y=-0.11,
                steps=[
                    dict(label=f"{t:g}", method="animate", args=[[str(k)], playback(0)])
                    for k, t in enumerate(clock)
                ],
            )
        ],
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.02,
                y=-0.11,
                buttons=[
                    dict(label="Play", method="animate", args=[None, playback(75)]),
                    dict(label="Pause", method="animate", args=[[None], playback(0)]),
                ],
            )
        ],
    )
    return view


def _selected_starts(frames, species, mode):
    """Persistent nuclei selected so far in each action, and their first path sample."""
    from .beam_overlay import recorded_recoil

    previous_action = None
    starts = {}
    for i, frame in enumerate(frames):
        action = frame["action"]
        cmd = frame["command"] or {}
        if action != previous_action:
            previous_action = action
            starts = {}
            if action and "atom" in cmd and mode in ("guided_motion", "impact_motion", "direct_force"):
                start = max(0, i - 1)
                starts[int(cmd["atom"])] = start
                if mode == "impact_motion" and "tracked_si_id" in cmd:
                    starts[int(cmd["tracked_si_id"])] = start
                if mode == "guided_motion" and i:
                    occupants = np.flatnonzero(frames[start]["site_of_atom"] == cmd["aim"])
                    if len(occupants) == 1 and species[occupants[0]] == 6:
                        starts[int(occupants[0])] = start
        if mode == "putting_dune" and frame["phase"]=="Prior-sampled hop · JAX MD minimized product":
            # Start after the discrete jump. Only the force-free product motion has a trajectory.
            last=cmd["putting_dune"]["events"][-1]
            starts={last["si_id"]:i, last["carbon_id"]:i}
        if mode in RATE_MODES and frame["phase"]=="Rate-sampled exchange · minimized endpoint":
            last=cmd["literature"]["events"][-1]
            starts={last["si_id"]:i,last["carbon_id"]:i}
        if mode == "impact_motion":
            hit = recorded_recoil(frame)
            if hit is not None:
                starts.setdefault(int(hit["atom"]), i)
        yield starts.copy()


def _action_paths(frames, species, xyz, mode, selections=None):
    """Yield current and completed Si/C segments in the atoms' fixed periodic images."""
    from itertools import groupby

    if selections is None:
        selections = list(_selected_starts(frames, species, mode))
    empty = np.empty((0, 3))
    gap = np.full((1, 3), np.nan)

    def join(parts):
        if not parts:
            return empty
        if len(parts) == 1:
            return parts[0]
        separated = [parts[0]]
        for part in parts[1:]:
            separated.extend((gap, part))
        return np.concatenate(separated)

    previous = {14: empty, 6: empty}
    for _, indices in groupby(range(len(frames)), key=lambda i: frames[i]["action"]):
        for i in indices:
            starts = selections[i]
            current = {
                z: join([xyz[start:i + 1, atom] for atom, start in starts.items() if species[atom] == z])
                for z in previous
            }
            yield current, previous
        previous = {z: join([p for p in (previous[z], current[z]) if len(p)]) for z in previous}


def fabrication_figure(env, *, image_origin=None, show_atom_paths=False):
    """Play recorded atom trajectories. A fixed image origin keeps multi-site goals in view.

    The default centers on the first Si at reset. The initial periodic-image shift for
    each atom is held fixed for the full recording, preserving boundary crossings.
    The replay draws atoms at the current frame. Pass show_atom_paths=True to
    include the path overlays in a separate analysis figure.
    """
    import plotly.graph_objects as go
    from plotly.colors import qualitative
    from .beam_overlay import BeamGeometry, RECOIL_COLOR, RECOIL_SCALE_FS, event_caption, recorded_recoil, recoil_traces
    from .structural_analysis import analyze

    if env.mode in HYBRID_MODES and getattr(env, "terminal_damage_product", None) is not None:
        from .vacancy_figure import vacancy_figure
        return vacancy_figure(env)
    if not env.frames:
        raise ValueError("Enable recording or use render_mode='plotly' before running actions")
    frames = env.frames
    lattice = env.lattice
    ids = lattice.ids
    x0 = env.initial["unwrapped"]
    anchor = int(np.flatnonzero(env.species == 14)[0]) if np.any(env.species == 14) else 0
    origin = x0[anchor] if image_origin is None else np.asarray(image_origin, dtype=float)
    shifts = lattice.delta(x0 - origin) - (x0 - origin)
    xyz = np.stack([f["unwrapped"] + shifts for f in frames])
    goals = []
    for goal in env.goals:
        desired = set(goal.si_sites or ()) | {s for s, z in goal.occupancy if z == 14}
        for site in sorted(desired):
            goals.append(origin + lattice.delta(lattice.positions[site] - origin))
        goals.extend(p + shifts[a] for a, p in goal.points(x0))

    def scatter(points, **kwargs):
        p = np.reshape(points, (-1, 3))
        return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], **kwargs)

    def segments(start, end):
        return np.stack((start, end, np.full_like(start, np.nan)), axis=1).reshape(-1, 3)

    force_scales = (
        ("forces", "Interatomic force", "#823da6", 0.10),
        ("guiding_forces", "Guiding force", "#df8e13", 0.10),
        ("control_forces", "Direct force", "#b93432", 0.10),
        ("velocities", "Velocity", "#228879", 12.0),
    )
    selections = list(_selected_starts(frames, env.species, env.mode)) if show_atom_paths else None
    paths = list(_action_paths(frames, env.species, xyz, env.mode, selections)) if show_atom_paths else None

    def path_trace(i, z, previous=False):
        if z == 14:
            name = "Si atomic path"
            color, alpha = "rgb(0, 170, 255)", 0.40
        else:
            name = "C atomic path"
            color, alpha = "rgb(255, 140, 60)", 0.35
        points = paths[i][int(previous)][z]
        # Scatter3d drops an empty trace from the legend. A gap keeps the
        # toggle available at reset and when seeking back before an action.
        if not len(points):
            points = [[np.nan, np.nan, np.nan]]
        # Plotly's WebGL line shader premultiplies RGB by trace opacity.
        # Putting alpha only in line.color washes out orange and blue on white.
        return scatter(
            points, mode="lines", line=dict(width=3, color=color),
            opacity=0.12 if previous else alpha, meta=dict(path_species=z, history=previous),
            name="Previous atomic paths" if previous else name, legendrank=999,
            legendgroup="completed-paths" if previous else None, showlegend=not previous or z == 14,
            connectgaps=False, hoverinfo="skip",
        )

    def traces(i):
        f = frames[i]
        x = xyz[i]
        si = env.species == 14
        structural = analyze(lattice, f["unwrapped"], env.species)
        a, b = np.where(np.triu(structural.graph, 1))
        edges = segments(x[a], x[a] + lattice.delta(x[b] - x[a]))
        data = [
            scatter(
                edges, mode="lines", line=dict(width=2, color="#98a3aa"), name="Bonds", legendrank=999, hoverinfo="skip"
            )
        ]
        for selector, color, size, label in ((~si, "#747c83", 4, "Carbon atoms"), (si, "#2775bf", 8, "Silicon atoms")):
            values = np.column_stack(
                [
                    ids[selector],
                    f["positions"][selector],
                    f["coordination"][selector],
                    structural.height[selector],
                ]
            )
            data.append(
                scatter(
                    x[selector],
                    mode="markers",
                    name=label,
                    legendgroup=label,
                    legendrank=999,
                    marker=dict(color=color, size=size),
                    customdata=values,
                    hovertemplate="Atom %{customdata[0]:.0f} · (%{customdata[1]:.3f}, %{customdata[2]:.3f}, %{customdata[3]:.3f}) Å<br>Coordination %{customdata[4]:.0f} · local height %{customdata[5]:.3f} Å<extra></extra>",
                )
            )
        data.append(
            scatter(
                goals, mode="markers", name="Target sites", legendrank=999, marker=dict(size=11, color="#179456", opacity=0.35)
            )
        )
        if show_atom_paths:
            data.append(path_trace(i, 14))
        for field, label, color, scale in force_scales:
            vectors = f[field] * scale
            keep = np.linalg.norm(vectors, axis=1) > 1e-9
            data.append(
                go.Cone(
                    x=x[keep, 0],
                    y=x[keep, 1],
                    z=x[keep, 2],
                    u=vectors[keep, 0],
                    v=vectors[keep, 1],
                    w=vectors[keep, 2],
                    name=label,
                    sizemode="raw",
                    sizeref=1,
                    anchor="tail",
                    showscale=False,
                    showlegend=True,
                    colorscale=[[0, color], [1, color]],
                    hoverinfo="skip",
                )
            )
        return data

    clock = [f["action"] if env.mode in ("fast","experimental_stem","putting_dune",*RATE_MODES) else f["time_fs"] for f in frames]

    impact = env.mode == "impact_motion"
    controlled = impact and env.config.motion.recoil_eV is not None
    show_beam = env.mode in ("guided_motion", "putting_dune",*RATE_MODES) or (impact and not controlled)
    geometries = [BeamGeometry(d, env.config.probe.convergence_mrad)
                  for d in env.config.motion.directions] if show_beam else []
    recoil_name = "Controlled recoil Δv" if controlled else "Nuclear recoil Δv"
    hits = [recorded_recoil(f) if impact else None for f in frames]
    settings = []
    lower, upper = xyz.min(axis=(0, 1)) - 1.3, xyz.max(axis=(0, 1)) + 1.3

    def include(points):
        np.minimum(lower, points.min(axis=0) - 0.35, out=lower)
        np.maximum(upper, points.max(axis=0) + 0.35, out=upper)

    for i, f in enumerate(frames):
        cmd = f["command"] or {}
        focus = None
        geometry = None
        if show_beam:
            geometry = geometries[cmd.get("direction", 0)]
            if "focus" in cmd:
                focus = origin + lattice.delta(np.asarray(cmd["focus"]) - origin)
                include(focus + np.vstack((np.zeros(3), geometry.upstream, geometry.rim)))
        if hits[i] is not None:
            hit = hits[i]
            include((xyz[i, hit["atom"]] + RECOIL_SCALE_FS * np.array(hit["dv_A_fs"]))[None, :])
        settings.append((geometry, focus))

    def overlays(i):
        geometry, focus = settings[i]
        data = geometry.traces(focus) if show_beam else []
        if impact:
            data.extend(recoil_traces(hits[i], xyz[i], recoil_name))
        if show_atom_paths:
            active = np.asarray(list(selections[i]), dtype=int)
            if hits[i] is not None:
                active = np.array([hits[i]["atom"]])
            for z, name, color, size in ((6, "Carbon atoms", "#747c83", 6),
                                         (14, "Silicon atoms", "#2775bf", 10)):
                atoms = active[env.species[active] == z]
                marker = dict(size=size, color=color)
                if hits[i] is not None:
                    marker.update(size=size + 2, line=dict(color=RECOIL_COLOR, width=2))
                data.append(scatter(xyz[i, atoms], mode="markers", marker=marker,
                    name="Selected C" if z == 6 else "Selected Si", meta=dict(active_species=z),
                    legendgroup=name, showlegend=False, customdata=ids[atoms],
                    hovertemplate="Selected atom %{customdata}<br>(%{x:.3f}, %{y:.3f}, %{z:.3f}) Å<extra></extra>"))
            data.extend([path_trace(i, 6), path_trace(i, 14, previous=True), path_trace(i, 6, previous=True)])
        if show_beam:
            spot = np.empty((0, 3)) if focus is None else np.asarray(focus)[None, :]
            data.append(scatter(spot, mode="markers", name="Commanded focus", legendgroup="Incident axis",
                                showlegend=False, marker=dict(size=3, symbol="circle-open", color="#c34236"),
                                hovertemplate="Beam focus (%{x:.3f}, %{y:.3f}, %{z:.3f}) Å<extra></extra>"))
        return data

    def beam_annotation(i):
        if not show_beam:
            return []
        geometry, focus = settings[i]
        if focus is None and len(geometries) > 1:
            caption = f"Awaiting beam aim · convergence half-angle α = {env.config.probe.convergence_mrad:g} mrad"
        else:
            caption = geometry.caption
        if focus is not None:
            command = frames[i]["command"]
            energy = env.beam_keV if env.mode in RATE_MODES else env.config.motion.beam_keV
            caption += f" · {energy:g} keV"
            if "offset_A" in command:
                dx, dy = command["offset_A"]
                caption += f" · atom {command['atom']} + ({dx:g}, {dy:g}) Å · {command['dwell_s']:g} s"
            else:
                caption += f" · focus {command['aim']}"
            if "dose" in command and "dwell_s" not in command:
                if env.mode in RATE_MODES:
                    caption += f" · requested {command['dose'] * env.config.probe.dwell_s_per_unit:g} s"
                else:
                    caption += f" · {command['dose']} dose units"
        if focus is not None and frames[i]["phase"] in ("Force-off NVE hold", "Guide-off thermal relaxation"):
            caption += " · last commanded aim"
        return [dict(text=caption, xref="paper", yref="paper", x=0.01, y=1.0,
                     xanchor="left", yanchor="top", showarrow=False, font=dict(size=12))]

    def title(i):
        f = frames[i]
        if env.mode in RATE_MODES:
            ledger=(f["command"] or {}).get("literature",{})
            occupied=sum(int(f["site_of_atom"][n]) in (env.goals[0].si_sites or ()) for n in np.flatnonzero(env.species==14))
            model_name = "Hybrid beam" if env.mode in HYBRID_MODES else "Literature-rate model"
            return (f"{model_name} · {f['phase']} · action {f['action']}"
                    f"<br><sup>{ledger.get('delivered_s',0):.3f} s beam this action · {f['time_fs']:g} fs product MD"
                    f" · {occupied} target sites occupied · {f['event']}</sup>")
        if env.mode == "putting_dune":
            ledger=(f["command"] or {}).get("putting_dune",{})
            occupied=sum(int(f["site_of_atom"][n]) in env.goals[0].si_sites for n in np.flatnonzero(env.species==14))
            hops=ledger.get("events",[])
            hop=f" · site {hops[-1]['from_site']} → {hops[-1]['to_site']}" if hops else ""
            source=env.config.dune_prior+" prior" if env.config.dune_release=="prior" else "experimental (unreleased)"
            return (f"Putting Dune {source} · {f['phase']} · action {f['action']}{hop}"
                    f"<br><sup>{ledger.get('delivered_s',0):g} s this dwell · {f['time_fs']:g} fs product MD · {occupied}/{len(env.goals[0].si_sites)} target sites · {f['event']}</sup>")
        return f"{env.mode} · {f['phase']} · action {f['action']} · {f['time_fs']:g} fs<br><sup>{event_caption(f, env.mode)} · reward {f['reward']:.3f}</sup>"

    fig = go.Figure(traces(0))
    scene_trace_count = len(fig.data)
    fig.update_traces(visible="legendonly", selector=dict(type="cone"))
    for field, label in (
        ("potential_eV", "Physical U − U₀"),
        ("kinetic_eV", "Kinetic energy"),
        ("guiding_eV", "Guiding energy"),
        ("external_work_eV", "Force work on atoms"),
        ("impulse_work_eV", "Impulse work"),
    ):
        base = frames[0][field] if field == "potential_eV" else 0.0
        fig.add_trace(go.Scatter(x=clock, y=[f[field] - base for f in frames], name=label, mode="lines"))
    if all(f.get("energy_balance", {}).get("scope") == "atomistic" for f in frames):
        for field, label in (("bath_heat_eV", "Thermostat heat into atoms"),
                             ("guide_protocol_eV", "Work changing the restraint"),
                             ("extended_residual_eV", "Extended balance residual")):
            fig.add_trace(go.Scatter(x=clock, y=[f["energy_balance"][field] for f in frames],
                                     name=label, mode="lines", visible="legendonly"))

    # Keep the diagnostic colors independent of which 3D layers are present.
    for trace, color in zip(fig.data[scene_trace_count:], qualitative.Plotly):
        trace.line.color = color

    # Append overlays after the original energy channels; native animation updates only 3D traces.
    overlay_start = len(fig.data)
    fig.add_traces(overlays(0))
    # Only the initial figure sets visibility so legend choices survive frame changes.
    fig.update_traces(visible="legendonly", selector=dict(legendgroup="completed-paths"))
    animated = [*range(scene_trace_count), *range(overlay_start, len(fig.data))]
    hit_indices = [i for i, hit in enumerate(hits) if hit is not None]
    if hit_indices:
        fig.add_trace(go.Scatter(
            x=[clock[i] for i in hit_indices], y=[frames[i]["impulse_work_eV"] for i in hit_indices],
            mode="markers", name="Recoil events", marker=dict(symbol="diamond", color=RECOIL_COLOR, size=8),
            meta="recoil_frames", customdata=[[i, hits[i]["atom"], hits[i]["energy_eV"]] for i in hit_indices],
            hovertemplate="%{x:g} fs · atom %{customdata[1]}<br>Transferred ΔK %{customdata[2]:+.3f} eV"
                          "<br>Cumulative impulse work %{y:.3f} eV<extra></extra>"))

    def cursor(i):
        return [
            dict(
                type="line",
                xref="x",
                yref="y domain",
                x0=clock[i],
                x1=clock[i],
                y0=0,
                y1=1,
                line=dict(width=1, color="#68727c"),
            )
        ]

    fig.frames = [
        go.Frame(
            name=str(i),
            traces=animated,
            data=[*traces(i), *overlays(i)],
            layout=dict(title=title(i), shapes=cursor(i), annotations=beam_annotation(i)),
        )
        for i in range(len(frames))
    ]

    def playback(ms):
        return dict(
            frame=dict(duration=ms, redraw=True),
            transition=dict(duration=0),
            mode="immediate",
            fromcurrent=True,
        )

    from .provenance import MOTION_KINDS
    clocklabel = "Decision" if env.mode in ("fast","experimental_stem","putting_dune",*RATE_MODES) else "MD time (fs)"
    fig.update_layout(
        title=title(0),
        meta=dict(mode=env.mode, motion_kind=MOTION_KINDS[env.mode], ensemble=env.config.ensemble),
        height=680,
        template="plotly_white",
        shapes=cursor(0),
        annotations=beam_annotation(0),
        margin=dict(l=35, r=18, b=155, t=68),
        scene=dict(
            domain=dict(x=[0, 0.60], y=[0.18, 1]),
            aspectmode="data",
            uirevision="atomic-camera",
            camera=dict(eye=dict(x=1.15, y=-1.5, z=1.15)),
            **{
                k: dict(
                    title=k[0] + " (Å)",
                    range=[float(lower[j]), float(upper[j])],
                )
                for j, k in enumerate(("xaxis", "yaxis", "zaxis"))
            },
        ),
        xaxis=dict(domain=[0.69, 1], title=clocklabel),
        yaxis=dict(domain=[0.31, 0.91], title="Energy / work (eV)"),
        legend=dict(orientation="h", x=0, xanchor="left", y=-0.19, yanchor="top"),
        sliders=[
            dict(
                currentvalue=dict(prefix=clocklabel + "  "),
                x=0.02,
                len=0.96,
                y=0.08,
                steps=[
                    dict(label=f"{t:g}", method="animate", args=[[str(i)], playback(0)])
                    for i, t in enumerate(clock)
                ],
            )
        ],
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0,
                xanchor="left",
                y=0.19,
                buttons=[
                    dict(label=label, method="animate", args=[None, playback(ms)])
                    for label, ms in (("½×", 140), ("Play", 70), ("2×", 35))
                ]
                + [dict(label="Pause", method="animate", args=[[None], playback(0)])],
            )
        ],
    )
    return fig
