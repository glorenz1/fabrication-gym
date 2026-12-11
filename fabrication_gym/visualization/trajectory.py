"""Export and inspect a time-resolved action recorded by Fabrication3DEnv."""
from pathlib import Path

import numpy as np
from ase.data import chemical_symbols, atomic_names
from ase.data.colors import jmol_colors


def write_extxyz(path, env):
    """Write stable zero-based IDs, positions (Å), velocities (Å/fs), cell and MD time."""
    if not env.last_trajectory or env.last_action is None:
        raise ValueError("Take an action with trajectory_stride enabled first")
    _, species, box = env.initial
    lattice = " ".join(f"{v:.12g}" for v in np.diag(box).ravel())
    periodic = " ".join("T" if flag else "F" for flag in env.pbc)
    action = env.last_action
    axis = " ".join(f"{v:.12g}" for v in action["direction"])
    fluence = action["fluence_e_A2"]
    peak = "" if fluence is None else f" peak_fluence_e_A2={fluence:.12g}"
    with Path(path).open("w", encoding="utf-8") as out:
        for frame in env.last_trajectory:
            kind = {"thermal-jump": "synthetic", "kick": "impact_driven", "dynamics": "unbiased",
                    "beam-off": "unbiased", "start": "initial", "dwell-end": "readout",
                    "imaging": "readout"}.get(frame["phase"], "readout")
            out.write(f'{len(species)}\nLattice="{lattice}" Properties=species:S:1:id:I:1:pos:R:3:velo:R:3 '
                      f'pbc="{periodic}" Time={frame["time_fs"]:.12g} time_unit=fs '
                      f'velocity_unit=Angstrom/fs mode=physical motion_kind=impact_driven dynamics={kind} phase={frame["phase"]} '
                      f'aim_index={action["aim_index"]} hit_atom={frame["hit_atom"]} beam_direction="{axis}" '
                      f'focus_A="{" ".join(f"{v:.10g}" for v in frame["focus_A"])}" '
                      f'experiment_time_s={frame["experiment_time_s"]:.15g} '
                      f'beam_keV={action["beam_keV"]:.12g}{peak}\n')
            for i, (z, pos, vel) in enumerate(zip(species, frame["positions_A"], frame["velocities_A_fs"])):
                values = " ".join(f"{v:.12g}" for v in (*pos, *vel))
                out.write(f'{chemical_symbols[z]} {i} {values}\n')


def trajectory_figure(env):
    """Plot the current action with a rotatable camera, playback, and frame scrubber."""
    import plotly.graph_objects as go

    frames = env.last_trajectory
    if not frames or env.last_action is None:
        raise ValueError("Take an action with trajectory_stride enabled first")
    focus_series = np.array([f["focus_A"] for f in frames])
    axis = env.last_action["direction"]
    series = np.array([f["positions_A"] for f in frames])
    species = env.initial.species
    elements = np.unique(species)
    def scatter(points, **kw):
        return go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], **kw)

    def traces(pos, frame):
        hit = frame["hit_atom"]
        focus = frame["focus_A"]
        # Draw only bonds within the visible image of the cell.
        pairs = np.asarray(sorted(env.structure.bonds(pos)), dtype=int).reshape(-1, 2)
        start, end = pos[pairs[:, 0]], pos[pairs[:, 1]]
        across_boundary = env.pbc & (np.abs(start-end) > env.initial.box/2)
        bonded = ~np.any(across_boundary, axis=1)
        segments = np.full((bonded.sum(), 3, 3), np.nan)
        segments[:, 0], segments[:, 1] = start[bonded], end[bonded]
        data = [scatter(segments.reshape(-1, 3), mode="lines", line=dict(color="#a7b1bf", width=3),
                        hoverinfo="skip", name="Bonds", showlegend=False)]
        for z in elements:
            name = atomic_names[z]
            rgb = jmol_colors[z] if z < len(jmol_colors) else [.5, .5, .5]
            color = {6: "#606c80", 14: "#2374b9"}.get(z, "rgb(%d,%d,%d)" % tuple(255*rgb))
            size = 4 if z == 6 else 8
            ids = np.flatnonzero((species == z) & (np.arange(len(pos)) != hit))
            data.append(scatter(pos[ids], mode="markers", name=name, customdata=ids,
                                marker=dict(color=color, size=size), hovertemplate=name+" %{customdata}<extra></extra>"))
        data.append(scatter(pos[[hit]] if hit >= 0 else pos[:0], mode="markers", name="Recoil at impact",
                            marker=dict(color="#e16b25", size=8)))
        ray = np.array([focus-3*axis, focus])
        data.append(scatter(ray if frame["phase"] not in {"beam-off", "imaging"} else ray[:0], mode="lines", name="Probe axis",
                            line=dict(color="#e16b25", width=5, dash="dash"), hoverinfo="skip"))
        data.append(scatter(env.goals, mode="markers", name="Target", marker=dict(symbol="cross", size=6, color="#168362")))
        return data

    labels = [f'{f["time_fs"]:g} fs · {1000*f["experiment_time_s"]:.3f} ms · {f["phase"]}' for f in frames]
    points = np.vstack([series.reshape(-1, 3), focus_series-3*axis, focus_series, env.goals])
    data = [traces(pos, frame) for pos, frame in zip(series, frames)]
    return _playback(data, labels, points, "Electron-beam fabrication", "MD / experiment  ")


def impact_figure(series, times_fs, species, carbon, box, energy_eV):
    """Follow the kicked C, the Si, and their local coordination shells in a cold impact."""
    import plotly.graph_objects as go
    from fabrication_gym.physics.geometry import Configuration
    from fabrication_gym.environments.structure import StructureGoal

    si, = np.flatnonzero(species == 14)
    delta = series[0] - series[0, si]
    delta[:,:2] -= box[:2] * np.rint(delta[:,:2] / box[:2])
    local = np.linalg.norm(delta[:,:2], axis=1) <= 4.5
    scaffold = np.flatnonzero(local & ~np.isin(np.arange(len(species)), [si, carbon]))
    structure = StructureGoal(Configuration(series[0],species,box), np.array([True,True,False]),
                              np.array([carbon,si]),None,(),(),{(6,6):1.9,(6,14):2.25,(14,14):2.75})
    def scatter(points, **kwargs):
        return go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],**kwargs)
    frame_data = []
    for k, pos in enumerate(series):
        pairs = np.asarray([(i,j) for i,j in sorted(structure.bonds(pos)) if local[i] and local[j]],
                           dtype=int).reshape(-1,2)
        lines = np.full((len(pairs),3,3),np.nan)
        lines[:,:2] = pos[pairs]
        data = [scatter(lines.reshape(-1,3),mode="lines",name="Bonds",hoverinfo="skip",
                        line=dict(width=3,color="#a7b1bf"),showlegend=False),
                scatter(pos[scaffold],mode="markers",name="Graphene",marker=dict(size=4,color="#677589"))]
        for atom,name,color in [(si,"Silicon","#2374b9"),(carbon,"Kicked carbon","#d36821")]:
            data.append(scatter(series[:k+1,atom],mode="lines",name=name+" path",showlegend=False,
                                line=dict(width=4,color=color),hoverinfo="skip"))
            data.append(scatter(pos[[atom]],mode="markers",name=name,marker=dict(size=8,color=color)))
        frame_data.append(data)
    return _playback(frame_data,[f"{t:g} fs" for t in times_fs],series[:,local].reshape(-1,3),
                     f"{energy_eV:g} eV carbon recoil next to silicon in graphene","Recoil time  ")


def _playback(data, labels, points, title, prefix):
    import plotly.graph_objects as go
    figure = go.Figure(data=data[0], frames=[go.Frame(name=str(k),data=traces) for k,traces in enumerate(data)])
    lo, hi = points.min(axis=0)-1, points.max(axis=0)+1
    scene = {f"{name}axis": dict(title=f"{name} (Å)", range=[lo[k], hi[k]])
             for k, name in enumerate("xyz")}
    controls = dict(mode="immediate", transition=dict(duration=0))
    figure.update_layout(title=title, template="plotly_white", height=610,
        scene=dict(**scene, aspectmode="data", camera=dict(eye=dict(x=1.4, y=-1.6, z=0.75))),
        margin=dict(l=10, r=10, t=45, b=15), legend=dict(orientation="h", y=1.03),
        sliders=[dict(currentvalue=dict(prefix=prefix), pad=dict(t=12), steps=[
            dict(label=label, method="animate", args=[[str(k)], dict(**controls, frame=dict(duration=0, redraw=True))])
            for k, label in enumerate(labels)])],
        updatemenus=[dict(type="buttons", direction="left", x=0, y=0.04, buttons=[
            dict(label="Play", method="animate", args=[None, dict(**controls, fromcurrent=True, frame=dict(duration=110, redraw=True))]),
            dict(label="Pause", method="animate", args=[[None], dict(**controls, frame=dict(duration=0, redraw=False))])])])
    return figure
