"""Display geometry for recorded fabrication commands. Distances are in Å."""
import numpy as np
import plotly.graph_objects as go


BEAM_COLOR = "#c34236"
RECOIL_COLOR = "#d37819"
RECOIL_SCALE_FS = 24.0


def _arrow(start, end, color, name, hover, head_length):
    """Line plus a tip-anchored arrowhead, sharing a single legend toggle."""
    shaft = np.empty((0, 3))
    tip = vector = shaft
    if start is not None:
        delta = end - start
        length = np.linalg.norm(delta)
        if length > 0:
            shaft = np.stack((start, end))
            tip = shaft[-1:]
            vector = (delta * min(head_length / length, 0.4))[None, :]
    return [
        go.Scatter3d(x=shaft[:, 0], y=shaft[:, 1], z=shaft[:, 2], mode="lines",
                     line=dict(color=color, width=3), name=name, legendgroup=name,
                     hovertemplate=hover + "<extra></extra>"),
        go.Cone(x=tip[:, 0], y=tip[:, 1], z=tip[:, 2], u=vector[:, 0], v=vector[:, 1], w=vector[:, 2],
                anchor="tip", sizemode="raw", sizeref=1.6, colorscale=[[0, color], [1, color]],
                showscale=False, legendgroup=name, showlegend=False, name=name,
                hovertemplate=hover + "<extra></extra>"),
    ]


class BeamGeometry:
    """A ray envelope at the configured convergence half-angle around a propagation axis."""

    def __init__(self, direction, convergence_mrad):
        direction = np.asarray(direction, dtype=float)
        self.axis = direction / np.linalg.norm(direction)
        dx, dy, dz = self.axis
        radial = np.hypot(dx, dy)
        self.theta_deg = float(np.degrees(np.arctan2(radial, dz)))
        self.phi_deg = float(np.degrees(np.arctan2(dy, dx)) % 360) if radial else None
        azimuth = "undefined (normal incidence)" if self.phi_deg is None else f"{self.phi_deg:.3g}° (+x toward +y)"
        self.caption = (f"Beam tilt θ = {self.theta_deg:.3g}° from +z · azimuth φ = {azimuth} · "
                        f"convergence half-angle α = {convergence_mrad:g} mrad")
        slope = np.tan(convergence_mrad / 1000)
        # A finite display length. Shorten very wide cones to keep the specimen visible.
        length = min(6., 2. / slope) if slope > 0 else 6.
        self.upstream = -length * self.axis
        u = np.cross(self.axis, np.eye(3)[np.argmin(abs(self.axis))])
        u /= np.linalg.norm(u)
        v = np.cross(self.axis, u)
        angles = np.arange(32) * (2 * np.pi / 32)
        self.rim = (self.upstream + length * slope * (np.cos(angles)[:, None] * u
                    + np.sin(angles)[:, None] * v)) if slope > 0 else np.empty((0, 3))

    def traces(self, focus):
        base = None if focus is None else focus + self.upstream
        axis = _arrow(base, focus, BEAM_COLOR, "Incident axis", self.caption, 1.0)
        vertices = np.empty((0, 3))
        if focus is not None and len(self.rim):
            vertices = np.vstack((focus, focus + self.rim))
        ring = np.arange(1, len(vertices))
        envelope = go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                             i=np.zeros_like(ring), j=ring, k=np.roll(ring, -1),
                             color="#e47d70", opacity=0.4, showscale=False, showlegend=True,
                             name="Convergence cone", legendgroup="Convergence cone",
                             hovertemplate="Schematic ray envelope<br>" + self.caption + "<extra></extra>")
        circle = vertices[np.r_[ring, ring[:1]]]
        rim = go.Scatter3d(x=circle[:, 0], y=circle[:, 1], z=circle[:, 2], mode="lines",
                           line=dict(color="#cd766b", width=1.5), showlegend=False,
                           legendgroup="Convergence cone", name="Convergence rim", hoverinfo="skip")
        return [*axis, envelope, rim]


def recorded_recoil(frame):
    # Each impulse frame snapshots the command immediately after appending that hit.
    # Ordinary MD frames can carry the same hit history and must not redisplay it.
    if frame["phase"] in ("screened elastic scattering", "controlled recoil"):
        for hit in reversed((frame["command"] or {}).get("impulses", [])):
            if hit["time_fs"] == frame["time_fs"]:
                return hit
    return None


def recoil_traces(hit, xyz, name):
    start = end = None
    hover = name
    if hit is not None:
        start = xyz[hit["atom"]]
        dv = np.array(hit["dv_A_fs"])
        end = start + RECOIL_SCALE_FS * dv
        hover = (f"{name} · atom {hit['atom']} · ΔK {hit['energy_eV']:+.3f} eV<br>"
                 f"Δv = ({dv[0]:+.4f}, {dv[1]:+.4f}, {dv[2]:+.4f}) Å/fs<br>"
                 f"Arrow length = |Δv| × {RECOIL_SCALE_FS:g} fs")
    return _arrow(start, end, RECOIL_COLOR, name, hover, 0.85)


def event_caption(frame, mode):
    hit = recorded_recoil(frame)
    if hit is not None:
        kind = "Sampled recoil" if frame["phase"] == "screened elastic scattering" else "Controlled recoil"
        return f"{kind} · atom {hit['atom']} · ΔK {hit['energy_eV']:+.3f} eV"
    event = frame["event"]
    if mode == "guided_motion" and event == "verified reciprocal exchange":
        return event + " · artificially guided"
    if mode == "impact_motion" and "changes" in frame:
        n = len(frame["changes"]["exchanges"])
        return event + f" · {n} verified exchange" + ("" if n == 1 else "s")
    return event
