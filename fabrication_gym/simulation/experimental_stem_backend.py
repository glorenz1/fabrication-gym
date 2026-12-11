"""Experimental endpoint sampling with explicit applicability and a separate atomistic realization."""

from dataclasses import replace
from pathlib import Path
import hashlib
import json
import numpy as np
from .experimental_transition_model import EndpointModel, electrons
from fabrication_gym.physics.atomic_motion import AtomicMotion

CHECKS = {
    "test_groups",
    "validation_groups",
    "test_actions",
    "event_counts",
    "interval",
    "calibration",
    "likelihood",
    "independent_label_verification",
}


class ExperimentalSTEM:
    def __init__(self, path=None):
        path = Path(path) if path is not None else None
        self.digest = None
        self.model = None
        self.released = False
        self.bond_range = None
        self.version = "no experimentally released model"
        if path is not None:
            if not path.is_file():
                raise FileNotFoundError(f"Missing user-supplied STEM model: {path}")
            raw = path.read_bytes()
            data = json.loads(raw)
            self.digest = hashlib.sha256(raw).hexdigest()
            self.version = data["version"]
            if self.version != "ornl-stem-endpoint-v1":
                raise ValueError("Unknown STEM model artifact")
            self.model = EndpointModel(**data["model"])
            self.bond_range = data["domain"].get("projected_bond_range_A")
            self.released = data.get("released") is True and all(
                data["checks"].get(key) is True for key in CHECKS
            )

    def applicability(self, env, cmd):
        cfg = env.config
        if cfg.probe.current_pA != 90 or env.beam_keV != 60:
            return "requires nominal 90 pA and 60 keV"
        if np.count_nonzero(env.species == 14) != 1 or not env.structure.intact:
            return "requires intact single-Si graphene"
        si = cmd["atom"]
        ring = np.flatnonzero(env.structure.graph[si])
        if len(ring) != 3 or np.any(env.species[ring] != 6):
            return "requires three carbon neighbors"
        if cmd["dose"] * cfg.probe.dwell_s_per_unit != 5:
            return "only the 5 s dwell is represented"
        if np.linalg.norm(cfg.stem_focus_offset_A) > 0.35:
            return "outside the near-carbon positional domain"
        if self.bond_range:
            p = env.md["unwrapped"]
            lengths = np.linalg.norm(env.lattice.delta(p[ring] - p[si])[:, :2], axis=1)
            if lengths.min() < self.bond_range[0] or lengths.max() > self.bond_range[1]:
                return "projected local bonds outside the fitted range"
        if not self.released:
            return "experimental calibration did not pass the held-out release criteria"
        return None


def realize(env, si, carbon, *, diagnostic=None):
    """Approximate discrete 2D site exchange followed by force-based minimization. No transit frames."""
    if diagnostic is not None:
        sites = env.structure.site.copy()
        sites[[si,carbon]] = sites[[carbon,si]]
        diagnostic.update(atom_ids=env.lattice.ids.tolist(), species=env.species.tolist(),
                          masses_u=env.mass.tolist(), cell_A=env.lattice.box.tolist(),
                          initial_sites=env.structure.site.tolist(), expected_sites=sites.tolist(),
                          pre_x_A=env.md["unwrapped"].tolist(), pre_v_A_fs=env.md["velocities"].tolist(),
                          minimizer=env.engine.config.minimizer, proposed_pair=[int(si),int(carbon)])
    if env.locked[si] or env.locked[carbon]:
        return False, "protected product"
    before = env.structure.site.copy()
    expected = before.copy()
    expected[[si, carbon]] = before[[carbon, si]]
    x = env.md["unwrapped"].copy()
    d = env.lattice.delta(x[carbon] - x[si])
    x[si, :2] += d[:2]
    x[carbon, :2] -= d[:2]
    if diagnostic is not None:
        diagnostic["projected_x_A"] = x.tolist()
    candidate = AtomicMotion(
        x,
        env.species,
        env.lattice.box,
        replace(env.engine.config, temperature_K=0),
        relax=True,
        velocities=np.zeros_like(x),
    )
    candidate.time_fs = env.md["time_fs"]
    md = candidate.snapshot()
    st = env._structure_at(md["unwrapped"])
    if diagnostic is not None:
        graph = env.lattice.adj[np.ix_(expected,expected)]
        diagnostic.update(minimum_x_A=md["unwrapped"].tolist(), minimum_force_eV_A=md["forces"].tolist(),
                          minimum_eV=md["potential_eV"], registered_sites=st.site.tolist(),
                          missing_bonds=np.argwhere(np.triu(graph & ~st.graph,1)).tolist(),
                          extra_bonds=np.argwhere(np.triu(st.graph & ~graph,1)).tolist())
    if (
        not st.intact
        or st.collision
        or not np.array_equal(st.site, expected)
        or not np.isfinite(md["potential_eV"])
        or not np.isfinite(md["forces"]).all()
    ):
        return False, "relaxed product failed reciprocal registration or topology"
    env.engine, env.md, env.structure = candidate, md, st
    return True, None


def perform(env, cmd):
    cfg = env.config
    si = cmd["atom"]
    carbon = int(np.argsort(env.structure.site)[cmd["aim"]])
    p = env.md["unwrapped"]
    focus = p[carbon].copy()
    focus[:2] += cfg.stem_focus_offset_A
    cmd["focus"] = focus.tolist()
    dwell = cmd["dose"] * cfg.probe.dwell_s_per_unit
    ledger = dict(
        requested_s=dwell,
        delivered_s=0.0,
        incident_electrons=0.0,
        focus_A=cmd["focus"],
        sampling="conditional experimental endpoint",
        sampled_outcome=None,
        sampled_atom=None,
        realization_success=None,
        realization="discrete projected-site exchange and Tersoff relaxation",
        damage_probability=None,
    )
    cmd["experimental"] = ledger
    reason = env.stem_model.applicability(env, cmd)
    ledger.update(supported=reason is None, reason=reason)
    if reason:
        return "unsupported experimental action"
    ring = np.flatnonzero(env.structure.graph[si])
    neighbors = env.lattice.delta(p[ring] - p[si])[:, :2]
    beam = env.lattice.delta(focus - p[si])[:2]
    prob = env.stem_model.model.predict(beam, neighbors, dwell)
    result = int(env.np_random.choice(4, p=prob))
    ledger.update(
        delivered_s=dwell, incident_electrons=electrons(cfg.probe.current_pA, dwell)
    )
    if result:
        struck = int(ring[result - 1])
        ledger.update(
            sampled_outcome="intended" if struck == carbon else "unintended",
            sampled_atom=struck,
        )
        try:
            ok, why = realize(env, si, struck)
        except (ValueError, FloatingPointError, OverflowError) as exc:
            ok, why = False, str(exc)
        ledger.update(realization_success=ok, reason=why)
        if not ok:
            return "experimental realization failed"
    else:
        ledger.update(sampled_outcome="no observed movement", realization_success=True)
    env.prehold_site = env.structure.site.copy()
    env.hold_ok = np.array(
        [env._geometry_ok(g, env.structure, env.md) for g in env.goals]
    )
    env._append(env.md, "Sampled experimental endpoint", cmd, env.zero)
    return "experimental endpoint"


def experimental_action_mask(wrapper):
    """Compact, deterministic support mask. Structural validity is available via legal_action_mask()."""
    env = wrapper.unwrapped
    if env.mode != "experimental_stem":
        raise ValueError("Requires an experimental STEM environment")
    out = np.zeros(wrapper.action_space.n, bool)
    if not env.stem_model.released:
        return out
    for idx in np.flatnonzero(wrapper.legal_action_mask()):
        out[idx] = (
            env.stem_model.applicability(env, env._decode(wrapper.action(int(idx))))
            is None
        )
    return out
