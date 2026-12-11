"""Event-driven frozen-state beam exposure. Elapsed beam-on time is distinct from MD time."""

from dataclasses import asdict
from zipfile import BadZipFile

import numpy as np
from scipy.constants import elementary_charge

from fabrication_gym.physics.units import FS
from .beam_transition_model import CollisionContext, EVENTS
from fabrication_gym.physics.atomic_motion import AtomicMotion
from .collision_response import AXIS, classify, endpoint, next_hit, temperature
from fabrication_gym.physics.probe import ElasticCollisions


def irradiate(dwell_s, current_pA, rng, rates, respond):
    """Recompute competing atom hazards after each accepted response. Stop at unknown products."""
    if not np.isfinite([dwell_s, current_pA]).all() or min(dwell_s, current_pA) < 0:
        raise ValueError("Nonnegative finite dose required")
    elapsed = 0.0
    events = []
    while elapsed < dwell_s:
        wait, atom = next_hit(rates(), dwell_s - elapsed, rng)
        elapsed += wait
        if atom is None:
            elapsed = dwell_s
            break
        result = respond(atom)
        events.append(dict(result, beam_on_s=elapsed, atom=atom))
        if not result["supported"] or result.get("stop"):
            break
    return dict(
        requested_s=dwell_s,
        delivered_s=elapsed,
        expected_electrons=elapsed * current_pA * 1e-12 / elementary_charge,
        events=events,
        complete=bool(elapsed >= dwell_s),
    )


def apply_product(env, path, context, outcome):
    """Accept only an identity-matched recorded response with a verified final 16 fs hold.

    This conservative adapter supports replay at a matching initial condition. It does
    not graft a trajectory onto a new neighborhood. Install the endpoint atomically.
    """
    if path is None:
        return False
    expected = {
        "correct_exchange": "verified Si–C exchange",
        "buckling_inversion": "buckling inversion",
        "rearrangement": "other rearrangement",
        "ejection": "atom ejection",
        "bond_damage": "bond damage",
    }
    with np.load(path, allow_pickle=False) as a:
        if (
            not np.array_equal(a["species"], env.species)
            or not np.array_equal(a["atom_ids"], env.lattice.ids)
            or not np.array_equal(a["pbc"], env.lattice.pbc)
            or not np.allclose(a["box"], env.lattice.box, rtol=0, atol=1e-9)
        ):
            return False
        x, v, t = a["unwrapped"], a["velocities"], a["time_fs"]
        if (
            len(t) < 4
            or not np.isfinite(t).all()
            or t[0] != t[1]
            or np.any(np.diff(t[1:]) <= 0)
            or not np.isfinite(x).all()
            or not np.isfinite(v).all()
            or not np.isfinite(a["forces"]).all()
            or not np.isfinite(a["potential_eV"]).all()
            or not np.isfinite(a["kinetic_eV"]).all()
            or not np.allclose(
                env.lattice.delta(x[0] - env.md["unwrapped"]), 0, rtol=0, atol=1e-8
            )
            or not np.allclose(v[0], env.md["velocities"], rtol=0, atol=1e-9)
        ):
            return False
        dv = v[1] - v[0]
        hit = context.struck_atom
        if np.any(np.linalg.norm(np.delete(dv, hit, axis=0), axis=1) > 1e-10):
            return False
        impulse = dv[hit]
        length = np.linalg.norm(impulse)
        work = env.mass[hit] * FS**2 * np.dot(impulse, v[0, hit] + impulse / 2)
        if (
            length == 0
            or abs(work - context.work_eV) > 1e-6
            or not np.allclose(
                impulse / length, context.recoil_direction, atol=1e-6, rtol=0
            )
        ):
            return False
        hold = np.flatnonzero(t >= t[-1] - 16)
        if (
            len(hold) < 2
            or abs(t[hold[0]] - (t[-1] - 16)) > 1e-8
            or max(np.diff(t[hold])) > 2.000001
        ):
            return False
        states = [
            endpoint(
                env.lattice,
                env.species,
                (env.md, env.structure),
                dict(unwrapped=x[i], velocities=v[i]),
                env.initial["unwrapped"],
            )
            for i in hold
        ]
        label = classify(states, complete=True, initial_sites=env.structure.site)
        intended = [context.silicon_id, context.focus_carbon]
        if label != expected[outcome] and not (
            outcome == "rearrangement" and label == "verified Si–C exchange"
        ):
            return False
        if label == "verified Si–C exchange" and (
            (intended in states[-1]["exchanges"]) != (outcome == "correct_exchange")
        ):
            return False
        final = env.md["unwrapped"] + x[-1] - x[0]
        structure = env._structure_at(final)
        if (
            np.any(structure.site[env.locked] != env.initial_sites[env.locked])
            or structure.collision
        ):
            return False
        goal_hold = np.ones(len(env.goals), bool)
        for i in hold:
            xyz = env.md["unwrapped"] + x[i] - x[0]
            st = env._structure_at(xyz)
            check = dict(unwrapped=xyz, time_fs=env.md["time_fs"])
            goal_hold &= [env._geometry_ok(g, st, check) for g in env.goals]
        engine = AtomicMotion(
            final, env.species, env.lattice.box, env.engine.config, velocities=v[-1]
        )
        engine.time_fs = env.md["time_fs"]
        frame = engine.snapshot()
    env.engine, env.md, env.structure = engine, frame, structure
    env.hold_ok = goal_hold
    env.prehold_site = structure.site.copy() if structure.intact else None
    return True


def perform(env, cmd):
    probe = env.config.probe
    model = env.beam_model
    si, site = cmd["atom"], cmd["aim"]
    carbon = int(np.flatnonzero(env.structure.site == site).item())
    focus = (
        env.md["positions"][carbon] if env.config.surrogate_recenter else env.aims[site]
    ).copy()
    xmin = np.sin(np.deg2rad(probe.min_angle_deg) / 2) ** 2
    scatter = None

    def rates():
        nonlocal scatter
        scatter = ElasticCollisions(
            env.beam_keV, AXIS, env.mass, env.species, env.md["velocities"]
        )
        cross = scatter.cross_section(xmin)
        flux, _ = probe.flux(
            env.md["positions"], focus, AXIS, env.lattice.box, env.lattice.pbc, cross
        )
        return flux * cross

    def respond(atom):
        x, phi = scatter.sample_angles(env.np_random, atom, xmin)
        dv = scatter.impulse(atom, x, phi)
        unit = dv / np.linalg.norm(dv)
        vel = env.md["velocities"]
        pos = env.md["positions"]
        work = env.mass[atom] * FS**2 * np.dot(dv, vel[atom] + 0.5 * dv)
        context = CollisionContext(
            len(pos),
            si,
            int(env.structure.site[si]),
            carbon,
            atom,
            int(env.species[atom]),
            int(env.structure.coordination[si]),
            float(env.structure.height[si]),
            float(np.linalg.norm(env.lattice.delta(pos[atom] - pos[si]))),
            float(work),
            tuple(unit),
            tuple(vel[atom]),
            env.beam_keV,
            tuple(env.lattice.delta(focus - pos[atom])),
            temperature(vel, env.mass),
        )
        pred = model.predict(context)
        entry = dict(
            context=asdict(context),
            dv_A_fs=dv.tolist(),
            cm_x=x,
            cm_phi_rad=phi,
            supported=pred.supported,
            reason=pred.reason,
            probabilities=pred.probabilities,
            intervals=pred.intervals,
            outcome=None,
        )
        if pred.supported:
            outcome = env.np_random.choice(EVENTS, p=pred.probabilities)
            entry["outcome"] = str(outcome)
            if outcome != "no_change":
                path = model.product(context, outcome)
                try:
                    accepted = apply_product(env, path, context, outcome)
                except (
                    OSError,
                    BadZipFile,
                    KeyError,
                    IndexError,
                    ValueError,
                    FloatingPointError,
                ) as err:
                    entry.update(
                        supported=False, reason=f"product verification failed: {err}"
                    )
                    return entry
                if not accepted:
                    entry.update(
                        supported=False, reason="no matching verified product geometry"
                    )
                else:
                    entry.update(
                        product=str(path), stop=outcome in ("bond_damage", "ejection")
                    )
        return entry

    ledger = irradiate(
        cmd["dose"] * probe.dwell_s_per_unit,
        probe.current_pA,
        env.np_random,
        rates,
        respond,
    )
    cmd.update(focus=focus.tolist(), surrogate=ledger, model_version=model.version)
    env._append(env.md, "Beam surrogate endpoint", cmd, env.zero)
    if ledger["events"] and not ledger["events"][-1]["supported"]:
        return "unsupported collision response"
    return "surrogate exposure"
