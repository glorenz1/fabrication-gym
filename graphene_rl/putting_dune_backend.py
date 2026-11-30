"""A fixed-focus kinetic Monte Carlo dwell with verified atomistic realizations."""

import numpy as np
from .putting_dune_adapter import neighborhood, upstream_rates, map_rates, worker_interpreter, REVISION
from .experimental_stem_backend import realize
from .experimental_transition_model import competing, electrons


def applicability(env):
    if env.config.dune_release == "experimental":
        return "no independently validated Putting Dune experimental checkpoint"
    if np.count_nonzero(env.species == 14) != 1 or not env.structure.intact:
        return "requires an intact single-Si configuration"
    if env.structure.coordination[env.species == 14].item() != 3:
        return "requires a threefold silicon site"
    if env.beam_keV != 60:
        return "this benchmark uses fixed-normal 60 keV"
    if env.config.dune_rate_provider == "upstream" and worker_interpreter() is None:
        return "missing executable upstream worker; configure PUTTING_DUNE_PYTHON"
    return None


def perform(env, cmd):
    cfg = env.config
    dwell = cmd["dose"] * cfg.probe.dwell_s_per_unit
    si = cmd["atom"]
    c = int(np.argsort(env.structure.site)[cmd["aim"]])
    focus = env.md["unwrapped"][c].copy()
    focus[:2] += cfg.stem_focus_offset_A
    cmd["focus"] = focus.tolist()
    reason = applicability(env)
    ledger = dict(
        release=cfg.dune_release,
        rate_function=cfg.dune_prior if cfg.dune_release == "prior" else None,
        revision=REVISION, provider=cfg.dune_rate_provider,
        requested_s=dwell,
        delivered_s=0.0,
        events=[],
        supported=reason is None,
        reason=reason,
        focus_A=cmd["focus"],
        realization_success=None,
        initial_si_site=int(env.structure.site[si]),
        damage_probability=None,
    )
    cmd["putting_dune"] = ledger
    if reason:
        return "unsupported Putting Dune action"
    elapsed = 0.0
    while elapsed < dwell:
        ids, n, x = neighborhood(env, si, focus)
        predict = map_rates if cfg.dune_rate_provider == "distance_formula_v1" else upstream_rates
        try:
            rates = predict(cfg.dune_prior, n, x)
        except RuntimeError as error:
            ledger.update(supported=False, reason=str(error), delivered_s=elapsed)
            return "unsupported Putting Dune action"
        total = rates.sum()
        if elapsed == 0:
            ledger.update(
                initial_neighbor_ids=ids.tolist(),
                rates_per_s=rates.tolist(),
                first_event_probabilities=competing(rates, dwell).tolist(),
            )
        wait = env.np_random.exponential(1 / total) if total > 0 else np.inf
        if elapsed + wait > dwell:
            elapsed = dwell
            break
        elapsed += wait
        atom = int(env.np_random.choice(ids, p=rates / total))
        event = dict(
            time_s=elapsed,
            carbon_id=atom,
            si_id=si,
            from_site=int(env.structure.site[si]),
            to_site=int(env.structure.site[atom]),
            rates_per_s=rates.tolist(),
            neighbor_ids=ids.tolist(),
        )
        ledger["events"].append(event)
        previous = env.engine, env.md, env.structure
        try:
            ok, why = realize(env, si, atom)
            if ok:
                minimized, product = env.md, env.structure
                trace = env.engine.advance(4, phase="Unbiased product hold")
                snapshots = [(f, env._structure_at(f["unwrapped"])) for f in trace]
                ok = all(
                    st.intact
                    and not st.collision
                    and np.array_equal(st.site, product.site)
                    for _, st in snapshots
                )
                why = None if ok else "product lost geometry during force-free hold"
        except (ValueError, FloatingPointError, OverflowError) as e:
            ok, why = False, str(e)
        event.update(realized=ok, reason=why)
        ledger.update(realization_success=ok, delivered_s=elapsed)
        if not ok:
            env.engine, env.md, env.structure = previous
            ledger.update(
                reason=why,
                final_si_site=int(env.structure.site[si]),
                incident_electrons=electrons(cfg.probe.current_pA, elapsed),
            )
            return "Putting Dune realization failed"
        env._append(
            minimized,
            "Prior-sampled hop · JAX MD minimized product",
            cmd,
            env.zero,
            product,
        )
        for frame, st in snapshots:
            env.md, env.structure = frame, st
            env.steps_md += 1
            env._append(frame, "Unbiased product hold", cmd, env.zero, st)
    ledger.update(
        delivered_s=elapsed,
        final_si_site=int(env.structure.site[si]),
        incident_electrons=electrons(cfg.probe.current_pA, elapsed),
    )
    env.prehold_site = env.structure.site.copy()
    env.hold_ok = np.array(
        [env._geometry_ok(g, env.structure, env.md) for g in env.goals]
    )
    env._append(env.md, "Prior dwell endpoint", cmd, env.zero, env.structure)
    return "Putting Dune dwell endpoint"
