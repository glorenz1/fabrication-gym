"""Fixed-focus kinetic Monte Carlo on three C neighbors of one substitutional Si."""
from fabrication_gym.evaluation.provenance import INTERACTING, INDEPENDENT_MODES, HYBRID_THREE, HYBRID_MODES, HYBRID_MULTI, RATE_MODES
import numpy as np
from .collision_response import next_hit
from .experimental_stem_backend import realize
from .experimental_transition_model import electrons
from fabrication_gym.physics.literature_rates import site_hazards

MODE = "literature_beam_v1"
PRODUCT = "Rate-sampled exchange · minimized endpoint"


def applicability(env):
    if env.modeled_knock_on:
        return "post-knock-on structure unresolved"
    if not 55 <= env.beam_keV <= 60:
        return "released research domain is 55–60 keV"
    if env.mode == INTERACTING:
        from fabrication_gym.physics.interacting_si import domain
        return domain(env)
    if env.mode in INDEPENDENT_MODES:
        return independent_domain(env)
    if not env.structure.intact or env.structure.collision or np.count_nonzero(env.species == 14) != 1:
        return "requires intact monolayer with one isolated substitutional Si"
    si = np.flatnonzero(env.species == 14)[0]
    ring = np.flatnonzero(env.structure.graph[si])
    if len(ring) != 3 or np.any(env.species[ring] != 6) or np.any(env.structure.coordination[ring] != 3):
        return "requires three threefold-coordinated carbon neighbors"
    return None


def independent_domain(env):
    """Check every pair and ring on the periodic specimen before further irradiation."""
    st = env.structure
    silicon = np.flatnonzero(env.species == 14)
    expected = 3 if env.mode == HYBRID_THREE else 2
    if not st.intact or st.collision or len(silicon) != expected:
        return ("requires three substitutional Si in an intact monolayer" if expected == 3 else
                "requires two substitutional Si in an intact monolayer")
    rings = st.graph[silicon]
    if np.any(rings.sum(axis=0) > 1):
        return "two Si share a carbon channel"
    ring = rings.any(axis=0)
    if not np.all(rings.sum(axis=1)==3) or np.any(env.species[ring]!=6) or np.any(st.coordination[ring]!=3):
        return ("requires three disjoint threefold carbon rings" if expected == 3 else
                "requires two disjoint threefold carbon rings")
    x = env.md["positions"]
    for i, a in enumerate(silicon):
        for b in silicon[i+1:]:
            if env.lattice.hops[st.site[a], st.site[b]] < env.config.independent_min_hops:
                return "dopant separation outside configured periodic graph domain"
            if min(env.lattice.box[:2]) < 12 or np.linalg.norm(env.lattice.delta(x[a]-x[b])[:2]) < 8:
                return "periodic image or lateral dopant separation outside research domain"
    for si in silicon:
        lengths = np.linalg.norm(env.lattice.delta(x[st.graph[si]]-x[si]),axis=1)
        if np.any((lengths<1.50)|(lengths>2.0)) or not .25 <= abs(st.height[si]) <= 1.35:
            return "local bond or buckling geometry outside research domain"
    return None


def channels(env):
    """One row per illuminated carbon, in persistent-ID order within each Si ring."""
    owners, atoms = np.nonzero(env.structure.graph[env.species==14])
    return np.flatnonzero(env.species==14)[owners], atoms


def realize_and_hold(env, si, atom, *, diagnostic=None):
    """Commit one reciprocal product only after minimization and four unbiased steps."""
    original = env.engine, env.md, env.structure
    try:
        ok, why = (realize(env, si, atom) if diagnostic is None else
                   realize(env, si, atom, diagnostic=diagnostic))
        if not ok:
            return None, why
        product = env.md, env.structure
        frames = env.engine.advance(4, phase="Unbiased product hold")
        hold = [(f, env._structure_at(f["unwrapped"])) for f in frames]
        for frame, st in hold:
            if (not st.intact or st.collision or not np.array_equal(st.site, product[1].site)
                    or not all(np.isfinite(frame[k]).all() for k in
                               ("unwrapped","velocities","forces","potential_eV","kinetic_eV"))):
                if diagnostic is not None:
                    diagnostic.update(hold_time_fs=frame["time_fs"], hold_sites=st.site.tolist(),
                                      hold_x_A=frame["unwrapped"].tolist(), hold_collision=st.collision)
                env.engine, env.md, env.structure = original
                return None, "failed force-free product verification"
        return (product, hold), None
    except (ValueError, FloatingPointError, OverflowError, RuntimeError) as error:
        env.engine, env.md, env.structure = original
        if env.mode in HYBRID_MODES and not isinstance(error,ValueError):
            raise
        if isinstance(error,RuntimeError):
            raise
        return None, str(error)


def perform(env, cmd):
    cfg=env.config
    dwell=cmd["dose"]*cfg.probe.dwell_s_per_unit
    focus=np.array(cmd["focus"])
    intended=cmd["atom"] if cfg.relative_beam else int(np.argsort(env.structure.site)[cmd["aim"]])
    if cfg.relative_beam is None:
        focus=env.md["positions"][intended].copy()
        cmd["focus"]=focus.tolist()
    ledger=dict(model=env.mode,domain=("three separate Si-neighbor carbon rings only" if env.mode == HYBRID_THREE else "two separate Si-neighbor carbon rings only" if env.mode == HYBRID_MULTI
                                     else "three Si-neighbor carbon channels only"),requested_s=dwell,
                delivered_s=0.,incident_electrons=0.,supported=True,events=[],realization_success=None,
                modeled_knock_on=False,other_damage_probability=None,intended_carbon_id=intended)
    cmd["literature"]=ledger
    interacting = env.mode == INTERACTING
    if interacting:
        from fabrication_gym.physics.interacting_si import describe_channels, descriptor, hazard_table, neighborhoods
        ledger.update(domain="intact substitutional Si neighborhoods",
                      interaction_scenario=cfg.interaction_scenario, branching="equal exchange shares per carbon",
                      interaction_registry="interaction_parameters.json")
    elapsed=0.
    while elapsed < dwell:
        why=applicability(env)
        if not why:
            if interacting:
                context = neighborhoods(env)
                owners,ids,rates = hazard_table(env,focus,context)
                if env.record:
                    ledger.setdefault("conditional_environments",[]).append(
                        dict(start_s=elapsed,channels=describe_channels(env,context)))
            else:
                owners,ids=channels(env)
            if elapsed==0 and intended not in ids:
                why=("anchor must be in an eligible carbon ring" if interacting or env.mode in INDEPENDENT_MODES
                     else "anchor must be one of the three Si-neighbor carbon atoms")
        if why:
            ledger.update(supported=False,reason=why)
            return "unsupported literature action"
        if not interacting:
            rates=site_hazards(cfg.probe,env.md["positions"][ids],focus,env.lattice.box,
                           env.lattice.pbc,env.beam_keV,cfg.literature_distribution)
        if cfg.background_damage:
            from fabrication_gym.physics.background_damage import background_rates, sample_with_background
            ring_count=len(ids)
            background, extra = background_rates(env,focus)
            ids = np.concatenate((ids,background))
            owners = np.concatenate((owners,np.full(len(background),-1,dtype=int)))
            rates = np.concatenate((rates,extra))
            if not ledger["events"]:
                ledger.update(background_damage_model=cfg.background_damage,pristine_like_carbon_ids=background.tolist(),
                              domain="eligible Si neighbors and pristine-like threefold carbon")
        if not ledger["events"]:
            if interacting:
                ledger.update(initial_owner_ids=owners.tolist(),
                              carbon_classes={int(c):k for c,(_,k) in context.items()})
            ledger.update(initial_rates_s=rates.tolist(),initial_neighbor_ids=ids.tolist())
        if cfg.rejection_diagnostics:
            before_draw = env.np_random.bit_generator.state
        if cfg.background_damage:
            wait,choice=sample_with_background(rates,ring_count,dwell-elapsed,env.np_random)
        else:
            wait,choice=next_hit(rates.ravel(),dwell-elapsed,env.np_random)
        elapsed=min(dwell,elapsed+wait)
        ledger.update(delivered_s=elapsed,incident_electrons=electrons(cfg.probe.current_pA,elapsed))
        if choice is None:
            break
        index,channel=divmod(choice,2)
        atom=int(ids[index])
        si=int(owners[index]) if owners[index]>=0 else None
        event=dict(time_s=elapsed,si_id=si,carbon_id=atom,from_site=int(env.structure.site[si]) if si is not None else None,
                   to_site=int(env.structure.site[atom]),intended=atom==intended,
                   rates_per_s=rates.tolist(),neighbor_ids=ids.tolist(),realized=None,
                   type="modeled knock-on" if channel else "exchange")
        if interacting:
            if not channel and cfg.relative_beam is None:
                event["intended"] = atom == intended and si == cmd["atom"]
            if atom in context:
                event["local_environment"] = descriptor(env,atom,context)
                event["eligible_si_ids"] = context[atom][0].tolist()
            else:
                event.update(local_environment={"category":"pristine_like"},eligible_si_ids=[])
        ledger["events"].append(event)
        if env.mode in HYBRID_MODES:
            event["category"] = ("modeled carbon knock-on" if channel else
                                 "intended Si-C exchange" if event["intended"] else "unintended Si-C exchange")
            event["owner_si_ids"] = owners.tolist()
            if cfg.background_damage:
                event["channel"] = ("pristine-carbon knock-on" if si is None else
                                    "Si-neighbor knock-on" if channel else "Si-neighbor exchange")
        if interacting:
            if channel:
                category = event["local_environment"]["category"]
                event["channel"] = ("pristine-carbon knock-on" if not event["eligible_si_ids"] else
                                    "shared-carbon knock-on" if len(event["eligible_si_ids"])>1 else
                                    "isolated-Si carbon knock-on" if category=="isolated" else
                                    "interacting-Si carbon knock-on")
            else:
                event["channel"] = "Si-C exchange"
        if channel:
            ledger["modeled_knock_on"]=True
            if env.mode in HYBRID_MODES:
                from .hybrid_products import realize_vacancy, vacancy_input
                try:
                    product = realize_vacancy(env, si, atom)
                except (ValueError, FloatingPointError, OverflowError, RuntimeError, np.linalg.LinAlgError) as err:
                    product = vacancy_input(env,si,atom)
                    product.update(reason=str(err),failure_kind="failed structural realization"
                                   if isinstance(err,ValueError) else "numerical failure")
                env.terminal_damage_product = product
                event.update(realized=product["verified"], realization=product["classification"],
                             reason=product.get("reason"), vacancy_site=product["removed_site"])
                ledger["realization_success"] = product["verified"]
                env._append(env.md,"Sampled knock-on · pre-removal specimen",cmd,env.zero)
            else:
                env._append(env.md,"Sampled knock-on · unresolved product",cmd,env.zero)
            return "modeled knock-on"
        diagnostic = None
        try:
            if cfg.rejection_diagnostics:
                diagnostic = dict(rng_before_draw=before_draw,rng_at_realization=env.np_random.bit_generator.state)
                result,why = realize_and_hold(env,si,atom,diagnostic=diagnostic)
            else:
                result,why=realize_and_hold(env,si,atom)
        except (FloatingPointError, OverflowError, RuntimeError) as error:
            if env.mode not in HYBRID_MODES:
                raise
            if diagnostic is not None:
                event["rejected_product"] = diagnostic
            env.unsafe=str(error)
            event.update(realized=False,reason=str(error),failure_kind="numerical failure")
            ledger.update(realization_success=False,reason=str(error))
            return "numerical failure"
        event.update(realized=result is not None,reason=why)
        ledger["realization_success"]=event["realized"]
        if result is None:
            if diagnostic is not None:
                event["rejected_product"] = diagnostic
            ledger["reason"]=why
            return "literature realization failed"
        if env.mode in HYBRID_MODES:
            from .hybrid_products import EXCHANGE
            event.update(realization=EXCHANGE, verification="retained reciprocal sites, intact graph and finite NVE hold",
                         hold_fs=4*cfg.motion.dt_fs)
        (minimum,product),hold=result
        if interacting:
            event["product_si_sites"] = product.site[env.species == 14].tolist()
            event["product_environment"] = descriptor(env,atom) if atom in neighborhoods(env) else None
        env._append(minimum,PRODUCT,cmd,env.zero,product)
        for frame,st in hold:
            env.md,env.structure=frame,st
            env.steps_md+=1
            env._append(frame,"Unbiased product hold",cmd,env.zero,st)
        if interacting or env.mode in INDEPENDENT_MODES:
            why = applicability(env)
            if why:
                event["domain_exit"] = why
                ledger.update(supported=False, reason=why)
                env.prehold_site=env.structure.site.copy()
                return "unsupported literature action"
    env.prehold_site=env.structure.site.copy()
    env._append(env.md,"Literature dwell endpoint",cmd,env.zero,env.structure)
    return "literature dwell endpoint"


def dose_aware_action(env):
    """One-event lookahead for the single-Si research tasks, using observable state only.

    Scores the probability-weighted decrease in graph distance, allowing for beam
    spill onto the other two carbons. A finite action horizon limits opportunities
    to re-aim. Damage is an absorbing cost of one remaining route.
    """
    base=env.unwrapped
    if base.mode not in RATE_MODES or applicability(base) is not None:
        raise ValueError("An applicable single-Si literature task is required")
    cfg=base.config
    if base.mode == INTERACTING:
        from fabrication_gym.physics.interacting_si import hazard_table, neighborhoods
        context = neighborhoods(base)
        owners,ids,_ = hazard_table(base,base.md["positions"][next(iter(context))],context)
    else:
        owners,ids=channels(base)
    si=int(owners[0])
    target=base.goals[0].si_sites[0];site=base.structure.site
    distance=base.graph_hops[site[si],target]
    # A sampled move into a protected atom fails realization and makes no progress.
    progress=np.where(base.locked[ids],0,distance-base.graph_hops[site[ids],target])
    if base.mode == INTERACTING or base.mode in INDEPENDENT_MODES:
        from fabrication_gym.environments.lattice import match
        silicon=np.flatnonzero(base.species==14); sites=site[silicon]
        targets=base.goals[0].si_sites
        distance=match(base.graph_hops,sites,targets)[0]
        gains=[]
        for owner,atom in zip(owners,ids):
            if base.locked[atom] or (base.mode == INTERACTING and (owner < 0 or base.locked[owner])):
                gains.append(0)
                continue
            moved=sites.copy();moved[silicon==owner]=site[atom]
            gains.append(distance-match(base.graph_hops,moved,targets)[0])
        progress=np.array(gains)
    seconds=(cfg.exposure_budget-base.exposure)*cfg.probe.dwell_s_per_unit
    alternatives=[]
    if cfg.relative_beam:
        from fabrication_gym.evaluation.beam_experiment import BeamSetting
        lo,hi=cfg.relative_beam.dwell_bounds_s
        for atom in ids:
            for t in sorted({min(s,hi,seconds) for s in cfg.dose_levels}):
                a=BeamSetting((0,0),t).action(int(atom))
                if t>=lo and base.is_relative_beam_action_legal(a):
                    alternatives.append((a,atom,t))
    else:
        legal=np.flatnonzero(env.legal_action_mask())
        table=env._commands()
        for action in legal:
            _,dest,level,_=table[action]
            atom=int(ids[np.flatnonzero(site[ids]==dest)[0]])
            alternatives.append((int(action),atom,cfg.dose_levels[level]*cfg.probe.dwell_s_per_unit))
    best=None;best_score=-np.inf
    # A focus recurs at each affordable dwell. This table lives for one policy call.
    by_focus={}
    for action,atom,t in alternatives:
        if atom not in by_focus:
            if base.mode == INTERACTING:
                _,_,rates = hazard_table(base,base.md["positions"][atom],context)
            else:
                rates=site_hazards(cfg.probe,base.md["positions"][ids],base.md["positions"][atom],
                               base.lattice.box,base.lattice.pbc,base.beam_keV,cfg.literature_distribution)
            background_risk=0.
            if cfg.background_damage:
                from fabrication_gym.physics.background_damage import background_rates
                background_risk=background_rates(base,base.md["positions"][atom])[1].sum()
            by_focus[atom]=(rates.sum()+background_risk,
                            progress@rates[:,0]-distance*(rates[:,1].sum()+background_risk))
        total,gain=by_focus[atom]
        benefit=0 if total==0 else -np.expm1(-total*t)*gain/total
        score=benefit/max(t,seconds/(cfg.episode_steps-base.steps))
        if score>best_score:
            best,best_score=action,score
    if best is None:raise ValueError("No affordable command")
    return best
