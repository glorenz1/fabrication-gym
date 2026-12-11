"""Terminal reduced-nucleus products of threshold-sampled carbon removal."""
from dataclasses import replace
import numpy as np
from fabrication_gym.physics.geometry import masses
from fabrication_gym.physics.atomic_motion import AtomicMotion
from fabrication_gym.evaluation.structural_analysis import analyze, sheet_translation
from fabrication_gym.evaluation.provenance import INTERACTING, INDEPENDENT_MODES, HYBRID_THREE

VACANCY = "Modeled knock-on vacancy product"
EXCHANGE = "Rate-sampled exchange with atomistic relaxation"


def verify_geometry(env, ids, frame, expected, vacant_site):
    x = np.asarray(frame["unwrapped"])
    fields = ("unwrapped", "positions", "forces", "velocities", "potential_eV", "kinetic_eV")
    if any(np.shape(frame[k]) != (len(ids),3) for k in ("unwrapped","positions","forces","velocities")):
        raise ValueError("Reduced frame must contain one three-vector per surviving atom")
    if any(not np.isfinite(frame[k]).all() for k in fields):
        raise FloatingPointError("Nonfinite vacancy coordinates, force or energy")
    species = env.species[ids]
    # The local defect can move. Register with the surviving majority carbon scaffold.
    shift = sheet_translation(env.lattice, x, env.lattice.positions[expected], species)
    st = analyze(env.lattice, x, species, allow_vacancy=True, site_shift=shift)
    if st.collision or st.detached or np.any(st.coordination == 0):
        raise ValueError("Collision or additional detached nucleus in vacancy product")
    if st.vacant != (vacant_site,) or not np.array_equal(st.site, expected):
        raise ValueError("Surviving nuclei do not uniquely register around the sampled vacancy")
    return st


def pack_frame(frame, phase, ids, st):
    edges = np.argwhere(np.triu(st.graph, 1))
    return dict(phase=phase, time_fs=float(frame["time_fs"]), positions_A=frame["positions"].tolist(),
                unwrapped_A=frame["unwrapped"].tolist(), velocities_A_fs=frame["velocities"].tolist(),
                forces_eV_A=frame["forces"].tolist(), potential_eV=float(frame["potential_eV"]),
                kinetic_eV=float(frame["kinetic_eV"]), coordination=st.coordination.tolist(),
                site_ids=st.site.tolist(), bonds_by_atom_id=ids[edges].tolist())


def vacancy_input(env, si, carbon):
    site = int(env.structure.site[carbon])
    ids = env.lattice.ids[env.lattice.ids != carbon]
    z = env.species[ids]
    cfg = env.engine.config
    return dict(label=VACANCY, classification="unresolved damage product", verified=False,
                   removed_id=carbon, removed_species=6, removed_site=site, si_id=si, active_ids=ids.tolist(),
                   species=z.tolist(), mass_u=env.mass[ids].tolist(), cell_A=env.lattice.box.tolist(),
                   pbc=list(cfg.pbc), backend=cfg.potential, verification_fs=0., frames=[],
                   pre_removal=dict(positions_A=env.md["positions"].tolist(), site_ids=env.structure.site.tolist(),
                                    species=env.species.tolist(), atom_ids=env.lattice.ids.tolist()),
                   reconstruction="Tersoff local minimum; reconstruction is unvalidated")


def realize_vacancy(env, si, carbon):
    product = vacancy_input(env, si, carbon)
    neighbors = np.flatnonzero(env.structure.graph[carbon] & (env.species == 14))
    if si is None and env.mode == INTERACTING and len(neighbors) > 1:
        if env.species[carbon] != 6:
            raise ValueError("Shared knock-on channel requires a carbon")
    elif si is None:
        from fabrication_gym.physics.background_damage import pristine_ids
        if not env.config.background_damage or carbon not in pristine_ids(env):
            raise ValueError("Expected an eligible pristine-like carbon")
    elif env.species[carbon] != 6 or env.species[si] != 14 or not env.structure.graph[si, carbon]:
        raise ValueError("Expected a sampled Si-neighbor carbon")
    site=product["removed_site"]
    ids=np.asarray(product["active_ids"])
    x=env.md["unwrapped"][ids]
    z=env.species[ids]
    cfg=replace(env.engine.config, temperature_K=0, stride=1)
    expected = env.structure.site[ids]
    # Deterministic cold placement/minimization and NVE. The episode RNG is never advanced.
    def engine(relax):
        return AtomicMotion(x, z, env.lattice.box, cfg, seed=0, relax=relax, velocities=np.zeros_like(x))
    try:
        removed = engine(False).snapshot()
        st = verify_geometry(env, ids, removed, expected, site)
        product["frames"].append(pack_frame(removed, "Discrete carbon removal", ids, st))
        reduced = engine(True)
        minimum = reduced.snapshot()
        st = verify_geometry(env, ids, minimum, expected, site)
        product["frames"].append(pack_frame(minimum, "Vacancy energy minimum", ids, st))
        for frame in reduced.advance(4, phase="Unbiased vacancy hold"):
            st = verify_geometry(env, ids, frame, expected, site)
            product["frames"].append(pack_frame(frame, "Unbiased vacancy hold", ids, st))
        product.update(verified=True, classification=VACANCY, verification_fs=float(reduced.time_fs),
                       vacant_sites=list(st.vacant), final_coordination=st.coordination.tolist(),
                       maximum_final_force_eV_A=float(np.linalg.norm(frame["forces"], axis=1).max()))
    except (ValueError, FloatingPointError, OverflowError, RuntimeError, np.linalg.LinAlgError) as err:
        product.update(reason=str(err), failure_kind="numerical failure" if isinstance(err,(FloatingPointError,OverflowError,RuntimeError,np.linalg.LinAlgError)) else "failed structural realization")
    if env.mode == INTERACTING:
        silicon = np.flatnonzero(env.species == 14)
        product["neighbor_si_ids"] = neighbors.tolist()
        product["silicon_coordination_before"] = dict(zip(map(str,silicon),env.structure.coordination[silicon].tolist()))
        if product["verified"]:
            product["silicon_coordination_after"] = dict(zip(map(str,silicon),st.coordination[np.searchsorted(ids,silicon)].tolist()))
    return product


def validate_saved_product(env, product):
    if not isinstance(product, dict):
        raise ValueError("Missing terminal damage product")
    removed = product["removed_id"]
    ids = np.asarray(product["active_ids"])
    if (type(removed) is not int or not 0 <= removed < len(env.species) or env.species[removed] != 6
            or not np.array_equal(ids, np.delete(env.lattice.ids, removed))
            or not np.array_equal(product["species"], env.species[ids])
            or not np.array_equal(product["mass_u"], masses(env.species[ids]))):
        raise ValueError("Inconsistent terminal vacancy identities or masses")
    if (not np.array_equal(product["cell_A"], env.lattice.box)
            or not np.array_equal(product["pbc"], env.lattice.pbc)):
        raise ValueError("Terminal vacancy cell disagrees with checkpoint")
    if product["verified"]:
        if product.get("vacant_sites") != [product["removed_site"]]:
            raise ValueError("Inconsistent terminal vacancy site")
        if len(product["frames"]) != 6 or product["removed_site"] != int(env.structure.site[removed]):
            raise ValueError("Incomplete vacancy verification")
        for f in product["frames"]:
            frame = dict(unwrapped=np.asarray(f["unwrapped_A"]), positions=f["positions_A"], forces=f["forces_eV_A"],
                         velocities=f["velocities_A_fs"], potential_eV=f["potential_eV"], kinetic_eV=f["kinetic_eV"])
            st = verify_geometry(env,ids,frame,env.structure.site[ids],product["removed_site"])
            if not np.array_equal(st.site,f["site_ids"]) or not np.array_equal(st.coordination,f["coordination"]):
                raise ValueError("Saved vacancy geometry disagrees with its verification")


def describe_action(env, old, before, ledger, event, receipt):
    events = ledger.get("events", [])
    category = ("numerical failure" if env.unsafe else "unsupported configuration" if ledger.get("supported") is False
                else "failed structural realization" if ledger.get("realization_success") is False
                else "invalid action" if event=="invalid" else "no structural change")
    if events and category == "no structural change":
        last = events[-1]
        category = ("modeled carbon knock-on" if last["type"]=="modeled knock-on" else
                    "intended Si-C exchange" if last["intended"] else "unintended Si-C exchange")
    product = env.terminal_damage_product
    out = dict(sampled_event=(events[-1]["category"] if events else
                               "no structural change" if ledger.get("supported") and not env.unsafe else None),
               initial_configuration=dict(atom_ids=env.lattice.ids.tolist(), species=env.species.tolist(),
                   mass_u=env.mass.tolist(), positions_A=old["positions"].tolist(), unwrapped_A=old["unwrapped"].tolist(),
                   velocities_A_fs=old["velocities"].tolist(),
                   site_ids=before.site.tolist(), cell_A=env.lattice.box.tolist(), pbc=list(env.lattice.pbc)),
               action_category=category, explicitly_resolved_recoil=False, event_times_s=[r["time_s"] for r in events],
               damage_classification=product["classification"] if product else None,
               realization_method=(VACANCY if product else EXCHANGE if events else None),
               relaxation_protocol="cold energy minimization; four unbiased verification steps per accepted product",
               exchange_hold_fs=receipt["md_end_fs"]-receipt["md_start_fs"],
               vacancy_hold_fs=product["verification_fs"] if product else 0.,
               minimization_physical_duration_fs=None, backend_version=env.mode, independent_dopant_approximation=env.mode in INDEPENDENT_MODES,
               domain_exit_reason=ledger.get("reason") if ledger.get("supported") is False else None)
    if env.mode == INTERACTING:
        out.update(interaction_scenario=env.config.interaction_scenario, resolved_channels="one carbon-level budget across eligible substitutional neighbors",
                   rate_model_provenance="Tripathi isolated windows with hypothetical carbon-level branching and interaction factors")
    if env.mode in INDEPENDENT_MODES:
        out["resolved_channels"]=("carbon neighbors of three eligible Si dopants" if env.mode == HYBRID_THREE else "carbon neighbors of two eligible Si dopants")
    if env.config.motion.minimizer != "reference":
        out["product_minimizer"]=env.config.motion.minimizer
    if env.config.background_damage:
        out["background_damage_model"]=env.config.background_damage
        out["resolved_channels"]="eligible Si neighbors and pristine-like carbon"
    if product:
        if product.get("failure_kind")=="numerical failure":
            out["action_category"]="numerical failure"
        out.update(geometry_scope="intact terminal observation; separate reduced vacancy product",
                   post_event_topology_valid=product["verified"], realization_success=product["verified"],
                   structural_product_status=product["classification"], damage_failure_kind=product.get("failure_kind"),
                   unresolved_reason=product.get("reason"), removed_atom_id=product["removed_id"])
    return out
