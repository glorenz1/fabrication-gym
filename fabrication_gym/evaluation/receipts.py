"""Action-boundary evidence. Atom IDs refer to nuclei, site IDs to the reference lattice."""
from .provenance import INTERACTING, HYBRID_MODES, RATE_MODES
from copy import deepcopy
from .provenance import MOTION_KINDS
from fabrication_gym.simulation.putting_dune_adapter import REVISION


def action_receipt(env, cmd, before, old, raw_event, outcome, charged, reason, terminated, truncated,
                   requested, integrity, damage_increment):
    c = env.config
    cmd = cmd or {}
    mode = env.mode
    aim = cmd.get("aim")
    nominal = cmd.get("atom")
    owner = None if aim is None else next((i for i, site in enumerate(before.site) if site == aim), None)
    si = getattr(env, "_compact_si", None)
    if si is None and nominal is not None and env.species[nominal] == 14:
        si = nominal
    projected = mode in (*RATE_MODES,"putting_dune", "experimental_stem", "beam_surrogate")
    ledger = next((cmd[k] for k in ("literature","putting_dune", "experimental", "surrogate") if k in cmd), {})
    if mode in RATE_MODES and c.relative_beam is not None and ledger.get("intended_carbon_id") is not None:
        si_ids = [i for i, z in enumerate(env.species) if z == 14]
        anchor = ledger["intended_carbon_id"]
        if len(si_ids) == 1:
            si, owner = si_ids[0], anchor
        elif mode in HYBRID_MODES:
            bonded=[i for i in si_ids if before.graph[i,anchor]]
            if len(bonded)==1:
                si,owner=bonded[0],anchor
    seconds = c.probe.dwell_s_per_unit
    timed = projected or (mode == "impact_motion" and c.motion.recoil_eV is None)
    unit = ("dwell_unit" if timed else {"fast": "synthetic_unit", "guided_motion": "guide_level_unit",
            "impact_motion": "controlled_impulse_count"}.get(mode))
    delivered_s = ledger.get("delivered_s")
    if timed and not cmd:
        delivered_s = 0.
    elif timed and not projected and not env.unsafe:
        delivered_s = charged * seconds
    delivered = (delivered_s / seconds if timed and delivered_s is not None else
                 None if timed or env.unsafe or unit is None else charged)
    physical_hits = cmd.get("impulses") if mode == "impact_motion" else None
    pairs = outcome["atoms_by_type"]
    model = {**dict.fromkeys(HYBRID_MODES, "Tripathi 2018 threshold windows v1"), "literature_beam_v1": "Tripathi 2018 threshold windows v1", "fast": "configured categorical probabilities", "guided_motion": c.motion.guide_reference,
             "putting_dune": c.dune_prior if c.dune_release == "prior" else "experimental",
             "impact_motion": "screened elastic scattering" if c.motion.recoil_eV is None else "prescribed impulse",
             "experimental_stem": getattr(getattr(env, "stem_model", None), "digest", None),
             "beam_surrogate": getattr(getattr(env, "beam_model", None), "version", None)}.get(mode)
    realizer = ledger.get("realization_success")
    if mode == "fast" and raw_event in ("synthetic exchange", "synthetic unintended"):
        realizer = bool(pairs.get("synthetic_swap") and outcome["topology_valid"])
    if mode == "guided_motion" and cmd:
        realizer = bool(outcome["exchange_success"] and outcome["topology_valid"])
    if mode == "fast" and cmd:
        from dataclasses import asdict
        from fabrication_gym.simulation.training_transitions import DamageQuery, SyntheticDamageTable
        law = c.sensitive_rates if aim in c.sensitive_sites else c.rates
        parameters = asdict(law)
        parameters = {k: list(v) for k,v in parameters.items()}
        query = DamageQuery("synthetic", cmd["level"], cmd["dose"], unit, aim, int((env.species == 14).sum()))
        parameters["damage_assumption"] = asdict(SyntheticDamageTable(law).estimate(query))
    elif mode in RATE_MODES:
        from fabrication_gym.physics.literature_rates import FIT, velocity_variance
        parameters = dict(
            registry="literature_parameters.json", velocity_distribution=c.literature_distribution,
            variance_z_m2_s2=velocity_variance(c.literature_distribution), nuclear_mass_u=12.,
            vibrational_temperature_K=300., exchange_threshold_eV=FIT[0], knock_on_threshold_eV=FIT[1],
            probe_fwhm_A=c.probe.fwhm_A, convergence_halfangle_mrad=c.probe.convergence_mrad,
            event_partition="exclusive transfer windows", product_hold_steps=4, product_dt_fs=c.motion.dt_fs,
        )
    else:
        parameters = None
    if mode == INTERACTING:
        model = "Tripathi isolated windows with configuration-dependent hypothetical outcome branching"
        parameters.update(interaction_registry="interaction_parameters.json",interaction_scenario=c.interaction_scenario,
                          event_partition="competing carbon outcomes capped by the isolated lower-threshold integral")
    receipt = dict(
        schema="atomic-fabrication/action-receipt/v1",
        command=dict(schema="atomic-fabrication/command/v1", nominal_atom_id=nominal,
                     nominal_initial_site_id=None if nominal is None else int(before.site[nominal]),
                     focus_site_id=aim if aim is not None and aim < len(before.site) else None,
                     aim_index=aim, focus_lab_A=cmd.get("focus"), incident_direction=cmd.get("beam_axis"),
                     **({"offset_from_atom_xy_A": cmd.get("offset_A"),
                         "requested_dwell_s": cmd.get("dwell_s", None if requested is None else requested * seconds)}
                        if c.relative_beam is not None else {}),
                     intended_pair_ids=[si, owner] if si is not None and owner is not None and
                     si != owner and env.species[owner] == 6 else None, exposure_index=cmd.get("level"),
                     force_eV_A=cmd.get("vector"), duration_steps=cmd.get("steps")),
        **({"modeled_knock_on":bool(ledger.get("modeled_knock_on")), "resolved_channels":"three Si-neighbor carbons",
            "domain_supported":ledger.get("supported"),"incident_electrons":ledger.get("incident_electrons",0.),
            "unresolved_reason":ledger.get("reason"), "physical_ejection_verified":None,
            "geometry_scope":"last accepted state before unresolved event" if ledger.get("modeled_knock_on")
                or ledger.get("realization_success") is False else "last accepted endpoint",
            "post_event_topology_valid":None if ledger.get("modeled_knock_on")
                or ledger.get("realization_success") is False or not ledger.get("supported") else outcome["topology_valid"]} if mode in RATE_MODES else {}),
        backend=mode, mechanism=MOTION_KINDS[mode], model=model, potential=c.motion.potential,
        prior_provider=c.dune_rate_provider if mode == "putting_dune" else None,
        prior_revision=REVISION if mode == "putting_dune" else None,
        model_parameters=parameters, guide_preset=("local_plane_v1" if mode == "guided_motion" and
                    c.task_profile and c.motion.guide_reference == "local_plane" else None),
        nominal_beam_keV=(getattr(env,"beam_keV",c.motion.beam_keV) if "focus" in cmd else None),
        nominal_current_pA=c.probe.current_pA if timed else None,
        task_profile=c.task_profile, reward_profile=c.reward_profile,
        exposure=dict(unit=unit, requested=requested if unit else None, charged=charged if unit else None,
                      delivered=delivered, seconds_per_unit=seconds if timed else None,
                      modeled_dwell_s=delivered_s if timed else None,
                      physical_beam_on_s=delivered_s if mode in (*RATE_MODES,"impact_motion","beam_surrogate") and timed else None),
        md_start_fs=float(old["time_fs"]), md_end_fs=float(env.md["time_fs"]),
        sampled_event=cmd.get("sampled_category",ledger.get("sampled_outcome")),
        sampled_events=deepcopy(ledger.get("events")), backend_event=raw_event,
        struck_atom_ids=None if physical_hits is None else [h["atom"] for h in physical_hits],
        recoils=deepcopy(physical_hits), realization_success=realizer,
        product_si_sites=[int(s) for s in env.structure.site[env.species == 14]],
        verified_exchange=outcome["exchange_success"], synthetic_swap_atom_ids=pairs.get("synthetic_swap", []),
        structural_damage=outcome["structural_damage"], topology_valid=outcome["topology_valid"], goal_complete=outcome["goal_complete"],
        numerically_stable=outcome["numerically_stable"],
        structural_types=outcome["types"], registration_ambiguous="invalid_site_assignment" in pairs,
        endpoint_defect_atom_ids=pairs.get("bond_or_coordination_defect", []),
        **integrity, damage_budget_increment=damage_increment,
        damage_budget_used=env.damage_used, damage_limit=c.damage_limit,
        ejection_candidate_ids=pairs.get("ejection_candidate", []), synthetic_damage="synthetic_damage" in outcome["types"],
        termination_reason=reason if terminated else None, truncation_reason=reason if truncated else None)

    if mode in HYBRID_MODES:
        from fabrication_gym.simulation.hybrid_products import describe_action
        receipt.update(describe_action(env, old, before, ledger, raw_event, receipt))
    return receipt
