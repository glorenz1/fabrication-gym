"""Machine-readable descriptions shared by trajectory and benchmark exports."""

HYBRID_SINGLE = "hybrid_beam_v1"
HYBRID_MULTI = "hybrid_multi_si_independent_v1"
HYBRID_THREE = "hybrid_three_si_independent_v1"
INDEPENDENT_MODES = (HYBRID_MULTI, HYBRID_THREE)
INTERACTING = "hybrid_interacting_si_v1"
HYBRID_MODES = (INTERACTING, HYBRID_SINGLE, *INDEPENDENT_MODES)
RATE_MODES = ("literature_beam_v1", *HYBRID_MODES)

MOTION_KINDS = {
    INTERACTING: "configuration_dependent_rate_sampled_relaxed_product",
    HYBRID_SINGLE: "threshold_rate_sampled_relaxed_product",
    HYBRID_THREE: "independent_dopant_approximate_relaxed_product",
    HYBRID_MULTI: "independent_dopant_approximate_relaxed_product",
    "literature_beam_v1": "threshold_rate_sampled_endpoint",
    "putting_dune": "rate_sampled_lattice_endpoint",
    "experimental_stem": "experimental_endpoint_simulated_realization",
    "beam_surrogate": "surrogate_frozen_state",
    "fast": "synthetic",
    "hybrid": "synthetic_exchange_then_relaxation",
    "guided_motion": "guided",
    "impact_motion": "impact_driven",
    "physical": "impact_driven",
    "unbiased_md": "unbiased",
    "direct_force": "external_force",
    "continuous_control": "external_force",
}


def frame_dynamics(mode, phase, *, impulse=False):
    if impulse:
        return "synthetic_stress_impulse" if mode == "guided_motion" else "impact_driven"
    if phase in ("initial", "Relaxed specimen"):
        return "initial"
    if phase in ("No actuation", "No exposure"):
        return "no_actuation"
    if phase in ("Unbiased product hold","Force-off NVE hold", "Unbiased impact MD", "Unbiased force-driven MD"):
        return "unbiased"
    if phase in ("Guide-off thermal relaxation", "Thermal Langevin MD", "Thermal relaxation"):
        return "thermal_relaxation"
    if phase == "prescribed swap":
        return "synthetic"
    if phase == "JAX MD relaxation":
        return "relaxation"
    return MOTION_KINDS[mode]


def backend_capabilities(config):
    """Machine-readable, configuration-specific scope of a backend, before any action RNG draw."""
    mode = config.mode
    role = {"fast": "participant", "guided_motion": "participant", "putting_dune": "participant"
            if config.dune_release == "prior" and config.dune_prior == "simple" else "research"}.get(mode,"research")
    scope = {INTERACTING: "hypothetical branching and rates on intact substitutional Si neighborhoods",
             HYBRID_SINGLE: "isolated threefold Si, neighboring carbon channels, terminal modeled vacancy",
             HYBRID_THREE: "research approximation for three separated Si; isolated-site rates and limited damage channels",
             HYBRID_MULTI: "research approximation for two separated Si; isolated-site rates and limited damage channels",
             "literature_beam_v1":"isolated threefold Si, neighboring carbon channels, 55–60 keV, 300 K", "experimental_stem":"conditional on independent experimental release gate",
             "beam_surrogate":"abstains at unsupported sampled collision",
             "putting_dune":"single threefold substitutional Si"}.get(mode,"configured specimen")
    if getattr(config,"background_damage",None):
        scope += "; optional pristine_c12_v1 background channel"
    return dict(mode=mode, mechanism=MOTION_KINDS[mode], role=role, scope=scope,
                continuous_exchange_dynamics=mode in ("guided_motion","impact_motion","direct_force","unbiased_md"),
                artificial_guidance=mode == "guided_motion", synthetic_damage=mode == "fast",
                physical_scattering=mode in ("impact_motion","beam_surrogate") and config.motion.recoil_eV is None,
                calibrated_for_ordinary_exchanges=False,
                rate_provider=config.dune_rate_provider if mode=="putting_dune" else None)
