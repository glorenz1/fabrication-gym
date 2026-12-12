"""Serializable specimen, motion, instrument and episode settings for the research Gym."""
from atomfab_gym.evaluation.provenance import INTERACTING, INDEPENDENT_MODES, HYBRID_THREE, HYBRID_MULTI, HYBRID_SINGLE, RATE_MODES

from dataclasses import dataclass, field, replace
import numpy as np
from atomfab_gym.physics.atomic_motion import MotionConfig
from atomfab_gym.simulation.training_transitions import ExchangeRates, FABRICATION_RATES, SENSITIVE_RATES
from atomfab_gym.physics.probe import ScanningProbe, beam_orientations
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.evaluation.rewards import FabricationRewards

MODES = (*RATE_MODES, "putting_dune", "experimental_stem", "beam_surrogate", "fast", "guided_motion", "impact_motion", "unbiased_md", "direct_force")


@dataclass(frozen=True)
class RelativeBeam:
    """Lab-plane offsets in Å from a persistent nucleus, and physical dwell in seconds."""
    max_offset_A: float = 3.0
    dwell_bounds_s: tuple = (1e-5, 0.02)

    def __post_init__(self):
        if not np.isfinite(self.max_offset_A) or self.max_offset_A <= 0:
            raise ValueError("Offset limit must be positive and finite")
        if (np.shape(self.dwell_bounds_s) != (2,) or not np.isfinite(self.dwell_bounds_s).all()
                or not 0 < self.dwell_bounds_s[0] < self.dwell_bounds_s[1]):
            raise ValueError("Supply increasing positive finite dwell bounds in seconds")


@dataclass(frozen=True)
class Specimen:
    nx: int = 4
    ny: int = 3
    si_sites: tuple = (5,)
    random_si_count: int | None = None
    coordinates: tuple | None = None  # atom-ID order in Å
    velocities: tuple | None = None  # same atom order in Å/fs
    bond_A: float = 1.460601
    vacuum_A: float = 30.0
    relax: bool = True
    reference_sites: tuple | None = None  # declared reference-site ID of each atom in a distorted specimen


@dataclass(frozen=True)
class FabricationConfig:
    mode: str = "guided_motion"
    specimen: Specimen = field(default_factory=Specimen)
    motion: MotionConfig = field(default_factory=MotionConfig)
    probe: ScanningProbe = field(default_factory=ScanningProbe)
    camera: ADFCamera = field(default_factory=ADFCamera)
    rates: ExchangeRates = FABRICATION_RATES
    sensitive_sites: tuple = ()
    sensitive_rates: ExchangeRates = SENSITIVE_RATES
    rewards: FabricationRewards = field(default_factory=FabricationRewards)
    observation: str = "full"
    neighborhood: int = 8
    history_length: int = 4
    goal_capacity: int = 2
    episode_steps: int = 8
    exposure_budget: int = 24
    damage_limit: int = 1
    md_steps: int = 24
    ensemble: str = "nve"
    dose_levels: tuple = (1, 2, 3)
    aim_points: tuple = ()  # extra absolute xyz beam positions in impact mode
    max_force: float = 16.0
    pulse_steps: tuple = (8, 16, 24)
    record: bool = True

    beam_control: str | None = None  # None preserves the legacy vector-based configuration

    surrogate_recenter: bool = False  # aim at the actual carbon at the start of each exposure

    dune_release: str = "prior"
    dune_prior: str = "simple"
    dune_rate_provider: str = "upstream"
    reward_profile: str = "historical"
    task_profile: str | None = None

    @classmethod
    def electron_impact(cls, backend="tersoff", *, dt_fs=0.5, **settings):
        """Ordinary fixed-normal 60 keV exposures, using an optional CPU force callback."""
        if backend not in ("tersoff", "gfn1-xtb"):
            raise ValueError("Choose tersoff or gfn1-xtb")
        if backend == "gfn1-xtb":
            from atomfab_gym.physics.tight_binding import enable_tight_binding
            enable_tight_binding()
        return cls(mode="impact_motion", motion=MotionConfig(potential=backend, dt_fs=dt_fs),
                   **settings)

    @classmethod
    def literature(cls, **kwargs):
        from atomfab_gym.physics.literature_rates import EFFECTIVE_FWHM_A
        settings = dict(mode="literature_beam_v1", site_registration="lattice",
                        probe=ScanningProbe(current_pA=35, dwell_s_per_unit=1, fwhm_A=EFFECTIVE_FWHM_A),
                        dose_levels=(1,5,10), exposure_budget=90, episode_steps=24,
                        reward_profile="progress_v1")
        return cls(**{**settings, **kwargs})

    @classmethod
    def hybrid(cls, *, independent_dopants=False, **kwargs):
        """Single-Si rate dynamics or the opt-in two-dopant research approximation."""
        return cls.literature(mode=HYBRID_MULTI if independent_dopants else HYBRID_SINGLE, **kwargs)

    @classmethod
    def putting_dune(cls, *, release="prior", prior="simple", **kwargs):
        settings = dict(mode="putting_dune", dune_release=release, dune_prior=prior,
                        probe=ScanningProbe(current_pA=90, dwell_s_per_unit=1),
                        dose_levels=(1, 5, 10), exposure_budget=30)
        return cls(**{**settings, **kwargs})

    stem_model_path: str | None = None
    stem_focus_offset_A: tuple = (0., 0.)  # image-plane offset from the commanded carbon
    @classmethod
    def experimental(cls, **kwargs):
        settings = dict(mode="experimental_stem", probe=ScanningProbe(current_pA=90, dwell_s_per_unit=1),
                        dose_levels=(1,5,10), exposure_budget=30)
        return cls(**{**settings, **kwargs})

    site_registration: str = "auto"  # Physical impact and free MD follow the translating sheet.
    relative_beam: RelativeBeam | None = None
    observe_synthetic_rates: bool = False
    literature_distribution: str = "phonon"
    background_damage: str | None = None
    interaction_scenario: str = "nominal"
    independent_min_hops: int = 8
    rejection_diagnostics: bool = False

    @property
    def minimum_exposure(self):
        if self.relative_beam is not None:
            return self.relative_beam.dwell_bounds_s[0] / self.probe.dwell_s_per_unit
        return min(self.dose_levels)

    def with_beam_angles(self, theta=0, phi=0, *, control="fixed"):
        """Return a configuration with a fixed beam or an agent-selectable angle grid."""
        axes = beam_orientations(theta, phi)
        return replace(self, beam_control=control, motion=replace(self.motion, directions=axes))

    def __post_init__(self):
        if type(self.rejection_diagnostics) is not bool or (self.rejection_diagnostics and self.mode != INTERACTING):
            raise ValueError("Rejected-product diagnostics require the interacting-Si backend")
        if self.interaction_scenario not in ("nominal","conservative","favorable") or (self.mode != INTERACTING and self.interaction_scenario != "nominal"):
            raise ValueError("Choose an interaction scenario for hybrid_interacting_si_v1")
        if self.mode in (INTERACTING, HYBRID_THREE) and (self.literature_distribution != "phonon" or self.motion.temperature_K != 0):
            raise ValueError("Three-Si scenarios use the 300 K phonon rates and cold product relaxation")
        if self.background_damage is not None and (self.mode not in ("hybrid_beam_v1", INTERACTING, *INDEPENDENT_MODES) or self.background_damage != "pristine_c12_v1" or self.literature_distribution != "phonon"):
            raise ValueError("pristine_c12_v1 requires the hybrid 300 K phonon rate model")
        if self.mode in INDEPENDENT_MODES and (type(self.independent_min_hops) is not int or self.independent_min_hops < 8):
            raise ValueError("Independent-dopant scenarios require at least eight periodic graph bonds")
        if self.mode in RATE_MODES and (
                not np.array_equal(self.motion.directions, ((0.,0.,1.),)) or self.motion.recoil_eV is not None
                or any(self.probe.drift_A_s) or tuple(self.motion.pbc)!=(True,True,False)
                or self.literature_distribution not in ("phonon","classical") or self.probe.current_pA > 45
                or self.motion.potential != "tersoff"):
            raise ValueError("Literature model requires stationary +z monolayer geometry, 0–45 pA and Tersoff endpoint realization")
        if self.observe_synthetic_rates and (self.mode != "fast" or self.observation not in ("compact","benchmark_full")):
            raise ValueError("Public categorical rates require a synthetic policy observation")
        if self.relative_beam is not None and (self.mode not in ("impact_motion",*RATE_MODES) or
                self.motion.recoil_eV is not None or self.aim_points or
                not np.array_equal(self.motion.directions, ((0, 0, 1),))):
            raise ValueError("Relative beam actions require sampled impacts at fixed +z incidence")
        if self.reward_profile not in ("historical", "progress_v1"):
            raise ValueError("Unknown reward profile")
        if self.dune_rate_provider not in ("upstream", "distance_formula_v1") or (
                self.dune_rate_provider == "distance_formula_v1" and
                (self.dune_prior != "simple" or self.dune_release != "prior")):
            raise ValueError("Portable rate provider implements only the pinned distance prior")
        if self.dune_release not in ("prior", "experimental") or self.dune_prior not in ("simple", "human", "mixture"):
            raise ValueError("Unknown Putting Dune model configuration")
        if self.mode in ("putting_dune", "experimental_stem") and (not np.array_equal(self.motion.directions, ((0.,0.,1.),))
                or any(self.probe.drift_A_s) or np.shape(self.stem_focus_offset_A)!=(2,)
                or not np.isfinite(self.stem_focus_offset_A).all()):
            raise ValueError("Experimental STEM requires a stationary normal beam and finite projected offset")
        if self.mode == "beam_surrogate" and (np.shape(self.motion.directions) != (1, 3) or
                not np.array_equal(self.motion.directions[0], (0, 0, 1)) or self.probe.min_angle_deg <= 0
                or any(self.probe.drift_A_s)):
            raise ValueError("Surrogate requires stationary normal incidence and positive cutoff")
        if self.site_registration not in ("auto", "lattice", "laboratory"):
            raise ValueError("Unknown site registration frame")
        if self.beam_control is not None:
            if self.beam_control not in ("fixed", "agent") or self.mode not in ("guided_motion", "impact_motion"):
                raise ValueError("Choose fixed or agent incidence for an impact or guided task")
            if self.beam_control == "fixed" and len(self.motion.directions) != 1:
                raise ValueError("Fixed incidence requires exactly one unique beam direction")
        if (
            self.mode not in MODES
            or self.observation not in ("full", "local", "graph", "image", "compact", "benchmark_full")
            or self.ensemble not in ("nve", "langevin")
        ):
            raise ValueError("Unknown dynamics, observation or thermal ensemble")
        for v in (
            self.neighborhood,
            self.history_length,
            self.goal_capacity,
            self.episode_steps,
            self.damage_limit,
            self.md_steps,
        ):
            if type(v) is not int or v < 1:
                raise ValueError("Positive integer sizes and limits required")
        if type(self.exposure_budget) is not int or self.exposure_budget < 0:
            raise ValueError("Invalid dose budget")
        if not np.isfinite(self.max_force) or self.max_force <= 0:
            raise ValueError("Positive maximum force required")
        for seq in (self.dose_levels, self.pulse_steps):
            if (
                not len(seq)
                or any(type(v) is not int or v < 1 for v in seq)
                or list(seq) != sorted(set(seq))
            ):
                raise ValueError("Use increasing positive integer dose and duration choices")
        if (
            self.mode in ("fast", "guided_motion", "impact_motion", "beam_surrogate", "experimental_stem", "putting_dune", *RATE_MODES)
            and self.minimum_exposure > self.exposure_budget
        ):
            raise ValueError("Beam budget must fund at least one exposure")
        if self.mode == "fast" and len(self.dose_levels) != 3:
            raise ValueError("Synthetic rate tables have three exposure levels")
        if self.aim_points and (
            self.mode != "impact_motion"
            or np.shape(self.aim_points) != (len(self.aim_points), 3)
            or not np.isfinite(self.aim_points).all()
        ):
            raise ValueError("Extra beam positions require finite 3D points in impact mode")
        if self.mode == "fast" and (self.specimen.velocities is not None or self.motion.temperature_K != 0):
            raise ValueError("The synthetic site model has stationary endpoints")
        if self.mode == "impact_motion" and (any(self.probe.drift_A_s) or self.probe.min_angle_deg == 0):
            raise ValueError(
                "The impulse adapter supports a stationary probe and a positive scattering cutoff"
            )

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        # Read pre-0.6 research checkpoints without changing their transition law.
        if d.get("reward_profile") == "hackathon_v1":
            d["reward_profile"] = "progress_v1"
        if d.get("observation") == "participant_full":
            d["observation"] = "benchmark_full"
        motion = d.get("motion")
        if isinstance(motion, dict) and motion.get("potential") == "gfn1-xtb":
            from atomfab_gym.physics.tight_binding import enable_tight_binding
            enable_tight_binding()
        for key, kls in (
            ("relative_beam", RelativeBeam),
            ("specimen", Specimen),
            ("motion", MotionConfig),
            ("probe", ScanningProbe),
            ("camera", ADFCamera),
            ("rates", ExchangeRates),
            ("sensitive_rates", ExchangeRates),
            ("rewards", FabricationRewards),
        ):
            if isinstance(d.get(key), dict):
                d[key] = kls(**d[key])
        return cls(**d)
