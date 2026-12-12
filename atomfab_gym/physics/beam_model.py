"""Large-angle elastic electron scattering at normal incidence. Lengths in Å."""
from dataclasses import dataclass

import numpy as np

ELECTRON_REST_EV = 510_998.95
U_REST_EV = 931_494_102.42
LIGHT_SPEED_A_FS = 2997.92458
ELECTRON_RADIUS_A = 2.81794032e-5
FINE_STRUCTURE = 1 / 137.035999

ELEMENTARY_CHARGE_C = 1.602176634e-19
GRAPHENE_AREA_PER_ATOM_A2 = 3 * np.sqrt(3) * 1.42**2 / 4


def site_fluence_e_A2(current_pA=35.0, dwell_s=0.05, target_fraction=0.26,
                      site_area_A2=GRAPHENE_AREA_PER_ATOM_A2):
    """Mean fluence across one carbon site, assuming a stationary, centered probe.

    Current and target fraction follow Tripathi et al., doi:10.1021/acs.nanolett.8b02406.
    The 50 ms dwell is an RL control choice. Supply instrument-specific values as available.
    """
    if not np.isfinite([current_pA, dwell_s, target_fraction, site_area_A2]).all():
        raise ValueError("Expected finite probe settings")
    if min(current_pA, dwell_s) < 0 or not 0 <= target_fraction <= 1 or site_area_A2 <= 0:
        raise ValueError("Invalid current, dwell time, target fraction or site area")
    incident_electrons = current_pA * 1e-12 * dwell_s / ELEMENTARY_CHARGE_C
    return incident_electrons * target_fraction / site_area_A2


def max_recoil_eV(beam_keV, mass_u):
    if not np.isfinite([beam_keV, mass_u]).all() or min(beam_keV, mass_u) <= 0:
        raise ValueError("Beam energy and target mass must be finite and positive")
    K = 1000 * beam_keV
    return 2 * K * (K + 2 * ELECTRON_REST_EV) / (mass_u * U_REST_EV)

def recoil_velocity_A_fs(beam_keV, mass_u, theta_rad, phi_rad):
    '''Velocity increment in Å/fs. Angles can be scalars or matching arrays.'''
    t_max = max_recoil_eV(beam_keV, mass_u)
    theta, phi = np.broadcast_arrays(theta_rad, phi_rad)
    if not (np.isfinite(theta).all() and np.isfinite(phi).all()
            and ((theta >= 0) & (theta <= np.pi)).all()):
        raise ValueError("Expected finite angles and 0 <= theta <= pi")
    half = theta / 2
    direction = np.stack((-np.cos(half) * np.cos(phi), -np.cos(half) * np.sin(phi),
                          np.sin(half)), axis=-1)
    max_speed = LIGHT_SPEED_A_FS * np.sqrt(2 * t_max / (mass_u * U_REST_EV))
    return (max_speed * np.sin(half))[..., None] * direction


def sample_recoils(rng, *, beam_keV, mass_u, atomic_number, fluence_e_A2, cutoff_eV):
    '''Velocity kicks (n_hits, 3) for one fixed target during one exposure.'''
    t_max = max_recoil_eV(beam_keV, mass_u)
    if not np.isfinite([fluence_e_A2, cutoff_eV, atomic_number]).all():
        raise ValueError("Expected finite fluence, cutoff and atomic number")
    if fluence_e_A2 < 0 or cutoff_eV <= 0 or atomic_number <= 0:
        raise ValueError("Expected nonnegative fluence and positive cutoff and atomic number")
    if cutoff_eV >= t_max or fluence_e_A2 == 0:
        return np.empty((0, 3))

    gamma = 1 + 1000 * beam_keV / ELECTRON_REST_EV
    beta2 = 1 - gamma**-2
    scale_A2 = np.pi * (atomic_number * ELECTRON_RADIUS_A / (gamma * beta2))**2
    x_min = cutoff_eV / t_max
    sigma_r_A2 = scale_A2 * (1 / x_min - 1)
    a = np.pi * atomic_number * FINE_STRUCTURE * np.sqrt(beta2)
    envelope = 1 + a / 4  # sqrt(x) * (1 - sqrt(x)) <= 1/4
    n = rng.poisson(fluence_e_A2 * sigma_r_A2 * envelope)
    x = 1 / (1 + rng.random(n) * (1 / x_min - 1))  # uniform in inverse energy
    correction = 1 - beta2 * x + a * np.sqrt(x) * (1 - np.sqrt(x))
    x = x[rng.random(n) * envelope < correction]
    theta = 2 * np.arcsin(np.sqrt(x))
    phi = rng.uniform(0, 2 * np.pi, len(x))
    return recoil_velocity_A_fs(beam_keV, mass_u, theta, phi)


@dataclass(frozen=True)
class BeamModel:
    beam_keV: float = 60.0
    fluence_per_unit_e_A2: float = site_fluence_e_A2()
    cutoff_eV: float = 8.0

    def __post_init__(self):
        if not np.isfinite([self.beam_keV, self.fluence_per_unit_e_A2, self.cutoff_eV]).all():
            raise ValueError("Beam settings must be finite")
        if self.beam_keV <= 0 or self.cutoff_eV <= 0 or self.fluence_per_unit_e_A2 < 0:
            raise ValueError("Expected positive beam energy and cutoff, and nonnegative fluence")

    def sample(self, rng, exposure_units, mass_u, atomic_number, direction=(0., 0., 1.)):
        """Sample impulses about the incoming beam direction in laboratory coordinates."""
        kicks = sample_recoils(rng, beam_keV=self.beam_keV, mass_u=mass_u,
                              atomic_number=atomic_number, cutoff_eV=self.cutoff_eV,
                              fluence_e_A2=exposure_units * self.fluence_per_unit_e_A2)
        axis = np.asarray(direction, dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
            raise ValueError("Expected a finite nonzero beam direction")
        axis = axis / np.linalg.norm(axis)
        # Put x in the transverse plane. For +z this is exactly the original frame.
        ref = np.array([1., 0., 0.]) if abs(axis[0]) < 0.9 else np.array([0., 1., 0.])
        x = ref - np.dot(ref, axis) * axis
        x /= np.linalg.norm(x)
        return kicks @ np.stack((x, np.cross(axis, x), axis))
