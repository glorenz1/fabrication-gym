"""Tripathi (2018) Eq. 1; Meyer (2012) Eqs. 4 and 9. Cross sections in Å²."""
from functools import lru_cache
import math
import json
from importlib.resources import files

import numpy as np
from scipy.constants import Boltzmann, atomic_mass, c
from scipy.optimize import brentq
from scipy.special import roots_legendre

from .beam_model import (ELECTRON_REST_EV, ELECTRON_RADIUS_A, FINE_STRUCTURE,
                         GRAPHENE_AREA_PER_ATOM_A2, U_REST_EV)

PARAMETERS = json.loads(files("fabrication_gym.data").joinpath("literature_parameters.json").read_text())["parameters"]
FIT = tuple(PARAMETERS["fit_thresholds"]["value"])
DFT = tuple(PARAMETERS["dft_thresholds"]["value"])
VZ2 = PARAMETERS["local_variance"]["value"]
# A normalized effective Gaussian whose centered density equals the reported
# target-area average. Its width is a spatial modeling assumption in Å.
EFFECTIVE_FWHM_A = math.sqrt(8*math.log(2)*GRAPHENE_AREA_PER_ATOM_A2/(2*math.pi*PARAMETERS["target_fraction"]["value"]))


def maximum_energy(keV, mass_u, velocity_m_s):
    """Maximum final longitudinal kinetic energy in the publication convention."""
    energy, mass = keV * 1000, mass_u * U_REST_EV
    v = np.asarray(velocity_m_s) / c
    en = .5 * mass * v**2
    p = np.sqrt(energy * (energy + 2*ELECTRON_REST_EV))
    t = np.sqrt((energy + en) * (energy + en + 2*ELECTRON_REST_EV))
    return (p + mass*v + t)**2 / (2*mass)


def angular_integral(keV, maximum, threshold):
    """Integral over x=sin²(theta/2) above Td/Emax, unscreened MF for Z=6."""
    gamma = 1 + 1000*keV/ELECTRON_REST_EV
    beta2 = 1 - gamma**-2
    b = np.pi*6*FINE_STRUCTURE*math.sqrt(beta2)
    ratio = np.maximum(1., maximum/threshold)
    prefactor = np.pi*(6*ELECTRON_RADIUS_A/(gamma*beta2))**2
    return prefactor*(ratio-1 + 2*b*(np.sqrt(ratio)-1) - (beta2+b)*np.log(ratio))


@lru_cache(maxsize=512)
def cross_section(keV, threshold, *, mass_u=12., variance=VZ2, order=64):
    """Isotope mass and atom-specific velocity variance are independent inputs."""
    if not np.all(np.isfinite([keV, threshold, mass_u, variance])) or min(keV, threshold, mass_u)<=0 or variance<0:
        raise ValueError("Require positive energy, mass and threshold, nonnegative velocity variance")
    if not isinstance(order,int) or not 8 <= order <= 256:
        raise ValueError("Use 8–256 quadrature nodes")
    if variance == 0:
        return float(angular_integral(keV, maximum_energy(keV,mass_u,0.), threshold))
    rms = math.sqrt(variance)
    def excess(z):
        return maximum_energy(keV, mass_u, z*rms) - threshold
    if excess(8.) <= 0:
        return 0.
    lo = -8. if excess(-8.) >= 0 else brentq(excess,-8.,8.)
    nodes, weights = roots_legendre(order)
    z = (lo+8.)/2 + (8.-lo)/2*nodes
    values = angular_integral(keV, maximum_energy(keV,mass_u,z*rms), threshold)
    return float((8.-lo)/2 * (weights @ (np.exp(-z*z/2)*values))/math.sqrt(2*math.pi))


def velocity_variance(distribution, mass_u=12., temperature=300.):
    if mass_u <= 0 or temperature <= 0 or not np.isfinite([mass_u, temperature]).all():
        raise ValueError("Invalid mass or temperature")
    if distribution == "classical":
        return Boltzmann*temperature/(mass_u*atomic_mass)
    if distribution == "phonon" and mass_u == 12. and temperature == 300.:
        return VZ2
    raise ValueError("Published local phonon variance is available only for the 300 K carbon-12 approximation")


def event_sections(keV, *, thresholds=FIT, variance=VZ2, mass_u=12.):
    """Disjoint transfer windows [exchange, knock-on) and [knock-on, infinity)."""
    lo,hi=thresholds
    if not 0 < lo < hi:
        raise ValueError("Ordered event thresholds required")
    both = cross_section(keV,lo,variance=variance,mass_u=mass_u)
    damage = cross_section(keV,hi,variance=variance,mass_u=mass_u)
    return np.array([both-damage,damage])


def normal_flux(probe, positions, focus, box, pbc):
    """Sum periodic images of the normalized probe on the xy torus, at fixed depth."""
    from .probe import beam_coordinates
    axis = np.array([0., 0., 1.])
    positions, focus, box, pbc = map(np.asarray, (positions, focus, box, pbc))
    flux, _ = probe.flux(positions, focus, axis, box, pbc, np.zeros(len(positions)))
    depth, displacement = beam_coordinates(positions - focus, axis, box, pbc)
    variance = probe.fwhm_A**2/(8*np.log(2)) + (depth*np.tan(probe.convergence_mrad/1000))**2
    for dim in (0, 1):
        if not pbc[dim]:
            continue
        period, x = box[dim], displacement[:,dim]
        copies = int(np.ceil(9*np.sqrt(variance.max())/period))
        factor = np.ones_like(x)
        for n in range(1, copies+1):
            shift = n*period
            for sign in (-1, 1):
                factor += np.exp(-shift*(shift + sign*2*x)/(2*variance))
        flux *= factor
    return flux


def site_hazards(probe, positions, focus, box, pbc, keV, distribution="phonon"):
    """Nearest Si-neighbor carbon channels only, per second. Normal incident monolayer."""
    flux = normal_flux(probe, positions, focus, box, pbc)
    return flux[:,None] * event_sections(keV,variance=velocity_variance(distribution))
