"""Optional pristine-like carbon channel, Susi et al. Nat. Commun. 7, 13040 (2016)."""
from functools import lru_cache
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from .literature_rates import angular_integral, maximum_energy, normal_flux

MODEL = "pristine_c12_v1"
THRESHOLD_EV = 21.14
VARIANCE_M2_S2 = 3.17e5


@lru_cache(maxsize=32)
def pristine_section(keV):
    """Å² per 12C atom, normal incidence, room-temperature phonon distribution."""
    if not 55 <= keV <= 100:
        raise ValueError("Pristine-carbon calculation documented over 55–100 keV")
    def maximum(z):
        return maximum_energy(keV,12.,z*math.sqrt(VARIANCE_M2_S2))
    onset = brentq(lambda z:maximum(z)-THRESHOLD_EV,-15.,20.)
    def integrand(z):
        return float(angular_integral(keV,maximum(z),THRESHOLD_EV))*math.exp(-.5*z*z)/math.sqrt(2*math.pi)
    return quad(integrand,onset,max(12.,onset+10.),epsabs=0.,epsrel=1e-9)[0]


def pristine_ids(env):
    """Conservative transfer mask examined on the current relaxed structure."""
    st = env.structure
    if not st.intact or st.collision:
        return np.array([],dtype=int)
    silicon_sites = st.site[env.species==14]
    hops = env.lattice.hops[np.ix_(st.site,silicon_sites)]
    candidates = np.flatnonzero((env.species==6) & (hops.min(1)>=4)
                                & (st.coordination==3) & (abs(st.height)<=.15))
    if not len(candidates):
        return candidates
    rings = np.nonzero(st.graph[candidates])[1].reshape(-1,3)
    bonds = env.lattice.delta(env.md["positions"][rings]-env.md["positions"][candidates,None])
    ok = np.all((env.species[rings]==6) & (st.coordination[rings]==3)
                & (np.abs(np.linalg.norm(bonds,axis=2)/env.lattice.bond-1)<=.05),axis=1)
    return candidates[ok]


def background_rates(env, focus):
    ids = pristine_ids(env)
    rates = np.zeros((len(ids),2))
    if len(ids):
        rates[:,1] = pristine_section(env.beam_keV)*normal_flux(env.config.probe,env.md["positions"][ids],
                                                          focus,env.lattice.box,env.lattice.pbc)
    return ids,rates


def _rare_bernoulli(probability, rng):
    """A sub-ulp channel must not disappear in a cumulative sum near one."""
    if probability <= 0:
        return False
    mantissa, exponent = math.frexp(probability)
    bits = max(0, -exponent)
    while bits:
        block = min(bits, 32)
        if rng.integers(1 << block) != 0:
            return False
        bits -= block
    return rng.random() < (mantissa if exponent <= 0 else probability)


def sample_with_background(rates, n_ring, remaining, rng):
    """Superposition of the original ring process and an independent Poisson channel."""
    from fabrication_gym.simulation.collision_response import next_hit
    wait, choice = next_hit(rates[:n_ring].ravel(),remaining,rng)
    knockout = rates[n_ring:,1]
    total = knockout.sum()
    if total > 0 and wait > 0:
        probability = -np.expm1(-total*wait)
        if _rare_bernoulli(probability,rng):
            time = -np.log1p(-rng.random()*probability)/total
            # Independent exponential splitting over eligible pristine-like carbons.
            positive = np.flatnonzero(knockout)
            order = positive[np.argsort(knockout[positive])]
            tail = np.cumsum(knockout[order][::-1])[::-1]
            for i, index in enumerate(order[:-1]):
                if _rare_bernoulli(knockout[index]/tail[i],rng):
                    return time,2*(n_ring+int(index))+1
            return time,2*(n_ring+int(order[-1]))+1
    return wait,choice
