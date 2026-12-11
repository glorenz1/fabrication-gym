"""Configuration-dependent marked carbon hazards on an intact substitutional sheet."""
from functools import lru_cache
from importlib.resources import files
from itertools import combinations
import json
import numpy as np
from .literature_rates import site_hazards


@lru_cache(maxsize=1)
def _factors():
    registry = json.loads(files("fabrication_gym.data").joinpath("interaction_parameters.json").read_text())
    return {(r["scenario"], r["category"]): (r["exchange_factor"], r["damage_factor"])
            for r in registry["rows"]}


def domain(env):
    si = np.flatnonzero(env.species == 14)
    st = env.structure
    if not 1 <= len(si) <= 3 or not np.isin(env.species, (6, 14)).all():
        return "requires one to three substitutional Si in carbon"
    if not st.intact or st.collision or np.any(st.coordination != 3):
        return "requires unique registered sites and the intact threefold lattice graph"
    return None


def neighborhoods(env):
    """Per-carbon owners and class, with periodic graph distances on registered sites."""
    st = env.structure
    si = np.flatnonzero(env.species == 14)
    distances = env.lattice.hops[np.ix_(st.site[si], st.site[si])]
    compact = len(si) == 3 and distances.max() <= 3
    result = {}
    for c in np.flatnonzero(st.graph[si].any(axis=0) & (env.species == 6)):
        mask = st.graph[si, c]
        owners = si[mask]
        pair = distances[mask]
        adjacent = bool(np.any(pair == 1))
        shared = len(owners) > 1
        # A distinct carbon elsewhere on this same Si ring may be shared.
        shared_ring = bool(np.any(pair == 2))
        nearby = bool(np.any((pair > 0) & (pair <= 4)))
        kind = ("compact_three" if compact else "shared" if shared else "adjacent" if adjacent
                else "shared" if shared_ring else "nearby" if nearby else "isolated")
        result[int(c)] = (owners, kind)
    return result


def descriptor(env, carbon, context=None):
    """IDs are provenance. Distances, connectivity and class are invariant to relabeling."""
    st, lat = env.structure, env.lattice
    x = env.md["positions"]
    owners, category = (neighborhoods(env) if context is None else context)[carbon]
    si = np.flatnonzero(env.species == 14)
    patch = np.unique(np.r_[owners, carbon, np.flatnonzero(st.graph[np.r_[owners, carbon]].any(axis=0))])
    lengths = {"C-C": [], "C-Si": [], "Si-Si": []}
    distortions = []
    for a,b in combinations(patch,2):
        if st.graph[a,b]:
            r = float(np.linalg.norm(lat.delta(x[a]-x[b])))
            name = {12:"C-C",20:"C-Si",28:"Si-Si"}[int(env.species[a]+env.species[b])]
            lengths[name].append(r)
            distortions.append(r-lat.bond)
    pairs = []
    for a,b in combinations(si,2):
        pairs.append(dict(ids=[int(a),int(b)], hops=int(lat.hops[st.site[a],st.site[b]]),
                          distance_A=float(np.linalg.norm(lat.delta(x[a]-x[b]))),
                          bonded=bool(st.graph[a,b]), same_buckling_side=bool(st.height[a]*st.height[b]>0),
                          shared_carbon_ids=np.flatnonzero(st.graph[a]&st.graph[b]&(env.species==6)).tolist()))
    return dict(category=category,carbon_id=int(carbon),carbon_site=int(st.site[carbon]),eligible_si_ids=owners.tolist(),
                eligible_si_sites=st.site[owners].tolist(),silicon_neighbor_count=len(owners),
                exchange_products=[dict(si_id=int(a),from_site=int(st.site[a]),to_site=int(st.site[carbon]),
                                        bond_A=float(np.linalg.norm(lat.delta(x[a]-x[carbon]))),
                                        share=1./len(owners)) for a in owners],
                nearby_si_count=int(np.count_nonzero(lat.hops[st.site[si],st.site[carbon]]<=4)),
                si_pairs=pairs,patch_ids=patch.tolist(),patch_coordination=st.coordination[patch].tolist(),
                relative_neighbor_plane_heights_A=st.height[patch].tolist(),bond_lengths_A=lengths,
                rms_bond_offset_from_pristine_A=float(np.sqrt(np.mean(np.square(distortions)))))


def describe_channels(env, context=None):
    """Current descriptor of every carbon and every eligible reciprocal exchange branch."""
    reason = domain(env)
    if reason:
        raise ValueError(reason)
    context = neighborhoods(env) if context is None else context
    return [descriptor(env,c,context) for c in context]


def hazard_table(env, focus, context=None):
    """Return rows (owner, carbon, [exchange,damage]); -1 denotes a carbon-only channel."""
    context = neighborhoods(env) if context is None else context
    carbons = np.array(list(context),dtype=int)
    cfg = env.config
    base = site_hazards(cfg.probe,env.md["positions"][carbons],focus,env.lattice.box,
                        env.lattice.pbc,env.beam_keV,cfg.literature_distribution)
    owners, ids, rates = [], [], []
    for c, original in zip(carbons,base):
        neighbors, category = context[c]
        factor = _factors()[cfg.interaction_scenario, category]
        weighted = original * factor
        if weighted.sum() > original.sum():
            weighted *= original.sum()/weighted.sum()
        shared = len(neighbors)>1
        for si in neighbors:
            owners.append(si); ids.append(c)
            rates.append((weighted[0]/len(neighbors), 0. if shared else weighted[1]))
        if shared:
            owners.append(-1); ids.append(c); rates.append((0.,weighted[1]))
    return np.array(owners),np.array(ids),np.array(rates)
