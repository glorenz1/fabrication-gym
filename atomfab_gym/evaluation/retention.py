"""Offline retention diagnostics for registered products, in Å, eV and fs."""
import numpy as np
from .structural_analysis import analyze, sheet_translation


def measure(lattice, species, atom_ids, expected_sites, scaffold, origin, expected_graph, heights, frame):
    """Measure one unbiased frame using persistent nuclei and a translating carbon scaffold."""
    x = np.asarray(frame["unwrapped"])
    finite = all(np.isfinite(frame[k]).all() for k in
                 ("unwrapped", "velocities", "forces", "potential_eV", "kinetic_eV"))
    if not np.isfinite(x).all():
        return dict(retained=False, finite=False, registered=False, reason="nonfinite coordinates")
    shift = sheet_translation(lattice,x,scaffold,species)
    st = analyze(lattice,x,species,allow_vacancy=len(atom_ids)<len(lattice.ids),site_shift=shift)
    si = species == 14
    delta = x-origin
    drift = sheet_translation(lattice,x,origin,species)
    aligned = lattice.delta(delta-drift)
    added = np.argwhere(np.triu(st.graph & ~expected_graph,1))
    lost = np.argwhere(np.triu(expected_graph & ~st.graph,1))
    same_sites = np.array_equal(st.site,expected_sites)
    ok = bool(finite and same_sites and not (len(added) or len(lost) or st.collision or st.detached))
    inverted = atom_ids[si & (np.abs(heights)>.15) & (st.height*heights<0) & (np.abs(st.height)>.15)]
    count = {}
    a,b = np.nonzero(np.triu(st.graph,1))
    for name,z in (("CC",12),("CSi",20),("SiSi",28)):
        count["bonds_"+name] = int(np.sum(species[a]+species[b]==z))
    return dict(retained=ok,registered=bool(same_sites),target_occupancy=len(set(st.site[si])&set(expected_sites[si]))/sum(si),
                si_sites=st.site[si].tolist(),si_ids=atom_ids[si].tolist(),si_heights_A=st.height[si].tolist(),
                coordination=st.coordination.tolist(),added_bonds=atom_ids[added].tolist(),lost_bonds=atom_ids[lost].tolist(),
                misregistered_ids=atom_ids[st.site!=expected_sites].tolist(),inverted_ids=inverted.tolist(),
                detached_ids=atom_ids[list(st.detached)].tolist(),collision=st.collision,
                max_displacement_A=float(np.linalg.norm(delta,axis=1).max()),
                max_registered_displacement_A=float(np.linalg.norm(aligned,axis=1).max()),
                max_force_eV_A=float(np.linalg.norm(frame["forces"],axis=1).max()),potential_eV=float(frame["potential_eV"]),
                kinetic_eV=float(frame["kinetic_eV"]),finite=bool(finite),**count)
