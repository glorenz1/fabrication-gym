"""Coordinate-derived site and bond diagnostics. Indices always refer to persistent atoms."""

from dataclasses import dataclass
import numpy as np
from ase.data import covalent_radii


@dataclass
class Structure:
    site: np.ndarray
    graph: np.ndarray
    coordination: np.ndarray
    height: np.ndarray
    intact: bool
    collision: bool
    vacant: tuple
    detached: tuple
    stretched: tuple


def sheet_translation(lattice, x, reference_xyz, species):
    """In-plane drift of the majority carbon scaffold, using persistent atom IDs.

    Center the minimum images around the unwrapped median so an edge crossing
    or one recoiling atom cannot drag the inferred site basins with it.
    """
    carbon = np.asarray(species) == 6
    if not carbon.any():
        raise ValueError("Carbon scaffold required for graphene registration")
    d = (np.asarray(x) - reference_xyz)[carbon]
    center = np.median(d, axis=0)
    # Use the circular mean only to choose a continuous image of the cluster;
    # the median estimates the shift. In particular a wrapped sheet translated
    # by half a period can have equal populations in two coordinate images.
    for axis in (0, 1):
        if lattice.pbc[axis]:
            length = lattice.box[axis]
            phase = np.mean(np.exp((2j * np.pi / length) * d[:, axis]))
            if abs(phase) > 1e-12:
                image = length * np.angle(phase) / (2 * np.pi)
                center[axis] = image + length * np.rint((center[axis] - image) / length)
    shift = center + np.median(lattice.delta(d - center), axis=0)
    shift[2] = 0.0
    return shift


def analyze(lattice, x, species, reference=None, *, site_shift=None, allow_vacancy=False):
    expected_count = len(lattice.ids) - int(allow_vacancy)
    if x.shape != (expected_count, 3) or not np.isfinite(x).all():
        raise ValueError("Finite complete (N,3) atomic coordinates required")
    def separation(axis, targets):
        delta = x[:, axis, None] - targets[None, :, axis]
        if lattice.pbc[axis]:
            delta -= np.rint(delta / lattice.box[axis]) * lattice.box[axis]
        return delta

    dz = separation(2,x)
    sq = separation(0,x)**2 + separation(1,x)**2 + dz**2
    np.fill_diagonal(sq, np.inf)
    radii = covalent_radii[species]
    cutoff = np.maximum(lattice.bond * (1 + np.sqrt(3)) / 2, 1.10 * (radii[:, None] + radii[None, :]))
    graph = sq < cutoff**2
    coord = graph.sum(axis=1)
    height = np.sum(dz * graph, axis=1) / np.maximum(1, coord)
    sites_xyz = lattice.positions if site_shift is None else lattice.positions + site_shift
    rsq = separation(0,sites_xyz)**2 + separation(1,sites_xyz)**2
    site = np.argmin(rsq, axis=1)
    relative_z = lattice.delta(x - lattice.positions[0])[:, 2]
    detached = (coord == 0) & (
        (np.abs(relative_z - np.median(relative_z)) > 2.5) | (rsq[np.arange(len(x)), site] > 0.75**2)
    )
    site[(rsq[np.arange(len(x)), site] > 0.75**2) | detached] = -1
    valid = site >= 0
    occ = np.bincount(site[valid], minlength=len(lattice.ids))
    site[valid & (occ[np.maximum(site, 0)] > 1)] = -1
    intact = bool(not allow_vacancy and np.all(site >= 0) and np.array_equal(graph, lattice.adj[np.ix_(site, site)]))
    vacant = tuple(map(int, np.flatnonzero(occ == 0)))
    if reference is not None and np.all(site >= 0):
        reference = lattice.adj[np.ix_(site, site)]
    stretched = (
        ()
        if reference is None
        else tuple(map(tuple, np.argwhere(np.triu(reference & (sq > (1.20 * cutoff) ** 2), 1)).tolist()))
    )
    return Structure(
        site,
        graph,
        coord,
        height,
        intact,
        bool(np.min(sq) < 0.85**2),
        vacant,
        tuple(map(int, np.flatnonzero(detached))),
        stretched,
    )


def changes(before, after, species, origin, now, lattice):
    exchanges = []
    if before.intact and after.intact and not (before.collision or after.collision):
        changed = np.flatnonzero((species == 14) & (before.site != after.site))
        old = np.argsort(before.site)
        for a in changed:
            b = old[after.site[a]]
            if species[b] == 6 and after.site[b] == before.site[a]:
                exchanges.append([int(a), int(b)])
    lost = before.graph & ~after.graph
    added = after.graph & ~before.graph
    return dict(
        exchanges=exchanges,
        bonds_lost=np.argwhere(np.triu(lost, 1)).tolist(),
        bonds_formed=np.argwhere(np.triu(added, 1)).tolist(),
        coordination_changed=np.flatnonzero(before.coordination != after.coordination).tolist(),
        buckling_inversions=np.flatnonzero(
            (before.height * after.height < 0)
            & (np.abs(before.height) > 0.15)
            & (np.abs(after.height) > 0.15)
            & (species == 14)
        ).tolist(),
        max_displacement_A=float(np.max(np.linalg.norm(now - origin, axis=1))),
        empty_basins=list(after.vacant),
        detached_atoms=list(after.detached),
        # A migrating atom can briefly leave an empty basin without creating a vacancy.
        vacancy_candidates=[int(before.site[a]) for a in after.detached if before.site[a] in after.vacant],
        stretched_bonds=list(after.stretched),
    )


def defect_atoms(lattice, structure, initial_sites, last_intact_graph=None):
    """Separate changed connectivity from loss of registration to fixed lab-frame basins."""
    site = structure.site
    assigned = site >= 0
    index = np.where(assigned, site, initial_sites)
    expected = lattice.adj[np.ix_(index, index)]
    wrong = (structure.graph != expected) & assigned[:, None] & assigned[None, :]
    if not structure.intact:
        if last_intact_graph is None:
            last_intact_graph = lattice.adj[np.ix_(initial_sites, initial_sites)]
        changed = structure.graph != last_intact_graph
        wrong = changed & (wrong | ~assigned[:, None] | ~assigned[None, :])
    ids = np.flatnonzero(wrong.any(axis=1) | (structure.coordination != lattice.adj.sum(1)[index]))
    return set(ids.tolist()).union(structure.detached)


def classify_endpoint(lattice, species, initial_sites, before, after, start, end, report, defects, *,
                      peak_displacement=None, unsafe=None, success=False, synthetic=False, synthetic_damage=False):
    """Describe measured action endpoints. An unassigned basin alone is not a material defect."""
    groups = {}
    def add(name, ids):
        ids = sorted(set(map(int, ids)))
        if ids:
            groups[name] = ids

    pairs = report["exchanges"]
    add("verified_exchange", np.asarray(pairs, int).ravel())
    if before.intact and not synthetic:
        owner = np.argsort(before.site)
        candidates = []
        for a in np.flatnonzero((species == 14) & (after.site >= 0) & (before.site != after.site)):
            b = owner[after.site[a]]
            if species[b] == 6 and after.site[b] == before.site[a] and [int(a), int(b)] not in pairs:
                candidates.extend((a, b))
        add("unverified_reciprocal_swap", candidates)
    add("synthetic_swap", np.asarray(report.get("synthetic_swaps", []), int).ravel())
    add("bond_breaking", np.asarray(report["bonds_lost"], int).ravel())
    add("bond_formation", np.asarray(report["bonds_formed"], int).ravel())
    add("buckling_inversion", report["buckling_inversions"])
    add("coordination_defect", np.flatnonzero(after.coordination != lattice.adj.sum(1)[
        np.where(after.site >= 0, after.site, initial_sites)]))
    add("invalid_site_assignment", np.flatnonzero(after.site < 0))
    if after.collision:
        x = end["unwrapped"]
        distances = np.linalg.norm(lattice.delta(x[:, None] - x[None, :]), axis=2)
        add("collision", np.argwhere(np.triu(distances < 0.85, 1)).ravel())
    add("detached_atom", after.detached)
    if after.detached and not lattice.pbc[2]:
        z = end["unwrapped"][:, 2]
        height = z - np.median(z)
        vz = end["velocities"][:, 2] - np.median(end["velocities"][:, 2])
        add("ejection_candidate", [i for i in after.detached if abs(height[i]) > 2.5 and height[i]*vz[i] > 0])
    add("bond_or_coordination_defect", defects)
    if report["vacancy_candidates"]:
        add("vacancy_candidate", [a for a in after.detached if before.site[a] in report["vacancy_candidates"]])
    if peak_displacement is not None and not synthetic:
        residual = np.linalg.norm(end["unwrapped"] - start["unwrapped"], axis=1)
        same = (before.site == after.site) & (after.site >= 0) & np.all(before.graph == after.graph, axis=1)
        add("reversible_displacement", np.flatnonzero(same & (peak_displacement >= 0.1) & (residual <= 0.05)))
    stable = unsafe in (None, "collision", "protected site changed during MD")
    ids = sorted(set().union(*groups.values()))
    types = list(groups)
    if not types and stable:
        types.append("no_structural_change")
    if synthetic_damage:
        types.append("synthetic_damage")
    if not stable:
        types.append("unstable")
    return dict(types=types, atoms_by_type=groups, atom_ids=ids, species=species[ids].tolist(),
                start_fs=float(start["time_fs"]), time_fs=float(end["time_fs"]),
                initial_xyz_A=start["unwrapped"][ids].tolist(), final_xyz_A=end["unwrapped"][ids].tolist(),
                initial_coordination=before.coordination[ids].tolist(), final_coordination=after.coordination[ids].tolist(),
                bonds_lost=report["bonds_lost"], bonds_formed=report["bonds_formed"],
                vacant_sites=list(after.vacant), vacancy_candidates=report["vacancy_candidates"],
                initial_energy_eV={k: float(start[k]) for k in ("potential_eV","kinetic_eV","guiding_eV")},
                final_energy_eV={k: float(end[k]) for k in ("potential_eV","kinetic_eV","guiding_eV")},
                exchange_success=bool(pairs and unsafe is None and not after.collision and not synthetic),
                topology_valid=bool(after.intact and not after.collision),
                structural_damage=bool(defects or after.collision) and not synthetic,
                goal_complete=bool(success), numerically_stable=stable,
                synthetic_damage=bool(synthetic_damage), source="synthetic" if synthetic else "atomistic", failure=unsafe)


class ActionIntegrity:
    """Streaming defect evidence on integrated coordinates. Persistence is limited to the sampled hold."""
    def __init__(self, initial_graph=None):
        self.initial_graph = initial_graph
        self.ever_missing = None if initial_graph is None else np.zeros_like(initial_graph)
        self.observed = set()
        self.samples = 0
        self.hold_samples = 0
        self.hold_defects = set()
        self.hold_missing = set()
        self.hold_ejected = set()

    def observe(self, lattice, state, initial_sites, reference_graph, frame, *, hold):
        self.samples += 1
        if self.initial_graph is not None:
            self.ever_missing |= self.initial_graph & ~state.graph
        defects = set() if state.intact else defect_atoms(lattice, state, initial_sites, reference_graph)
        self.observed.update(defects)
        if not hold:
            return
        missing = set()
        ejected = set()
        if defects:
            for i,j in zip(*np.where(np.triu(reference_graph & ~state.graph, 1))):
                a,b = state.site[[i,j]]
                if (i in defects or j in defects) and (min(a,b) < 0 or lattice.adj[a,b]):
                    missing.add((int(i),int(j)))
            if state.detached and not lattice.pbc[2]:
                z = frame["unwrapped"][:,2]
                height = z - np.median(z)
                v = frame["velocities"][:,2]
                outward = height * (v - np.median(v)) > 0
                ejected = {int(i) for i in state.detached if abs(height[i]) > 5 and outward[i]}
        if self.hold_samples == 0:
            self.hold_defects, self.hold_missing, self.hold_ejected = defects, missing, ejected
        else:
            self.hold_defects &= defects
            self.hold_missing &= missing
            self.hold_ejected &= ejected
        self.hold_samples += 1

    def result(self, endpoint_defects, complete, final_graph=None):
        held = complete and self.hold_samples >= 2
        repaired = None
        if self.samples and self.ever_missing is not None and final_graph is not None:
            repaired = np.argwhere(np.triu(self.ever_missing & final_graph, 1)).tolist()
        persistent_bonds = [(i,j) for i,j in sorted(self.hold_missing)
                            if i in self.hold_defects or j in self.hold_defects]
        return dict(transient_broken_and_reformed_bonds=repaired,
                    transient_disruption_atom_ids=sorted(self.observed - endpoint_defects) if self.samples else None,
                    hold_samples=self.hold_samples, persistent_defect_atom_ids=sorted(self.hold_defects) if held else None,
                    persistent_broken_bonds=[list(p) for p in persistent_bonds] if held else None,
                    persistent_structural_damage=bool(persistent_bonds or self.hold_ejected) if held else None,
                    ejected_atom_ids=sorted(self.hold_ejected) if held else None)
