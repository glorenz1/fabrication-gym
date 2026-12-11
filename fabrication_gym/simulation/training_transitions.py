"""Surrogate exchanges and a diagnostic adapter for the existing physical irradiator."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np
from ase.data import covalent_radii

from fabrication_gym.physics.geometry import Configuration, masses
from fabrication_gym.environments.lattice import match

LABELS = {"fast": "idealized Si–C exchange on fixed sites",
          "hybrid": "idealized Si–C exchange followed by short JAX MD",
          "physical": "screened electron scattering and JAX MD",
          "guided_motion": "Guided/bias-driven MD",
          "impact_motion": "Unbiased force-driven MD"}


@dataclass(frozen=True)
class ExchangeRates:
    """Mutually exclusive per-exposure outcomes. Inputs are training assumptions."""
    exchange: tuple = (1., 1., 1.)
    damage: tuple = (0., 0., 0.)
    unintended: tuple = (0., 0., 0.)

    def __post_init__(self):
        rates = np.array([self.exchange, self.damage, self.unintended])
        if rates.shape != (3,3) or not np.isfinite(rates).all() or np.any(rates < 0) or np.any(rates.sum(0) > 1):
            raise ValueError("Each exposure needs exchange and damage probabilities summing to at most one")

    def draw(self, rng, level):
        u = rng.random()
        if u < self.damage[level]:
            return "damage"
        boundary = self.damage[level] + self.exchange[level]
        if u < boundary:
            return "exchange"
        return "unintended" if u < boundary + self.unintended[level] else "miss"


STOCHASTIC = ExchangeRates((.55, .70, .80), (.01, .025, .06))


# Synthetic benchmark assumptions for exposures of one, two and three units.
FABRICATION_RATES = ExchangeRates((.38,.80,.92), (.008,.016,.035), (.17,.085,.035))
SENSITIVE_RATES = ExchangeRates((.22,.47,.52), (.23,.32,.42), (.19,.12,.05))


class PreparationError(ValueError):
    """The starting specimen failed molecular-dynamics or geometric validation."""


def identify(lattice, positions, species=None):
    """Unique 3D site basins and the intact first-neighbor graph, in atom-ID order."""
    if positions.shape != lattice.positions.shape or not np.isfinite(positions).all():
        raise ValueError("Nonfinite or incomplete atomic coordinates")
    sites = np.empty(len(positions), dtype=int)
    blocks = range(0, len(sites), 64)
    for start in blocks:
        rows = lattice.ids[start:start+64]
        diff = lattice.delta(positions[rows, None] - lattice.positions[None, :])
        squared = np.sum(diff[:, :, :2]**2, axis=2)
        sites[rows] = np.argmin(squared, axis=1)
        if np.any(squared[np.arange(len(rows)), sites[rows]] > .75**2):
            raise ValueError("Ambiguous or escaped atom outside its substitutional basin")
    height = positions[:, 2] - np.median(positions[:, 2])
    if len(np.unique(sites)) != len(sites) or np.max(np.abs(height)) > 2.5:
        raise ValueError("Ambiguous or escaped atom outside its substitutional basin")
    radii = covalent_radii[species] if species is not None else None
    owners = np.argsort(sites)
    for start in blocks:
        rows = lattice.ids[start:start+64]
        delta = lattice.delta(positions[rows, None] - positions[None, :])
        lengths = np.einsum("ijk,ijk->ij", delta, delta)
        lengths[np.arange(len(rows)), rows] = np.inf
        cutoff = lattice.bond*(1+np.sqrt(3))/2
        if radii is not None:
            cutoff = np.maximum(cutoff, 1.10*(radii[rows, None] + radii[None, :]))
        expected = np.zeros(lengths.shape, dtype=bool)
        for row, site in enumerate(sites[rows]):
            expected[row, owners[lattice.neighbors[site]]] = True
        if np.any(lengths < .85**2) or not np.array_equal(lengths < cutoff**2, expected):
            raise ValueError("Clash or changed graphene bond topology")
    return sites


class Transitions:
    def __init__(self, lattice, mode, relax_steps=4):
        if mode not in ("fast", "hybrid", "physical") or not isinstance(relax_steps, int) or relax_steps < 1:
            raise ValueError("Choose fast, hybrid or physical mode and positive relaxation steps")
        self.lattice, self.mode, self.relax_steps = lattice, mode, relax_steps
        self.simulations, self.force_models = {}, {}
        self.beam = self.beam_key = None

    def reset(self, target, rng, budget):
        self.target = target
        self.count = len(target.initial)
        self.site_of_atom = np.array([*target.initial, *(i for i in self.lattice.ids if i not in target.initial)])
        self.species = np.where(self.lattice.ids < self.count, 14, 6)
        self.mass_u = masses(self.species)
        self.positions = self.lattice.positions[self.site_of_atom].copy()
        self._forces = self._energy = None
        self.trace = []
        self.record_md = getattr(self, "record_md", False)
        self.protected_atoms = ~np.isin(self.site_of_atom, target.editable)
        self.initial_sites = self.site_of_atom.copy()
        self.last_physical = {}
        self.observed_exchanges = 0
        self.last_relaxation_fs = 0.
        seed = int(rng.integers(2**31))
        if self.mode == "fast":
            return
        self.positions[:self.count, 2] += .15
        conf = Configuration(self.positions, self.species, self.lattice.box)
        if self.mode == "hybrid":
            from fabrication_gym.physics.dynamics import Simulation
            if self.count not in self.simulations:
                sim = Simulation(ensemble="nve", timestep_fs=.25, pbc=(True, True, False))
                self.simulations[self.count] = sim
                first = True
            else:
                first = False
            self.sim = self.simulations[self.count]
            zeros = np.zeros_like(self.positions)
            md = self.sim.reset(seed, conf, zeros) if first else self.sim.restart(seed, self.positions, zeros)
        else:
            from fabrication_gym.environments.fabrication_3d import Fabrication3DEnv
            from fabrication_gym.physics.probe import ScanningProbe
            key = (target.initial, target.sites, budget)
            if key != self.beam_key:
                if self.beam is not None:
                    self.beam.close()
                _, assigned, _ = match(self.lattice.hops, target.initial, target.sites)
                from fabrication_gym.physics.dynamics import relax
                conf = relax(conf, force_tolerance=.02)
                if not np.array_equal(identify(self.lattice, conf.positions, self.species), self.site_of_atom):
                    raise ValueError("The relaxed physical specimen left its initial site assignment")
                goals = {i: self.lattice.positions[s].copy() for i, s in enumerate(assigned)}
                for i, goal in goals.items():
                    goal[2] = conf.positions[i, 2]
                self.beam = Fabrication3DEnv(conf, goals, aim_points_A=self.lattice.positions,
                                             probe=ScanningProbe(dwell_s_per_unit=.001, slices=1),
                                             md_steps=32, hold_steps=32, timestep_fs=.5, max_steps=budget)
                self.beam_key = key
            self.beam.reset(seed=seed)
            md = self.beam.md
        self.positions, self._forces = md["positions"].copy(), md["forces"].copy()
        self._energy = float(md["potential_eV"])
        identify(self.lattice, self.positions, self.species)

    @property
    def forces(self):
        """Tersoff forces in eV/Å on demand in fast mode, contemporaneous MD forces otherwise."""
        if self._forces is None:
            from fabrication_gym.physics.potentials import Tersoff
            if self.count not in self.force_models:
                self.force_models[self.count] = Tersoff(self.species, self.lattice.box, pbc=(True,True,False))
            self._energy, self._forces = self.force_models[self.count].checked(self.positions)
        return np.array(self._forces, copy=True)

    @property
    def energy_eV(self):
        if self._energy is None:
            _ = self.forces
        return self._energy

    def _accept_md(self, md, expected=None):
        if not np.isfinite(md["potential_eV"]) or not np.isfinite(md["forces"]).all() or not np.isfinite(md["velocities"]).all():
            raise ValueError("Nonfinite MD forces or velocities")
        sites = identify(self.lattice, md["positions"], self.species)
        if np.any(sites[self.protected_atoms] != self.initial_sites[self.protected_atoms]):
            raise ValueError("Physical motion changed a protected site's occupant")
        if expected is not None and not np.array_equal(sites, expected):
            raise ValueError("Relaxation left the intended site basins")
        self.positions, self._forces = md["positions"].copy(), md["forces"].copy()
        self._energy = float(md["potential_eV"])
        self.site_of_atom = sites

    def apply(self, atom, site, exposure, rng, rates):
        """On instability keep the last accepted snapshot and end the episode."""
        self.last_relaxation_fs = 0.
        self.trace = []
        self.exchange_site = None
        original = self.site_of_atom.copy()
        carbon = int(np.flatnonzero(original == site)[0])
        if site not in self.target.editable or not 0 <= atom < self.count or carbon < self.count or site not in self.lattice.neighbors[original[atom]]:
            raise ValueError("Exchange requires an adjacent carbon")
        if self.mode == "physical":
            self.last_physical = {}
            _, _, ended, truncated, info = self.beam.step([site, exposure, 0])
            self.last_physical = dict(hits=info["applied_hits"], electrons=info["incident_electrons"],
                                      hold=info["hold_steps_completed"], ended=bool(ended or truncated),
                                      damaged_atoms=list(info["damaged_atom_ids"]))
            self._accept_md(self.beam.md)
            # Attribute an observed exchange only if both identities occupy each other's sites.
            old_atom = np.argsort(original)
            for si in range(self.count):
                partner = old_atom[self.site_of_atom[si]]
                if partner >= self.count and self.site_of_atom[partner] == original[si]:
                    self.observed_exchanges += 1
            return "physical exposure"
        outcome = rates.draw(rng, exposure)
        if outcome == "unintended":
            alternatives = [int(j) for j in self.lattice.neighbors[original[atom]]
                            if j != site and j in self.target.editable and j not in original[:self.count]]
            if not alternatives:
                return "miss"
            site = int(rng.choice(alternatives))
            carbon = int(np.flatnonzero(original == site)[0])
        elif outcome != "exchange":
            return outcome
        expected = original.copy()
        expected[[atom, carbon]] = expected[[carbon, atom]]
        swapped = self.positions.copy()
        swapped[[atom, carbon]] = swapped[[carbon, atom]]
        if self.mode == "hybrid":
            # Atom IDs keep their species and mass. Quench velocities and recompute
            # the neighbor list and all forces at the new coordinates before relaxing.
            previous = (self.sim.state, self.sim.neighbors, self.sim.elapsed_steps,
                        getattr(self.sim, "last_energies", None))
            try:
                md = self.sim.restart(0, swapped, np.zeros_like(swapped))
                if self.record_md:
                    self.trace.append(("prescribed swap", md, expected.copy()))
                    for _ in range(self.relax_steps):
                        md = self.sim.advance_md(1)
                        self.trace.append(("JAX MD relaxation", md, expected.copy()))
                else:
                    md = self.sim.advance_md(self.relax_steps)
                self._accept_md(md, expected)
            except (ValueError, FloatingPointError, OverflowError):
                # Keep the integrator and public atom-ID snapshot at the same accepted state.
                self.sim.state, self.sim.neighbors, self.sim.elapsed_steps, self.sim.last_energies = previous
                self.trace.clear()
                raise
            self.last_relaxation_fs = float(md["time_fs"])
        else:
            self.positions, self.site_of_atom = swapped, expected
            self._forces = self._energy = None
        self.exchange_site = site
        return outcome

    def verify(self):
        sites = identify(self.lattice, self.positions, self.species)
        if set(sites[:self.count]) != set(self.target.sites):
            return False
        # identify verified the entire first shell. Target constraints are on site pairs.
        if self.mode == "physical":
            if not self.observed_exchanges:
                return False
            # Underlying labeled goal can differ from the indistinguishable assignment.
            if self.last_physical.get("hold", 0) < self.beam.hold_steps:
                for _ in range(self.beam.hold_steps):
                    md = self.beam.sim.advance_md(1)
                    self._accept_md(md, sites)
                self.beam.md = md
        return True

    def close(self):
        if self.beam is not None:
            self.beam.close()


@dataclass(frozen=True)
class DamageEstimate:
    """Conditional per-command probability with a declared domain and evidence source."""
    probability: float
    domain: str
    provenance: str
    synthetic: bool

    def __post_init__(self):
        if not 0 <= self.probability <= 1 or not self.domain or not self.provenance:
            raise ValueError("A damage estimate needs a probability, domain and source")


@dataclass(frozen=True)
class DamageQuery:
    mechanism: str
    exposure_index: int
    exposure_value: float
    exposure_unit: str
    focus_site_id: int | None
    silicon_count: int
    beam_keV: float | None = None
    target_atomic_number: int | None = None
    local_fluence_e_per_A2: float | None = None
    target_coordination: int | None = None


class DamageRateProvider(Protocol):
    """An estimate must match the query domain. None denotes insufficient evidence."""
    def estimate(self, query: DamageQuery) -> DamageEstimate | None: ...


@dataclass(frozen=True)
class SyntheticDamageTable:
    rates: ExchangeRates

    def estimate(self, query: DamageQuery) -> DamageEstimate | None:
        if (query.mechanism != "synthetic" or query.exposure_unit != "synthetic_unit"
                or not 0 <= query.exposure_index < len(self.rates.damage)):
            return None
        level = query.exposure_index
        return DamageEstimate(float(self.rates.damage[level]), "synthetic exposure level " + str(level),
                              "configured categorical exchange table", True)
