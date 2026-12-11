"""Optional user-calibrated metastable pathways for the coarse-grained dwell clock."""
from dataclasses import dataclass
import numpy as np
from fabrication_gym.physics.units import KB


@dataclass(frozen=True)
class ThermalPath:
    """One directed basin transition. Coordinates and match radius in Å, rate prefactor in s⁻¹."""
    name: str
    atom_ids: tuple
    initial_A: tuple
    final_A: tuple
    barrier_eV: float
    prefactor_Hz: float
    match_radius_A: float

    def __post_init__(self):
        ids = np.asarray(self.atom_ids)
        if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu" or min(ids) < 0 or len(set(ids)) != len(ids):
            raise ValueError("Expected distinct nonnegative pathway atom IDs")
        for points in (self.initial_A, self.final_A):
            if np.shape(points) != (len(ids), 3) or not np.isfinite(points).all():
                raise ValueError("Expected one finite initial and final coordinate per pathway atom")
        if (not np.isfinite([self.barrier_eV, self.prefactor_Hz, self.match_radius_A]).all()
                or self.barrier_eV < 0 or min(self.prefactor_Hz, self.match_radius_A) <= 0):
            raise ValueError("Invalid activation barrier, prefactor or basin radius")

    @classmethod
    def from_vibrations(cls, name, atom_ids, initial_A, final_A, match_radius_A, *,
                        minimum_energy_eV, saddle_energy_eV, minimum_quanta_eV, saddle_quanta_eV,
                        zero_tolerance_eV=1e-6):
        """Classical harmonic transition-state theory using ASE-style vibrational energies.

        The minimum and first-order saddle must have the same active degrees of freedom.
        Supply arrays of ħω in eV (imaginary for unstable modes), from the same calculator.
        """
        from scipy.constants import physical_constants
        minimum = np.asarray(minimum_quanta_eV, dtype=complex)
        saddle = np.asarray(saddle_quanta_eV, dtype=complex)
        if (minimum.ndim != 1 or saddle.shape != minimum.shape or not len(minimum)
                or not np.isfinite(minimum).all() or not np.isfinite(saddle).all()
                or not np.isfinite(zero_tolerance_eV) or zero_tolerance_eV <= 0):
            raise ValueError("Expected matched, finite vibrational spectra")
        zero = zero_tolerance_eV
        if ((minimum.real < -zero).any() or (saddle.real < -zero).any()
                or (abs(minimum.imag) > zero).any() or (abs(saddle.imag) > zero).sum() != 1):
            raise ValueError("Require a stable minimum and exactly one unstable saddle mode")
        stable_min = minimum.real[minimum.real > zero]
        stable_saddle = saddle.real[(saddle.real > zero) & (abs(saddle.imag) <= zero)]
        if len(stable_min) != len(stable_saddle)+1:
            raise ValueError("Translation and other zero modes must match between the two spectra")
        h_eV_s = physical_constants["Planck constant in eV/Hz"][0]
        prefactor = np.exp(np.log(stable_min).sum()-np.log(stable_saddle).sum())/h_eV_s
        return cls(name, atom_ids, initial_A, final_A, saddle_energy_eV-minimum_energy_eV,
                   prefactor, match_radius_A)

    def rate(self, positions, box, pbc, temperature):
        delta = positions[list(self.atom_ids)] - self.initial_A
        delta -= pbc * box * np.rint(delta / box)
        if np.any(np.linalg.norm(delta, axis=1) > self.match_radius_A):
            return 0.
        return self.prefactor_Hz * np.exp(-self.barrier_eV / (KB*temperature))
