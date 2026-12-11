"""Optional coherent STEM illumination for laterally periodic slabs."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates

from .beam_model import ELEMENTARY_CHARGE_C


@dataclass(frozen=True)
class MultisliceTransport:
    """abTEM's Lobato independent-atom potentials with a focused, paraxial incident wave."""
    gpts: tuple = (128, 128)
    slice_A: float = 1.

    def __post_init__(self):
        if (len(self.gpts) != 2 or any(not isinstance(n, (np.integer,int)) or n < 4 for n in self.gpts)
                or not np.isfinite(self.slice_A) or self.slice_A <= 0):
            raise ValueError("Specify a positive slice thickness and two positive grid sizes")

    def flux(self, positions, species, focus, axis, box, pbc, keV, probe):
        import abtem
        from ase import Atoms
        if not np.array_equal(pbc, [True, True, False]) or abs(axis[2]) < 1e-8:
            raise ValueError("Multislice illumination requires an open-z, periodic-xy slab and a through-beam")
        if probe.convergence_mrad <= 0:
            raise ValueError("A coherent probe requires a positive aperture semiangle")
        # Reverse the ordering of the slices when illuminating the opposite face.
        direction = np.sign(axis[2])
        xyz = positions.copy()
        entrance = np.min(direction * xyz[:,2]) - self.slice_A
        xyz[:,2] = direction * xyz[:,2] - entrance
        height = float(xyz[:,2].max() + self.slice_A)
        specimen = Atoms(numbers=species, positions=xyz, cell=[*box[:2],height], pbc=[True,True,False])
        potential = abtem.Potential(specimen, gpts=self.gpts, slice_thickness=self.slice_A,
                                    parametrization="lobato", projection="infinite", exit_planes=1)
        depth = direction * focus[2] - entrance
        slope = axis[:2] / abs(axis[2])
        entry_xy = (focus[:2]-depth*slope) % box[:2]
        wave = abtem.Probe(energy=keV*1000, semiangle_cutoff=probe.convergence_mrad,
                           tilt=tuple(1000*np.arctan(slope)), defocus=depth)
        wave.grid.match(potential)
        waves = wave.multislice(potential, scan=[tuple(entry_xy)], lazy=False)
        intensity = np.abs(waves.array.reshape(-1,*self.gpts))**2
        planes = np.array(potential.exit_thicknesses)
        if len(planes) != len(intensity) or planes[0] != 0:
            raise RuntimeError("Expected an entrance wave and one wave per specimen slice")
        # Use the incident face of the atom's slice to avoid including its own scattering.
        layer = np.clip(np.searchsorted(planes, xyz[:,2], side="right")-1, 0, len(planes)-2)
        coords = (xyz[:,:2] / box[:2] * self.gpts).T
        local = np.empty(len(xyz))
        for k in np.unique(layer):
            keep = layer == k
            local[keep] = map_coordinates(intensity[k],coords[:,keep],order=1,mode="grid-wrap")
        pixel_area = np.prod(box[:2])/np.prod(self.gpts)
        return local * (probe.current_pA*1e-12 / ELEMENTARY_CHARGE_C) / (intensity[0].sum()*pixel_area)
