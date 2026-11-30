"""Optional, deterministic CPU force callback for small GFN1-xTB recoil diagnostics."""

import jax
import jax.numpy as jnp
import numpy as np
from ase import Atoms
from ase.calculators.calculator import CalculationFailed

from .potentials import Neighbors, register_potential


class TightBinding:
    """tblite owns its periodic sums. JAX MD consumes energy and gradient.

    A slab uses an unwrapped, open nuclear z coordinate. At finite vacuum the
    electronic calculation can remain sensitive to the third repeat distance.
    """

    def __init__(self, species, box, *, capacity, pbc):
        try:
            from tblite.ase import TBLite
        except ModuleNotFoundError as exc:
            if exc.name not in ("tblite", "tblite.ase"):
                raise
            raise ImportError("GFN1-xTB requires the optional graphene-fabrication-env[reactive] installation") from exc

        self.calculator = TBLite
        self.species = np.asarray(species)
        self.box = jnp.asarray(box)
        self.periodic = tuple(pbc)

    def allocate(self, x):
        return Neighbors(jnp.zeros(0), jnp.zeros(0, dtype=int), jnp.array(False))

    def update(self, x, neighbors):
        return neighbors

    def checked(self, x):
        # Cold electronic initialization on every evaluation makes forces independent
        # of callback order, previous trajectories and checkpoint restart history.
        a = Atoms(
            numbers=self.species,
            positions=np.asarray(x),
            cell=np.asarray(self.box),
            pbc=self.periodic,
        )
        a.calc = self.calculator(
            method="GFN1-xTB", electronic_temperature=300, verbosity=0
        )
        f = a.get_forces()
        return a.get_potential_energy(), f

    def evaluate(self, x, neighbors):
        def singlepoint(xyz):
            if not np.isfinite(xyz).all():
                return np.asarray(np.nan), np.full(np.shape(xyz), np.nan)
            try:
                u, f = self.checked(xyz)
                return np.asarray(u, dtype=float), -f
            except CalculationFailed:
                # AtomicMotion retains the last finite MD state on an electronic failure.
                return np.asarray(np.nan), np.full(np.shape(xyz), np.nan)

        shape = (
            jax.ShapeDtypeStruct((), x.dtype),
            jax.ShapeDtypeStruct(x.shape, x.dtype),
        )
        return jax.pure_callback(singlepoint, shape, x)


def enable_tight_binding():
    from .potentials import POTENTIALS

    if "gfn1-xtb" not in POTENTIALS:
        register_potential("gfn1-xtb", TightBinding)
