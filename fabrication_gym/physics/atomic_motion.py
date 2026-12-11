"""Identity-preserving slab MD. Public units are eV, Å, amu and fs."""

from dataclasses import dataclass
from functools import lru_cache, partial
import json

import jax
import jax.numpy as jnp
from jax_md import simulate
import numpy as np
from scipy.optimize import minimize

from fabrication_gym.physics.geometry import masses
from fabrication_gym.physics.potentials import POTENTIALS
from fabrication_gym.physics.units import FS, KB

PBC = (True, True, False)


@dataclass(frozen=True)
class MotionConfig:
    dt_fs: float = 0.5
    guide_steps: int = 180
    relax_steps: int = 96
    hold_steps: int = 32
    impact_steps: int = 96
    stride: int = 4
    spring: float = 70.0  # eV/Å², per guided nucleus
    damping_fs: float = 10.0  # cold Langevin bath during guidance and recovery
    temperature_K: float = 0.0
    beam_keV: float = 60.0
    recoil_eV: float | None = None  # controlled single impulse per dose unit
    directions: tuple = ((0.0, 0.0, 1.0),)
    extended_actions: bool = False
    buckling_sign: int = 0
    min_buckling_A: float = 0.15
    initial_buckling_sign: int = 1
    pbc: tuple = PBC
    potential: str = "tersoff"
    neighbor_capacity: int = 12
    guide_reference: str = "sheet"  # historical sheet median, or local three-neighbor plane

    minimizer: str = "reference"

    def __post_init__(self):
        if self.minimizer not in ("reference", "compact_v1") or (self.minimizer == "compact_v1" and self.potential != "tersoff"):
            raise ValueError("Choose a supported minimization kernel for this potential")
        periodic = np.asarray(self.pbc)
        if periodic.shape != (3,) or periodic.dtype != bool:
            raise ValueError("Supply three boolean periodic boundary flags")
        object.__setattr__(self, "pbc", tuple(map(bool, periodic)))
        if self.potential not in POTENTIALS or type(self.neighbor_capacity) is not int or self.neighbor_capacity < 1:
            raise ValueError("Choose a registered potential and positive neighbor capacity")
        if self.initial_buckling_sign not in (-1, 1):
            raise ValueError("Initial buckling sign must be +1 or -1")
        if self.guide_reference not in ("sheet", "local_plane"):
            raise ValueError("Choose sheet or local_plane for the guiding reference")
        steps = (self.guide_steps, self.relax_steps, self.hold_steps, self.impact_steps, self.stride)
        if any(type(k) is not int or k < 1 for k in steps):
            raise ValueError("MD step counts and recording stride must be positive integers")
        positive = (self.dt_fs, self.spring, self.damping_fs, self.beam_keV)
        if not np.isfinite(positive).all() or min(positive) <= 0:
            raise ValueError("Timestep, stiffness, damping time and beam energy must be positive")
        if (
            not np.isfinite(self.temperature_K)
            or self.temperature_K < 0
            or (self.recoil_eV is not None and (not np.isfinite(self.recoil_eV) or self.recoil_eV < 0))
        ):
            raise ValueError("Temperature and optional recoil energy must be nonnegative")
        d = np.asarray(self.directions, float)
        if (
            d.ndim != 2
            or d.shape[1] != 3
            or not len(d)
            or not np.isfinite(d).all()
            or (np.linalg.norm(d, axis=1) == 0).any()
        ):
            raise ValueError("Supply at least one finite nonzero beam axis")
        if (
            self.buckling_sign not in (-1, 0, 1)
            or not np.isfinite(self.min_buckling_A)
            or self.min_buckling_A < 0
        ):
            raise ValueError("Use a buckling sign of -1, 0 or 1 and a nonnegative height")


def restraint(x, pair, centers, spring, box, pbc=PBC):
    delta = x[pair] - centers
    delta -= jnp.rint(delta / box) * box * jnp.array(pbc)
    return 0.5 * spring * jnp.sum(delta**2)


def _integration(model, pbc):
    gradient = jax.value_and_grad(restraint)

    def shift(position, displacement):
        return position + displacement  # carry the continuous image; force uses minimum image

    def integrate(state, neighbors, pair, centers, springs, noise, decay, dt, external):
        def tick(carry, control):
            s, nbr = carry
            center, stiffness, thermal = control
            s = simulate.momentum_step(s, dt / 2)
            s = simulate.position_step(s, shift, dt / 2)
            midpoint = s.position[pair]
            before_bath = s.momentum
            s = s.set(momentum=decay * s.momentum + thermal)
            heat = jnp.sum((s.momentum - before_bath) * (s.momentum + before_bath) / (2 * s.mass))
            s = simulate.position_step(s, shift, dt / 2)
            nbr = model.update(s.position, nbr)
            energy, grad = model.evaluate(s.position, nbr)
            bias, grad_bias = gradient(s.position, pair, center, stiffness, model.box, pbc)
            total_force = -grad - grad_bias
            if external is not None:
                total_force = total_force + external
            s = simulate.momentum_step(s.set(force=total_force), dt / 2)
            return (s, nbr), (s.position, s.momentum, -grad, -grad_bias, energy, bias,
                              nbr.overflow, heat, midpoint)

        return jax.lax.scan(tick, (state, neighbors), (centers, springs, noise))

    return integrate


@lru_cache(maxsize=12)
def _kernel(species, box, pbc=PBC, potential="tersoff", capacity=12):
    model = POTENTIALS[potential](species, box, capacity=capacity, pbc=pbc)
    return model, jax.jit(_integration(model,pbc))


@lru_cache(maxsize=16)
def _shared_operations(count, box, pbc, capacity):
    # Atom order and silicon identities are input arrays. Compiled functions
    # can therefore be reused for different substitution patterns of this size.
    from copy import copy
    from fabrication_gym.physics.potentials import Tersoff
    template = Tersoff((6,)*count,box,capacity=capacity,pbc=pbc)

    def typed(types):
        model = copy(template)
        model.types = types
        model.allocate = partial(Tersoff.allocate.__wrapped__,model)
        model.evaluate = jax.value_and_grad(model.energy)
        return model

    @jax.jit
    def allocate(types,x):
        return typed(types).allocate(x)

    @jax.jit
    def evaluate(types,x,neighbors):
        return typed(types).evaluate(x,neighbors)

    @jax.jit
    def integrate(types,*args):
        return _integration(typed(types),pbc)(*args)
    return template, allocate, evaluate, integrate


@lru_cache(maxsize=32)
def _compact_kernel(species,box,pbc,potential,capacity):
    from copy import copy
    if potential != "tersoff":
        raise ValueError("Shared hybrid kernels require Tersoff89")
    template,allocate,evaluate,integrate = _shared_operations(len(species),box,pbc,capacity)
    model = copy(template)
    model.types = jnp.asarray(np.asarray(species)==14,dtype=jnp.int32)
    model.allocate = partial(allocate,model.types)
    model.evaluate = partial(evaluate,model.types)
    return model,partial(integrate,model.types)


@lru_cache(maxsize=256)
def _minimum(species, box, coordinates, model_options, minimizer="reference"):
    kernel = _compact_kernel if minimizer == "compact_v1" else _kernel
    model, _ = kernel(species, box, *model_options)

    evaluate = model.checked
    if minimizer == "compact_v1":
        from fabrication_gym.physics.compact_tersoff import checked
        evaluate = partial(checked, model)

    def objective(flat):
        energy, force = evaluate(flat.reshape(-1, 3))
        return energy, -force.ravel()

    result = minimize(
        objective,
        coordinates,
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-15, gtol=0.008, maxiter=600, maxls=40),
    )
    if not result.success or np.linalg.norm(result.jac.reshape(-1, 3), axis=1).max() > 0.03:
        raise ValueError(f"Preparation did not relax: {result.message}")
    return result.x.reshape(-1, 3)


class AtomicMotion:
    def __init__(self, positions, species, box, config=None, seed=0, *, relax=False, velocities=None):
        self.config = config or MotionConfig()
        self.species = np.array(species, int)
        self.box = np.array(box, float)
        self.mass_u = masses(self.species)
        self.mass_u.flags.writeable = self.species.flags.writeable = False
        self.rng = np.random.default_rng(seed)
        z, cell = tuple(self.species), tuple(self.box)
        model_options = (self.config.pbc, self.config.potential, self.config.neighbor_capacity)
        kernel = _compact_kernel if self.config.minimizer == "compact_v1" else _kernel
        self.model, self._run = kernel(z, cell, *model_options)
        x = np.array(positions, float)
        if x.shape != (len(z), 3) or not np.isfinite(x).all():
            raise ValueError("Invalid atomic coordinates")
        if relax:
            x = _minimum(z, cell, tuple(x.ravel()), model_options, self.config.minimizer).copy()
        self.neighbors = self.model.allocate(jnp.asarray(x))
        self.energy, self.physical_force = self.model.checked(x)
        mass = self.mass_u[:, None]
        if velocities is None:
            p = self.rng.normal(size=x.shape) * np.sqrt(mass * KB * self.config.temperature_K)
            p -= mass * p.sum(axis=0) / mass.sum()
        else:
            if np.shape(velocities) != x.shape or not np.isfinite(velocities).all():
                raise ValueError("Invalid atomic velocities")
            with np.errstate(over="ignore"):
                p = np.asarray(velocities) * mass * FS
        with np.errstate(over="ignore", invalid="ignore"):
            if not np.isfinite(np.sum(p * p / mass)):
                raise ValueError("Initial momenta or kinetic energy exceed the numerical range")
        self.state = simulate.NVEState(*map(jnp.asarray, (x, p, self.physical_force, mass)))
        self.bias_force = np.zeros_like(x)
        self.bias = self.time_fs = 0.0
        self.last_trace = []
        self.last_dynamics = "initial"

    def snapshot(self):
        return self._frame(
            np.asarray(self.state.position),
            np.asarray(self.state.momentum),
            self.physical_force,
            self.bias_force,
            self.energy,
            self.bias,
            self.time_fs,
        )

    def _frame(self, x, p, f, g, u, b, t):
        wrapped = np.where(self.config.pbc, x % self.box, x)
        return dict(
            positions=wrapped,
            unwrapped=x.copy(),
            velocities=p / (self.mass_u[:, None] * FS),
            forces=f.copy(),
            guiding_forces=g.copy(),
            potential_eV=float(u),
            guiding_eV=float(b),
            kinetic_eV=float(np.sum(p * p / self.mass_u[:, None]) * 0.5),
            time_fs=float(t),
        )

    def restore_frame(self, frame, *, external_force):
        """Truncate a block to a finite diagnostic frame after a structural failure."""
        x = jnp.asarray(frame["unwrapped"])
        self.physical_force = frame["forces"].copy()
        self.bias_force = frame["guiding_forces"].copy()
        self.state = self.state.set(
            position=x,
            momentum=jnp.asarray(frame["velocities"] * self.mass_u[:, None] * FS),
            force=jnp.asarray(self.physical_force + self.bias_force + external_force),
        )
        self.neighbors = self.model.allocate(x)
        self.energy = frame["potential_eV"]
        self.bias = frame["guiding_eV"]
        self.time_fs = frame["time_fs"]

    def kick(self, atom, delta_v):
        dv = np.asarray(delta_v, float)
        if (
            not isinstance(atom, (int, np.integer))
            or isinstance(atom, (bool, np.bool_))
            or not 0 <= atom < len(self.species)
            or dv.shape != (3,)
            or not np.isfinite(dv).all()
        ):
            raise ValueError("A kick needs an atom ID and finite velocity increment")
        momentum = np.asarray(self.state.momentum)
        old = momentum[atom]
        with np.errstate(over="ignore", invalid="ignore"):
            dp = dv * self.mass_u[atom] * FS
            work = float((old + 0.5 * dp) @ dp / self.mass_u[atom])
            updated = momentum.copy()
            updated[atom] += dp
            if not np.isfinite(work) or not np.isfinite(np.sum(updated**2 / self.mass_u[:, None])):
                raise ValueError("Recoil exceeds the numerical range of the MD state")
        self.state = self.state.set(momentum=self.state.momentum.at[atom].add(dp))
        self.last_dynamics = "impact_driven"
        return work

    def advance(
        self,
        steps,
        *,
        pair=(0, 1),
        centers=None,
        springs=None,
        temperature=None,
        damping_fs=None,
        record=True,
        phase="Unbiased force-driven MD",
        external_force=None,
    ):
        """centers and springs include the old-time control and every new-time control."""
        cfg = self.config
        self.last_trace = []
        if not isinstance(steps, (int, np.integer)) or isinstance(steps, (bool, np.bool_)) or steps < 1:
            raise ValueError("Positive integer integration length required")
        pair = np.asarray(pair)
        if (
            pair.shape != (2,)
            or pair.dtype.kind not in "iu"
            or pair[0] == pair[1]
            or (pair < 0).any()
            or (pair >= len(self.species)).any()
        ):
            raise ValueError("Select two distinct existing atom IDs")
        centers = np.zeros((steps + 1, 2, 3)) if centers is None else np.asarray(centers, float)
        springs = np.zeros(steps + 1) if springs is None else np.asarray(springs, float)
        if (
            centers.shape != (steps + 1, 2, 3)
            or springs.shape != (steps + 1,)
            or (springs < 0).any()
            or not all(np.isfinite(a).all() for a in (centers, springs))
        ):
            raise ValueError("Invalid moving restraint schedule")
        if damping_fs is not None and (not np.isfinite(damping_fs) or damping_fs <= 0):
            raise ValueError("Positive bath damping time required")
        temp = cfg.temperature_K if temperature is None else temperature
        if not np.isfinite(temp) or temp < 0:
            raise ValueError("Bath temperature must be nonnegative")
        if external_force is not None:
            external_force = np.asarray(external_force, dtype=float)
            if external_force.shape != self.state.position.shape or not np.isfinite(external_force).all():
                raise ValueError("External force must be a finite (N, 3) array in eV/Å")
        decay = 1.0 if damping_fs is None else np.exp(-cfg.dt_fs / damping_fs)
        noise = np.zeros((steps, len(self.species), 3))
        if decay < 1 and temp > 0:
            noise = self.rng.normal(size=noise.shape) * np.sqrt(
                KB * temp * (1 - decay**2) * self.mass_u[:, None]
            )
        x = np.asarray(self.state.position)
        delta = x[pair] - centers[0]
        delta -= np.rint(delta / self.box) * self.box * self.config.pbc
        old_force = self.physical_force.copy()
        if external_force is not None:
            old_force += external_force
        old_force[pair] -= springs[0] * delta
        state = self.state.set(force=jnp.asarray(old_force))
        (end, nbr), output = self._run(
            state,
            self.neighbors,
            pair,
            centers[1:],
            springs[1:],
            noise,
            decay,
            cfg.dt_fs / FS,
            external_force,
        )
        initial_pair = x[pair]
        x, p, f, g, u, b, overflow, heat, midpoint = map(np.asarray, output)
        with np.errstate(over="ignore", invalid="ignore"):
            finite_kinetic = np.isfinite(np.sum(p * p / self.mass_u[None, :, None], axis=(1, 2)))
        good = (
            ~overflow
            & finite_kinetic
            & np.isfinite(u)
            & np.isfinite(b)
            & np.isfinite(heat)
            & np.logical_and.reduce([np.isfinite(a).all(axis=(1, 2)) for a in (x, p, f, g)])
        )
        bad = np.flatnonzero(~good)
        n = int(bad[0]) if len(bad) else steps
        protocol = np.zeros(n)
        guide_work = np.zeros(n)
        if n and (np.any(springs[: n + 1]) or self.bias):

            def delta(points, targets):
                d = points - targets
                return d - np.rint(d / self.box) * self.box * cfg.pbc

            # Change the guide parameters at the middle drift position, keeping
            # the atoms fixed. Include switching the old restraint on or off.
            d0 = delta(midpoint[:n], centers[:n])
            d1 = delta(midpoint[:n], centers[1 : n + 1])
            protocol = 0.5 * (
                springs[1 : n + 1] * np.sum(d1 * d1, axis=(1, 2)) - springs[:n] * np.sum(d0 * d0, axis=(1, 2))
            )
            end_pair = x[:n, pair]
            start_pair = np.concatenate((initial_pair[None], end_pair[:-1]))
            start_delta = delta(start_pair, centers[:n])
            protocol[0] += 0.5 * springs[0] * np.sum(start_delta[0] ** 2) - self.bias
            start_force = -springs[:n, None, None] * start_delta
            guide_work = 0.5 * np.sum((start_force + g[:n, pair]) * (end_pair - start_pair), axis=(1, 2))
        indices = list(range(cfg.stride - 1, n, cfg.stride)) if record else []
        if n and (not indices or indices[-1] != n - 1):
            indices.append(n - 1)
        self.last_trace = [
            dict(
                **self._frame(x[i], p[i], f[i], g[i], u[i], b[i], self.time_fs + (i + 1) * cfg.dt_fs),
                phase=phase,
            )
            for i in indices
        ]
        # Each retained sample includes transfers since the last retained
        # sample, including unrecorded ticks when the stride exceeds one.
        first = 0
        for i, frame in zip(indices, self.last_trace):
            interval = slice(first, i + 1)
            frame["transfers_eV"] = dict(
                bath_heat=float(np.sum(heat[interval])),
                guide_protocol=float(np.sum(protocol[interval])),
                guide_force_work=float(np.sum(guide_work[interval])),
            )
            first = i + 1
        if n:
            self.last_dynamics = (
                "guided"
                if np.any(springs[: n + 1])
                else "external_force"
                if external_force is not None
                else "unbiased"
            )
            if n < steps:
                end = state.set(
                    position=jnp.asarray(x[n - 1]),
                    momentum=jnp.asarray(p[n - 1]),
                    force=jnp.asarray(
                        f[n - 1] + g[n - 1] + (0.0 if external_force is None else external_force)
                    ),
                )
                nbr = self.model.allocate(end.position)
            self.state, self.neighbors = end, nbr
            self.energy, self.bias = float(u[n - 1]), float(b[n - 1])
            self.physical_force, self.bias_force = f[n - 1], g[n - 1]
            self.time_fs += n * cfg.dt_fs
        if n < steps:
            raise FloatingPointError(
                f"Nonfinite state or neighbor overflow at {self.time_fs + cfg.dt_fs:g} fs"
            )
        return self.last_trace

    def checkpoint_arrays(self):
        """Native momentum and cached neighbors are required for bitwise continuation."""
        leaves = jax.tree.leaves(self.neighbors)
        return dict(
            native_momentum=np.asarray(self.state.momentum),
            native_force=np.asarray(self.state.force),
            neighbor_leaves=len(leaves),
            **{f"neighbor_{i}": np.asarray(v) for i, v in enumerate(leaves)},
        )

    def restore_checkpoint(self, arrays, frame):
        leaves, structure = jax.tree.flatten(self.neighbors)
        if int(arrays["neighbor_leaves"]) != len(leaves):
            raise ValueError("Incompatible neighbor state in checkpoint")
        restored = []
        for i, template in enumerate(leaves):
            value = arrays[f"neighbor_{i}"]
            if value.shape != template.shape or value.dtype != template.dtype:
                raise ValueError("Incompatible neighbor array in checkpoint")
            restored.append(jnp.asarray(value))
        p, f = arrays["native_momentum"], arrays["native_force"]
        if p.shape != self.state.position.shape or f.shape != p.shape:
            raise ValueError("Incompatible native MD state in checkpoint")
        if not np.allclose(p / (self.mass_u[:, None] * FS), frame["velocities"], atol=1e-14, rtol=1e-14):
            raise ValueError("Momentum and velocity disagree in checkpoint")
        neighbors = jax.tree.unflatten(structure, restored)
        if bool(neighbors.overflow):
            raise ValueError("Cannot resume with an overflowed neighbor list")
        if self.config.potential == "tersoff":
            expected = self.model.allocate(neighbors.reference)
            if not np.array_equal(expected.index, neighbors.index) or bool(expected.overflow):
                raise ValueError("Neighbor indices disagree with their reference geometry")
        if not np.allclose(self.physical_force, frame["forces"], rtol=1e-10, atol=1e-9) or not np.isclose(
            self.energy, frame["potential_eV"], rtol=1e-12, atol=1e-9
        ):
            raise ValueError("Checkpoint energies or forces disagree with the current potential")
        self.neighbors = neighbors
        self.state = self.state.set(
            position=jnp.asarray(frame["unwrapped"]), momentum=jnp.asarray(p), force=jnp.asarray(f)
        )
        self.energy, self.bias = float(frame["potential_eV"]), float(frame["guiding_eV"])
        self.physical_force, self.bias_force = frame["forces"].copy(), frame["guiding_forces"].copy()
        self.time_fs = float(frame["time_fs"])

    def save(self, path, *, mode=None):
        from dataclasses import asdict

        f = self.snapshot()
        np.savez_compressed(
            path,
            **f,
            **self.checkpoint_arrays(),
            dynamics=self.last_dynamics,
            mode=mode or self.last_dynamics,
            species=self.species,
            mass_u=self.mass_u,
            box=self.box,
            pbc=self.config.pbc,
            config=json.dumps(asdict(self.config)),
            rng=json.dumps(self.rng.bit_generator.state),
        )

    @classmethod
    def load(cls, path):
        """Resume an unbiased segment at an action boundary, including the bath RNG."""
        with np.load(path) as s:
            if np.any(s["guiding_forces"]) or float(s["guiding_eV"]) != 0:
                raise ValueError("Resume at a frame with guidance removed")
            engine = cls(
                s["unwrapped"],
                s["species"],
                s["box"],
                MotionConfig(**json.loads(str(s["config"]))),
                velocities=s["velocities"],
            )
            if "native_momentum" in s:
                engine.restore_checkpoint(s, s)
                engine.last_dynamics = str(s["dynamics"])
            engine.time_fs = float(s["time_fs"])
            engine.rng.bit_generator.state = json.loads(str(s["rng"]))
            return engine
