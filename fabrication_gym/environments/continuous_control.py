"""Direct, piecewise-constant external forces on a substitutional Si and one bonded C."""

from dataclasses import asdict, dataclass, replace
import gymnasium as gym
import numpy as np
from fabrication_gym.physics.atomic_motion import MotionConfig
from fabrication_gym.simulation.motion_transitions import MotionTransitions
from .motion_observations import bonds
from .lattice import Lattice, TargetStructure
from fabrication_gym.simulation.training_transitions import identify

TASKS = ("displacement", "buckling", "steering_3d", "exchange")


@dataclass(frozen=True)
class ControlConfig:
    max_force: float = 16.0  # eV/Å
    durations: tuple = (8, 16, 24)  # integration steps per pulse
    hold_steps: int = 16
    dt_fs: float = 0.5
    damping_fs: float = 40.0
    budget: int = 8
    record_stride: int = 1

    def __post_init__(self):
        scalar = (self.max_force, self.dt_fs, self.damping_fs)
        if not np.isfinite(scalar).all() or min(scalar) <= 0 or not self.durations:
            raise ValueError("Force, timestep, damping time and pulse lengths must be positive")
        counts = (*self.durations, self.hold_steps, self.budget, self.record_stride)
        if any(type(i) is not int or i < 1 for i in counts) or tuple(sorted(set(self.durations))) != tuple(
            self.durations
        ):
            raise ValueError("Use increasing positive pulse lengths and positive integer budgets")


@dataclass(frozen=True)
class GeometryGoal:
    kind: str
    sites: tuple  # desired site for Si, then selected C
    xyz: tuple  # Cartesian targets in Å in the reference sheet frame
    active: tuple  # which of the two atoms has a Cartesian goal
    axes: tuple
    tolerance_A: float
    buckling: int
    required_bonds: tuple
    forbidden_bonds: tuple

    def positions(self, lattice):
        return np.asarray(self.xyz)[list(self.active)]

    def as_dict(self):
        return asdict(self)


class ContinuousControlEnv(gym.Env):
    """Box action [atom selector, direction x/y/z, strength, pulse duration], all in [-1,1]."""

    mode = "continuous_control"
    metadata = {"render_modes": ["plotly"], "render_fps": 12}

    def __init__(
        self, task="displacement", config=None, lattice=None, split="train", record=False, render_mode=None
    ):
        if task not in TASKS or split not in ("train", "test", "any") or render_mode not in (None, "plotly"):
            raise ValueError("Invalid control task, split or render mode")
        self.task, self.split, self.config = task, split, config or ControlConfig()
        self.lattice = lattice or Lattice()
        md = MotionConfig(dt_fs=self.config.dt_fs, stride=1)
        self.transitions = MotionTransitions(self.lattice, self.mode, md)
        self.record, self.render_mode = record or render_mode == "plotly", render_mode
        self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)
        # Per-atom XYZ errors, displacement, velocities and physical forces; task and local diagnostics.
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (38,), dtype=np.float32)
        self._done = True
        self.frames = []

    @property
    def engine(self):
        return self.transitions.engine

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._done = True
        options = options or {}
        if seed is not None:
            self.action_space.seed(seed)
        kind = options.get("task", self.task)
        if kind not in TASKS:
            raise ValueError("Unknown geometry objective")
        ids = self.lattice.ids
        allowed = (
            ids if self.split == "any" else ids[(ids % 4 == 0) if self.split == "test" else (ids % 4 != 0)]
        )
        site = int(options["site"]) if "site" in options else int(self.np_random.choice(allowed))
        if site not in ids:
            raise ValueError("Si site outside lattice")
        neighbors = self.lattice.neighbors[site]
        other = (
            int(options["carbon_site"]) if "carbon_site" in options else int(self.np_random.choice(neighbors))
        )
        if other not in neighbors:
            raise ValueError("Select a carbon adjacent to the initial Si")
        self.site_task = TargetStructure((site,), (other,), "single", tuple(map(int, ids)))
        sign = options.get("initial_sign", int(self.np_random.choice([-1, 1])) if kind == "buckling" else 1)
        self.transitions.config = replace(self.transitions.config, initial_buckling_sign=sign)
        self.transitions.reset(self.site_task, self.np_random, self.config.budget)
        self.original = self.transitions.original.copy()
        self.pair = np.array([0, np.flatnonzero(self.original == other)[0]], int)
        initial = self.engine.snapshot()
        self.reference = initial["unwrapped"].copy()
        self.reference_bonds = bonds(self.lattice, self.reference, self.engine.species)
        self.spectators = np.linalg.norm(self.lattice.delta(self.reference - self.reference[0]), axis=1) > 3.0
        self.target = self._goal(kind, site, other, options)
        self.steps = self.total_reward = self.work = self.effort = 0
        self.success = False
        self.episode_context = {"seed": seed}
        self.frames = []
        self.state = self.measure(initial)
        if self._candidate(self.state):
            raise ValueError("The selected starting geometry already satisfies the target")
        self._done = False
        self.last_action = {}
        if self.record:
            self._record(
                initial, np.zeros_like(self.reference), self.state, "Relaxed specimen", "initial", 0, 0
            )
        return self._obs(), self._info("initial")

    def _goal(self, kind, site, other, opts):
        xyz = self.reference[self.pair].copy()
        active = (0,)
        axes = (True, True, True)
        sg = 0
        tol = 0.09
        dest = (site, other)
        if kind in ("displacement", "steering_3d"):
            dz = float(self.np_random.uniform(0.28, 0.46)) * self.np_random.choice([-1, 1])
            offset = np.array([0.0, 0.0, dz])
            if kind == "steering_3d":
                offset[:2] = self.np_random.uniform(0.10, 0.21, 2) * self.np_random.choice([-1, 1], 2)
                tol = 0.105
            offset = np.asarray(opts.get("offset", offset), float)
            if offset.shape != (3,):
                raise ValueError("Supply three Cartesian offset components in Å")
            xyz[0] += offset
        elif kind == "buckling":
            sg = -self.transitions.config.initial_buckling_sign
            xyz[0, 2] = 2 * np.median(self.reference[:, 2]) - xyz[0, 2]
            tol = 0.48
        else:
            dest = (other, site)
            xyz = self.lattice.positions[list(dest)].copy()
            axes = (True, True, False)
            active = (0, 1)
            tol = 0.38
        if "target_xyz" in opts:
            override = np.asarray(opts["target_xyz"], float)
            if override.shape != (len(active), 3):
                raise ValueError("Supply one xyz point per actively targeted atom")
            xyz[list(active)] = override
        tol = float(opts.get("tolerance_A", tol))
        sg = opts.get("buckling_sign", sg)
        if not np.isfinite(xyz).all() or not np.isfinite(tol) or tol <= 0 or sg not in (-1, 0, 1):
            raise ValueError("Invalid geometry target")
        expected = self.original.copy()
        expected[self.pair] = dest
        self.expected_sites = expected
        self.expected_bonds = self.lattice.adj[np.ix_(expected, expected)]
        local = np.zeros(len(expected), bool)
        local[self.pair] = True
        required = tuple(
            map(
                tuple,
                np.argwhere(np.triu(self.expected_bonds & (local[:, None] | local[None, :]), 1)).tolist(),
            )
        )
        forbidden = tuple(
            map(tuple, np.argwhere(np.triu(self.reference_bonds & ~self.expected_bonds, 1)).tolist())
        )

        def requested_bonds(key, pairs, bonded):
            result = set(pairs)
            for pair in opts.get(key, ()):
                if len(pair) != 2 or any(
                    not isinstance(i, (int, np.integer)) or i not in self.lattice.ids for i in pair
                ):
                    raise ValueError("Expected a pair of atom IDs from this sheet")
                a, b = sorted(map(int, pair))
                if a == b or bool(self.expected_bonds[a, b]) != bonded:
                    raise ValueError("Bond constraint conflicts with the requested substitutional topology")
                result.add((a, b))
            return tuple(sorted(result))

        required = requested_bonds("required_bonds", required, True)
        forbidden = requested_bonds("forbidden_bonds", forbidden, False)
        return GeometryGoal(
            kind, dest, tuple(map(tuple, xyz.tolist())), active, axes, tol, int(sg), required, forbidden
        )

    def measure(self, md):
        x = md["unwrapped"]
        drift = np.mean(x[self.spectators] - self.reference[self.spectators], axis=0)
        error = self.lattice.delta(np.array(self.target.xyz) + drift - x[self.pair]) * self.target.axes
        graph = bonds(self.lattice, x, self.engine.species)
        neighbors = graph[0]
        h = x[0, 2] - x[neighbors, 2].mean() if neighbors.any() else 0.0
        local_bad = sum(not graph[a, b] for a, b in self.target.required_bonds) + sum(
            graph[a, b] for a, b in self.target.forbidden_bonds
        )
        displacement = self.lattice.delta(x[self.pair] - self.reference[self.pair] - drift)
        distances = np.linalg.norm(error[list(self.target.active)], axis=1)
        # Whole-sheet site and topology checks are evaluated only at candidate endpoints.
        return dict(
            error=error,
            distance=float(distances.max()),
            mean_distance=float(distances.mean()),
            drift=drift,
            displacement=displacement,
            bad_bonds=int(local_bad),
            height=float(h),
            graph_ok=np.array_equal(graph, self.expected_bonds),
            coord=graph[self.pair].sum(axis=1),
            speed=float(np.max(np.linalg.norm(md["velocities"][self.pair], axis=1))),
            md=md,
        )

    def _candidate(self, s):
        return (
            s["distance"] <= self.target.tolerance_A
            and s["bad_bonds"] == 0
            and s["graph_ok"]
            and (not self.target.buckling or self.target.buckling * s["height"] >= 0.30)
            and s["speed"] <= 0.035
        )

    def verified(self, s):
        if not self._candidate(s):
            return False
        try:
            actual = identify(self.lattice, s["md"]["unwrapped"] - s["drift"], self.engine.species)
        except ValueError:
            return False
        return np.array_equal(actual, self.expected_sites)

    def _obs(self):
        s = self.state
        active = np.isin([0, 1], self.target.active)
        features = np.r_[
            np.tanh(s["error"] * np.array(active)[:, None] * 2).ravel(),
            np.tanh(s["displacement"]).ravel(),
            np.tanh(s["md"]["velocities"][self.pair] / 0.045).ravel(),
            np.tanh(s["md"]["forces"][self.pair] / 6).ravel(),
            np.equal(TASKS, self.target.kind),
            active,
            np.tanh(s["height"]),
            self.target.buckling,
            np.minimum(s["coord"] / 5, 1),
            np.tanh(s["bad_bonds"] / 3),
            self.steps / self.config.budget,
            self.target.tolerance_A / (1 + self.target.tolerance_A),
            np.tanh(s["speed"] / 0.04),
        ]
        return features.astype(np.float32)

    def decode(self, action):
        from .actions import decode_force
        return decode_force(action, self.pair, self.config.max_force, self.config.durations)

    def _danger(self, frames):
        # Check every integration step, independently of the export stride.
        x = np.array([f["unwrapped"] for f in frames])
        i, j = np.triu_indices(len(self.reference), 1)
        delta = self.lattice.delta(x[:, i] - x[:, j])
        collision = (np.einsum("fij,fij->fi", delta, delta) < 0.85**2).any(axis=1)
        escaped = np.max(np.abs(x[:, :, 2] - np.median(x[:, :, 2], axis=1)[:, None]), axis=1) > 3.8
        if (collision | escaped).any():
            k = int(np.flatnonzero(collision | escaped)[0])
            return ("collision" if collision[k] else "escaped"), frames[k]["time_fs"]
        return "", None

    def _info(self, event):
        s = self.state
        return dict(
            mode=self.mode,
            task=self.target.kind,
            event=event,
            success=bool(self.success),
            steps=self.steps,
            error_A=s["distance"],
            buckling_A=s["height"],
            bad_bonds=s["bad_bonds"],
            effort=self.effort,
            work_eV=self.work,
            time_fs=self.engine.time_fs,
        )

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset before the next control action")
        atom, force, n = self.decode(action)
        cfg = self.config
        applied = np.zeros_like(self.reference)
        applied[atom] = force
        old = self.state
        start = old["md"]["unwrapped"][atom]
        self.steps += 1
        self.last_action = dict(
            target_atom=atom, force_eV_A=force.tolist(), steps=n, duration_fs=n * cfg.dt_fs
        )
        blocks = []
        cause, first_bad = "", None
        held = False
        try:
            pulse = self.engine.advance(
                n, external_force=applied, damping_fs=cfg.damping_fs, phase="Policy-selected external force"
            )
            blocks.append((pulse, applied))
            cause, first_bad = self._danger(pulse)
            if not cause:
                hold = self.engine.advance(cfg.hold_steps, phase="Force-off NVE hold")
                blocks.append((hold, np.zeros_like(applied)))
                cause, first_bad = self._danger(hold)
                if not cause and self.verified(self.measure(pulse[-1])):
                    held = all(self.verified(self.measure(f)) for f in hold)
        except (FloatingPointError, OverflowError) as err:
            failed = self.engine.last_trace
            if failed:
                blocks.append((failed, applied if not blocks else np.zeros_like(applied)))
            cause = str(err)
        self.state = self.measure(self.engine.snapshot())
        pulse_frames = blocks[0][0] if blocks else []
        work_before = self.work
        duration = (pulse_frames[-1]["time_fs"] - old["md"]["time_fs"]) if pulse_frames else 0.0
        pulse_end = pulse_frames[-1]["unwrapped"][atom] if pulse_frames else start
        self.work += float(force @ (pulse_end - start))
        effort = float(np.dot(force, force) * duration / (cfg.max_force**2 * cfg.dt_fs * max(cfg.durations)))
        self.effort += effort
        self.success = bool(held and not cause)
        s = self.state
        terms = dict(
            progress=5 * (old["mean_distance"] - s["mean_distance"]) if not cause else 0.0,
            bonds=0.3 * (old["bad_bonds"] - s["bad_bonds"]) if not cause else 0.0,
            buckling=0.5 * self.target.buckling * (s["height"] - old["height"]) if not cause else 0.0,
            completion=5.0 * self.success,
            effort=-0.12 * effort,
            time=-0.025,
            damage=-0.09 * s["bad_bonds"],
            instability=-4.0 * bool(cause),
        )
        reward = float(sum(terms.values()))
        self.total_reward += reward
        event = cause or ("stable target" if self.success else "control")
        terminated = bool(self.success or cause)
        truncated = not terminated and self.steps >= cfg.budget
        self._done = terminated or truncated
        if self.record:
            if not blocks:
                self._record(
                    s["md"],
                    np.zeros_like(applied),
                    s,
                    "Last finite state",
                    event,
                    reward,
                    self.work,
                    self.total_reward,
                )
            for frames, vectors in blocks:
                for i, frame in enumerate(frames):
                    if i % cfg.record_stride and i != len(frames) - 1:
                        continue
                    end = frame is blocks[-1][0][-1]
                    running_work = (
                        work_before + float(force @ (frame["unwrapped"][atom] - start))
                        if frames is pulse_frames
                        else self.work
                    )
                    self._record(
                        frame,
                        vectors,
                        self.measure(frame),
                        frame["phase"],
                        event if end else "in progress",
                        reward if end else 0.0,
                        running_work,
                        self.total_reward if end else self.total_reward - reward,
                    )
        info = dict(
            **self._info(event), action=self.last_action.copy(), reward_terms=terms, first_unsafe_fs=first_bad
        )
        return self._obs(), reward, terminated, bool(truncated), info

    def _record(self, f, vectors, s, phase, event, reward, work, cumulative=0.0):
        self.frames.append(
            dict(
                f,
                phase=phase,
                control_forces=vectors.copy(),
                control_work_eV=work,
                target_shift_A=s["drift"],
                target_error_A=s["distance"],
                bad_bonds=s["bad_bonds"],
                buckling_A=s["height"],
                step_reward=reward,
                episode_reward=cumulative,
                steps=self.steps,
                event=event,
                beam=dict(self.last_action),
                damage=int(event in ("collision", "escaped")),
                success=event == "stable target",
            )
        )

    def render(self):
        from fabrication_gym.visualization.rendering import motion_figure

        if not self.record:
            raise ValueError("Use record=True or render_mode='plotly' to render")
        return motion_figure(self)

    def close(self):
        self._done = True
