"""Adapter between persistent MD and the existing site-assembly Gym environment."""

import numpy as np
from fabrication_gym.physics.units import FS
from fabrication_gym.physics.atomic_motion import AtomicMotion, MotionConfig
from fabrication_gym.physics.guided_exchange import tilted_path
from fabrication_gym.physics.impact_motion import recoil_schedule, apply_recorded_impulse
from fabrication_gym.environments.motion_observations import bonds, metrics
from .training_transitions import identify

MOTION_MODES = ("guided_motion", "impact_motion")


class MotionTransitions:
    def __init__(self, lattice, mode, config):
        self.lattice, self.mode, self.config = lattice, mode, config or MotionConfig()

    def reset(self, target, rng, budget):
        self.target = target
        self.count = len(target.initial)
        original = np.array([*target.initial, *(i for i in self.lattice.ids if i not in target.initial)])
        self.species = np.where(self.lattice.ids < self.count, 14, 6)
        x = self.lattice.positions[original].copy()
        x[: self.count, 2] += 0.6 * self.config.initial_buckling_sign
        self.engine = AtomicMotion(
            x, self.species, self.lattice.box, self.config, int(rng.integers(2**31)), relax=True
        )
        self.mass_u = self.engine.mass_u
        self.site_of_atom = identify(self.lattice, self.positions, self.species)
        if not np.array_equal(original, self.site_of_atom):
            raise ValueError("Starting minimum changed lattice sites")
        self.original = original
        self.protected = ~np.isin(original, target.editable)
        self.observed_exchanges = 0
        self.trace = []
        self.valid = True
        self.beam = {}
        self.failure = None

    @property
    def positions(self):
        return self.engine.snapshot()["positions"]

    @property
    def forces(self):
        return self.engine.physical_force.copy()

    @property
    def energy_eV(self):
        return self.engine.energy

    def close(self):
        pass

    def _advance(self, n, phase, **kwargs):
        if not n:
            return
        try:
            self.engine.advance(n, record=self.record_md, phase=phase, **kwargs)
        finally:
            if self.record_md:
                self.trace.extend(self.engine.last_trace)

    def _sites(self):
        sites = identify(self.lattice, self.positions, self.species)
        if np.any(sites[self.protected] != self.original[self.protected]):
            raise ValueError("A protected site changed occupant")
        return sites

    def apply(self, si, site, level, direction, rng, rates, stochastic):
        cfg = self.config
        original = self.site_of_atom
        carbon = int(np.flatnonzero(original == site)[0])
        self.trace = []
        self.failure = None
        self.beam = dict(
            target_atom=carbon,
            focus_A=self.positions[carbon].tolist(),
            silicon_atom=int(si),
            aim_site=int(site),
            dose=int(level + 1),
            axis=(np.asarray(cfg.directions[direction]) / np.linalg.norm(cfg.directions[direction])).tolist(),
            hits=0,
            impulses=[],
        )
        try:
            if self.mode == "guided_motion":
                proposal = rates.draw(rng, level) if stochastic else "exchange"
                self.beam["proposal"] = proposal
                if proposal == "unintended":
                    others = [
                        i
                        for i in self.lattice.neighbors[original[si]]
                        if i in self.target.editable and i != site and i not in original[: self.count]
                    ]
                    if others:
                        carbon = int(np.flatnonzero(original == rng.choice(others))[0])
                    else:
                        proposal = "miss"
                if proposal in ("exchange", "unintended"):
                    centers, springs = tilted_path(self.engine, self.lattice, original, si, carbon)
                    self.beam["guided_atom"] = carbon
                    self._advance(
                        cfg.guide_steps,
                        "Guided/bias-driven MD",
                        pair=(si, carbon),
                        centers=centers,
                        springs=springs * (1 + 0.10 * level),
                        damping_fs=cfg.damping_fs,
                    )
                elif proposal == "damage":
                    # Synthetic stress test. Geometry determines whether damage actually occurs.
                    self._kick(
                        carbon,
                        np.array([0.0, 0.0, 1.0]) * np.sqrt(2 * 24 / self.mass_u[carbon]) / FS,
                        "synthetic stress recoil",
                    )
                    self._advance(cfg.impact_steps, "Unbiased force-driven MD")
                self._advance(cfg.relax_steps, "Thermal relaxation", damping_fs=cfg.damping_fs)
            else:
                events, law = recoil_schedule(self.engine, carbon, level + 1, self.beam["axis"], rng)
                self.beam["model"] = law
                elapsed = 0
                for tick, atom, dv in events:
                    self._advance(tick - elapsed, "Unbiased force-driven MD")
                    self._kick(atom, dv, law)
                    elapsed = tick
                self._advance(cfg.impact_steps - elapsed, "Unbiased force-driven MD")
            # Check two independent endpoints with the bias off and bath removed.
            try:
                first = self._sites()
            except ValueError:
                first = None
            self._advance(cfg.hold_steps, "Unbiased force-driven MD")
            sites = self._sites()
            if first is None or not np.array_equal(first, sites):
                raise ValueError("Site assignment or topology did not persist during the unbiased hold")
            changed = np.flatnonzero(sites[: self.count] != original[: self.count])
            former = np.argsort(original)
            for atom in changed:
                partner = former[sites[atom]]
                if partner < self.count or sites[partner] != original[atom]:
                    raise ValueError("Dopant moved without a reciprocal Si–C exchange")
            self.site_of_atom = sites
            self.observed_exchanges += len(changed)
            if not len(changed):
                return "no change"
            return "exchange" if sites[si] == site else "unintended exchange"
        except (ValueError, FloatingPointError, OverflowError) as err:
            self.valid = False
            self.failure = str(err)
            if isinstance(err, (FloatingPointError, OverflowError)):
                return "unstable"
            # A failed persistence or protected-site check can leave an intact sheet.
            # Count damage only when the final coordinates show a clash or a changed shell.
            x = self.positions
            graph = bonds(self.lattice, x, self.species)
            separation = np.linalg.norm(self.lattice.delta(x[:, None] - x[None, :]), axis=2)
            np.fill_diagonal(separation, np.inf)
            if np.min(separation) < 0.85 or np.any(graph.sum(axis=1) != 3):
                return "damage"
            dx = self.lattice.delta(x[:, None] - self.lattice.positions)
            nearest = np.sum(dx[:, :, :2] ** 2, axis=2).argmin(axis=1)
            if len(np.unique(nearest)) == len(x) and not np.array_equal(
                graph, self.lattice.adj[np.ix_(nearest, nearest)]
            ):
                return "damage"
            return "unverified"

    def _kick(self, atom, dv, law):
        hit = apply_recorded_impulse(self.engine, atom, dv, self.beam["axis"], law)
        self.beam["hits"] += 1
        self.beam["impulses"].append(dict(**hit, delta_v=hit["dv_A_fs"], kinetic_change_eV=hit["energy_eV"]))
        if self.record_md:
            self.trace.append(dict(**self.engine.snapshot(), phase="Unbiased force-driven MD", impulse=True))


def record_frame(env, frame, info, reward, *, endpoint=False, validation="in progress"):
    tr = env.transitions
    beam = tr.beam.copy()
    if not endpoint:
        for key in ("bonds_formed", "bonds_broken", "changed_coordination_ids"):
            beam.pop(key, None)
    if "impulses" in beam:
        beam["impulses"] = [p for p in beam["impulses"] if p["time_fs"] <= frame["time_fs"]]
        beam["hits"] = len(beam["impulses"])
    env.frames.append(
        dict(
            **frame,
            **info,
            site_of_atom=tr.site_of_atom.copy() if endpoint and tr.valid else np.full(len(tr.species), -1),
            validation=validation,
            accepted_endpoint=endpoint and tr.valid,
            reward=float(reward),
            episode_reward=float(env.total_reward if endpoint else env.total_reward - reward),
            beam=beam,
        )
    )


def motion_step(env, action):
    tr = env.transitions
    action = np.asarray(action)
    valid = (
        action.dtype.kind in "iu"
        and env.action_space.contains(action)
        and env.legal[tuple(action[:2])]
        and action[2] + 1 <= env.dose_limit - env.exposure
    )
    previous_exchanges = tr.observed_exchanges
    previous_sites = tr.site_of_atom.copy()
    old = env.motion_metrics
    before, occupied = env.distance, env.occupied
    event, site, carbon, dose = "invalid", None, None, 0
    tr.trace, tr.beam = [], {}
    if valid:
        slot, d, level = map(int, action[:3])
        si = env.slots[slot]
        site = int(env.lattice.neighbors[tr.site_of_atom[si], d])
        dose = level + 1
        rates = env.sensitive_rates if env.synthetic and env.sensitive[site] else env.rates
        event = tr.apply(
            si,
            site,
            level,
            int(action[3]) if len(action) == 4 else 0,
            env.np_random,
            rates,
            env.synthetic or env.level == 5,
        )
        carbon = tr.beam.get("guided_atom", tr.beam["target_atom"])
    env.steps += 1
    env.exposure += dose
    env.damage += int(event == "damage")
    env.invalid_count += int(not valid)
    env._refresh()
    env.motion_metrics = metrics(env)
    if valid:
        old_bonds, new_bonds = old[1], env.motion_metrics[1]
        tr.beam["bonds_formed"] = np.argwhere(np.triu(new_bonds & ~old_bonds, 1)).tolist()
        tr.beam["bonds_broken"] = np.argwhere(np.triu(old_bonds & ~new_bonds, 1)).tolist()
        tr.beam["changed_coordination_ids"] = np.flatnonzero(old_bonds.sum(1) != new_bonds.sum(1)).tolist()
    cfg = tr.config
    buckled = not cfg.buckling_sign or np.all(
        cfg.buckling_sign * env.motion_metrics[2][: tr.count] >= cfg.min_buckling_A
    )
    env.success = bool(valid and tr.valid and tr.observed_exchanges and env.distance == 0 and buckled)
    terms = env.weights.terms(
        before,
        env.distance,
        occupied,
        env.occupied,
        env.success,
        dose,
        int(event == "damage"),
        not valid or not tr.valid,
    )
    terms.update(
        env.motion_weights.terms(
            old,
            env.motion_metrics,
            tr.valid,
            valid,
            tr.count,
            carbon,
            previous_sites,
            tr.site_of_atom,
            env.target,
        )
    )
    reward = float(sum(terms.values()))
    env.total_reward += reward
    terminated = env.success or not tr.valid
    truncated = not terminated and (env.steps >= env.budget or env.exposure >= env.dose_limit)
    env._done = terminated or truncated
    info = dict(
        **env._info(event),
        reward_terms=terms,
        failure=tr.failure,
        beam=tr.beam.copy(),
        selected_site=site,
        valid_geometry=tr.valid,
        occupancy_source="verified coordinates" if tr.valid else "last verified assignment",
        target_distance_A=env.motion_metrics[-1],
    )
    if env.record:
        frames = tr.trace or [
            dict(**tr.engine.snapshot(), phase="No exposure" if not valid else "Last finite state")
        ]
        for i, f in enumerate(frames):
            last = i == len(frames) - 1
            frame_info = env._info(event if last else "in progress")
            if not last:
                frame_info.update(
                    success=False,
                    distance=before,
                    occupied=occupied,
                    damage=env.damage - int(event == "damage"),
                    observed_exchanges=previous_exchanges,
                )
            record_frame(
                env,
                f,
                frame_info,
                reward,
                endpoint=last,
                validation=("valid" if tr.valid else tr.failure) if last else "in progress",
            )
            if not last:
                env.frames[-1]["reward"] = 0.0
    return env._observation(), reward, bool(terminated), bool(truncated), info
