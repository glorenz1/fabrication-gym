"""Fixed-shape observations. Goal channels use reference-site and persistent atom indexing."""

import gymnasium as gym
import numpy as np


class ObservationModel:
    def __init__(self, config, n):
        self.cfg = config
        self.n = n
        box = lambda shape: gym.spaces.Box(-np.inf, np.inf, shape, dtype=np.float64)
        g = config.goal_capacity
        spaces = dict(
            goal_sites=box((g, n)),
            goal_atoms=box((g, n, 10)),
            goal_bonds=box((g, n, n)),
            goal_limits=box((g, 4)),
            history=box((config.history_length, 9)),
            budget=box((3,)),
            clock_fs=gym.spaces.Box(0.0, np.inf, (1,), dtype=np.float64),
        )
        if config.observation == "compact":
            spaces = dict(si_at_site=gym.spaces.MultiBinary(n), target_si=gym.spaces.MultiBinary((g,n)),
                          protected=gym.spaces.MultiBinary(n), history=spaces["history"], budget=spaces["budget"],
                          atom_at_site=gym.spaces.Box(-1, n-1, (n,), dtype=np.int32),
                          neighbors=gym.spaces.Box(-1, n-1, (n,3), dtype=np.int32),
                          target_distance=gym.spaces.Box(0., 1., (g,n), dtype=np.float64))
        elif config.observation in ("full", "participant_full"):
            if config.observation == "participant_full":
                spaces["adjacency"] = gym.spaces.MultiBinary((n,n))
            spaces["atoms"] = box((n, 16))
            spaces["energies_eV"] = box((5,))
        elif config.observation == "graph":
            spaces.update(nodes=box((n, 5)), adjacency=gym.spaces.MultiBinary((n, n)))
        elif config.observation == "local":
            spaces.update(
                neighbors=box((config.neighborhood, 16)),
                neighbor_mask=gym.spaces.MultiBinary(config.neighborhood),
            )
        else:
            spaces["image"] = gym.spaces.Box(
                0, np.iinfo(np.int32).max, tuple(config.camera.pixels), dtype=np.int32
            )
        self.site_rates = None
        if config.observe_synthetic_rates:
            # Known task assumptions by reference focus site and exposure level.
            # Columns are intended, unintended, damage and miss.
            def table(law):
                rates = np.column_stack((law.exchange, law.unintended, law.damage))
                return np.column_stack((rates, 1 - rates.sum(axis=1)))
            self.site_rates = np.tile(table(config.rates), (n, 1, 1))
            self.site_rates[list(config.sensitive_sites)] = table(config.sensitive_rates)
            spaces["site_rates"] = gym.spaces.Box(0., 1., self.site_rates.shape, dtype=np.float64)
        self.space = gym.spaces.Dict(spaces)

    def encode_goals(self, env):
        g, n = self.cfg.goal_capacity, self.n
        sites = np.full((g, n), -1.0)
        atoms = np.zeros((g, n, 10))
        edges = np.zeros((g, n, n))
        limits = np.zeros((g, 4))
        for j, goal in enumerate(env.goals):
            if goal.si_sites is not None:
                sites[j] = 6
                sites[j, list(goal.si_sites)] = 14
            for s, z in goal.occupancy:
                sites[j, s] = z
            for a, p in goal.points(env.initial["unwrapped"]):
                atoms[j, a, :4] = [*p, 1]
            if self.cfg.observation == "image":
                # Public relative targets must not disclose a hidden starting position.
                for a, *offset in goal.offsets:
                    atoms[j, a, :4] = [*offset, 2]
            for a, c in goal.coordination:
                atoms[j, a, 4:6] = [c, 1]
            for a, sign, h in goal.buckling:
                atoms[j, a, 6:8] = [sign, h]
            atoms[j, list(goal.protected_atoms), 8] = 1
            atoms[j, list(goal.protected_sites), 9] = 1  # channel 9 is reference-site indexed
            for sign, group in ((1, goal.required_bonds), (-1, goal.forbidden_bonds)):
                for a, b in group:
                    edges[j, a, b] = edges[j, b, a] = sign
            limits[j] = [1, goal.tolerance_A, goal.min_time_fs, goal.maintain]
        return dict(goal_sites=sites, goal_atoms=atoms, goal_bonds=edges, goal_limits=limits)

    def observe(self, env):
        out = {} if self.cfg.observation == "compact" else {k: v.copy() for k, v in env.goal_channels.items()}
        out.update(
            clock_fs=np.array([env.md["time_fs"]]),
            history=env.history.copy(),
            budget=np.array(
                [
                    env.config.episode_steps - env.steps,
                    env.config.exposure_budget - env.exposure,
                    max(0, env.config.damage_limit - env.damage_used),
                ],
                float,
            ),
        )
        kind = self.cfg.observation
        if self.site_rates is not None:
            out["site_rates"] = self.site_rates.copy()
        m, s = env.md, env.structure
        if kind == "compact":
            owners = np.full(self.n, -1, np.int32)
            assigned = s.site >= 0
            owners[s.site[assigned]] = env.lattice.ids[assigned]
            occupied = (owners >= 0) & (env.species[np.maximum(owners, 0)] == 14)
            neighbors = np.full((self.n,3), -1, np.int32)
            rings = env.lattice.neighbors
            if isinstance(rings, np.ndarray):
                adjacent = owners[rings]
                valid = (owners[:,None] >= 0) & (adjacent >= 0) & s.graph[owners[:,None], adjacent]
                neighbors[:] = np.where(valid, rings, -1)
            else:
                for site, ring in enumerate(rings):
                    for slot, dest in enumerate(ring):
                        a, b = owners[[site, dest]]
                        if a >= 0 and b >= 0 and s.graph[a,b]:
                            neighbors[site,slot] = dest
            target = (env.goal_channels["goal_sites"] == 14).astype(np.int8)
            distances = np.ones(target.shape)
            for j, goal in enumerate(env.goals):
                hops = env.graph_hops[:, list(goal.si_sites)].min(axis=1)
                distances[j] = np.minimum(hops, self.n) / self.n
            return dict(si_at_site=occupied.astype(np.int8), target_si=target, neighbors=neighbors,
                        atom_at_site=owners, protected=np.isin(env.lattice.ids, env.initial_sites[env.locked]).astype(np.int8),
                        target_distance=distances, budget=out["budget"], history=out["history"],
                        **({"site_rates": out["site_rates"]} if self.site_rates is not None else {}))
        if kind == "image":
            camera = self.cfg.camera
            intensity = camera.project(
                m["positions"], env.cross_sections, env.lattice.box, np.array(env.lattice.pbc)
            )
            mean = np.maximum(intensity * camera.electron_rate * camera.pixel_dwell_s, 0.0)
            out["image"] = env.sensor_rng.poisson(mean).clip(0, np.iinfo(np.int32).max).astype(np.int32)
        elif kind == "graph":
            out.update(
                nodes=np.column_stack(
                    (env.lattice.ids, env.species, s.site, s.coordination, s.height)
                ).astype(float),
                adjacency=s.graph.astype(np.int8),
            )
        else:
            rows = np.column_stack(
                (
                    env.lattice.ids,
                    env.species,
                    env.mass,
                    s.site,
                    s.coordination,
                    s.height,
                    m["positions"],
                    m["velocities"],
                    m["forces"],
                    np.linalg.norm(m["unwrapped"] - env.initial["unwrapped"], axis=1),
                )
            )
            if kind in ("full", "participant_full"):
                if kind == "participant_full":
                    out["adjacency"] = s.graph.astype(np.int8)
                out["atoms"] = rows
                out["energies_eV"] = np.array(
                    [m["potential_eV"], m["kinetic_eV"], m["guiding_eV"], env.work, env.impulse_work]
                )
            else:
                selected = env.selected
                delta = env.lattice.delta(m["positions"] - m["positions"][selected])
                k = min(self.cfg.neighborhood, len(rows))
                ids = np.argsort(np.sum(delta**2, axis=1), kind="stable")[:k]
                local = np.zeros((self.cfg.neighborhood, rows.shape[1]))
                local[:k] = rows[ids]
                local[:k, 6:9] = delta[ids]
                out.update(neighbors=local, neighbor_mask=(np.arange(len(local)) < k).astype(np.int8))
        return out
