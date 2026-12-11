"""Notebook workbench for manual and heuristic actions in the common environment."""

from html import escape
from pathlib import Path

import numpy as np

from fabrication_gym.environments.goals import FabricationGoal, load_goals, save_goals
from fabrication_gym.environments.lattice import Lattice


class LatticeEditor:
    """Shared notebook controls for painting layers on reference-site markers."""

    def _click(self, trace, points, state):
        if points.point_inds:
            self.select(int(trace.customdata[points.point_inds[0]]))

    def button(self, label, fn):
        import ipywidgets as w
        b = w.Button(description=label, layout=w.Layout(width="auto"))

        def click(_):
            try:
                fn()
            except (ValueError, RuntimeError, OverflowError, OSError) as exc:
                self.status.value = escape(str(exc))

        b.on_click(click)
        return b


class EnvironmentWorkbench(LatticeEditor):
    def __init__(
        self,
        directory="runs",
        *,
        lattice=None,
        target=None,
        budget=8,
        exposure_budget=24,
        seed=31,
    ):
        import ipywidgets as w
        import plotly.graph_objects as go

        from fabrication_gym.environments.research_config import MODES

        self.directory = Path(directory)
        lattice = lattice or Lattice()
        self.cell_params = dict(bond=lattice.bond, vacuum=float(lattice.box[2]), pbc=lattice.pbc)
        self.budget = w.BoundedIntText(value=budget, min=1, max=1000, description="Actions")
        self.exposure_budget = w.BoundedIntText(
            value=exposure_budget, min=1, max=3000, description="Dose limit"
        )
        self.seed = w.BoundedIntText(value=seed, min=0, max=2**31 - 1, description="Seed")
        self.nx = w.BoundedIntText(value=lattice.nx, min=1, max=max(12, lattice.nx), description="Cells x")
        self.ny = w.BoundedIntText(value=lattice.ny, min=1, max=max(12, lattice.ny), description="Cells y")
        self.mode = w.Dropdown(options=MODES, value="guided_motion", description="Dynamics")
        self.layer = w.ToggleButtons(
            options=("Initial Si", "Target Si", "Protect", "Beam focus", "Actuator atom")
        )
        self.objective = w.Dropdown(
            options=("Si pattern", "Raise by 0.30 Å", "Invert buckling", "Thermal stability"),
            description="Goal",
        )
        self.dose = w.Dropdown(
            options=[("1 unit", 0), ("2 units", 1), ("3 units", 2)], description="Exposure"
        )
        self.direction = w.Dropdown(options=[("+z", 0), ("tilted xz", 1)], description="Incidence")
        self.duration = w.Dropdown(
            options=[("4 fs", -1.0), ("8 fs", 0.0), ("12 fs", 1.0)], value=1.0, description="Force pulse"
        )
        self.force = [
            w.FloatText(value=v, description=axis, layout=w.Layout(width="145px"))
            for axis, v in zip(("Fx", "Fy", "Fz"), (0.0, 0.0, 6.0))
        ]
        self.status = w.HTML()
        self.out = w.Output()
        self.figure = go.FigureWidget(
            [
                go.Scatter3d(mode="markers", name=label)
                for label in ("Reference sites", "Target Si", "Beam focus")
            ]
        )
        self.figure.update_layout(
            height=354,
            margin=dict(l=0, r=0, t=0, b=0),
            scene=dict(aspectmode="data", uirevision="specimen"),
            clickmode="event",
            legend=dict(orientation="h"),
        )
        for trace in self.figure.data:
            trace.on_click(self._click)
        self.env = None
        self.custom_goals = None
        self.reset_editor()
        if target is not None:
            goal = FabricationGoal.from_pattern(target, lattice)
            self.initial, self.targets, self.protected = (
                set(target.initial),
                set(target.sites),
                set(goal.protected_sites),
            )
            self.sensitive = target.sensitive
            self.atom, self.focus = int(target.initial[0]), int(target.sites[0])
            self.custom_goals = (goal,)
            self.refresh()

        button = self.button

        for control in (self.mode, self.budget, self.exposure_budget, self.seed):
            control.observe(lambda _: self._dirty(clear_goal=False), names="value")
        self.objective.observe(lambda _: self._dirty(), names="value")
        self.widget = w.VBox(
            [
                w.HBox([self.nx, self.ny, button("Create cell", self.reset_editor)]),
                w.HBox([self.budget, self.exposure_budget, self.seed]),
                self.layer,
                self.figure,
                w.HBox([self.mode, self.objective]),
                w.HBox([self.dose, self.direction]),
                w.HBox([*self.force, self.duration]),
                w.HBox(
                    [
                        button("Prepare specimen", self.prepare),
                        button("Apply action", self.step),
                        button("Run heuristic episode", self.run),
                    ]
                ),
                w.HBox(
                    [
                        button("Save goal", self.save_goal),
                        button("Load goal", self.load_goal),
                        button("Export episode", self.export),
                    ]
                ),
                self.status,
                self.out,
            ]
        )

    def reset_editor(self):
        self.lattice = Lattice(self.nx.value, self.ny.value, **self.cell_params)
        self.sensitive = ()
        self.initial, self.targets, self.protected = {5}, {4}, set()
        self.atom, self.focus = 5, 4
        self._dirty()

    def _dirty(self, clear_goal=True):
        if self.env is not None:
            self.env.close()
        self.env = None
        if clear_goal:
            self.custom_goals = None
        self.refresh()

    def select(self, site):
        if site not in self.lattice.ids:
            raise ValueError("Unknown site")
        if self.layer.value == "Beam focus":
            self.focus = site
        elif self.layer.value == "Actuator atom":
            # Clicks address a lattice site. Resolve the persistent atom currently in that basin.
            matches = np.flatnonzero(self.env.structure.site == site) if self.env is not None else [site]
            if not len(matches):
                raise ValueError("No uniquely assigned atom at that site")
            self.atom = int(matches[0])
        else:
            selected = {"Initial Si": self.initial, "Target Si": self.targets, "Protect": self.protected}[
                self.layer.value
            ]
            selected.symmetric_difference_update({site})
            self._dirty()
            return
        self.refresh()

    def refresh(self):
        p = self.lattice.positions
        current = self.initial if self.env is None else set(self.env.structure.site[self.env.species == 14])
        with self.figure.batch_update():
            for trace, ids, color, size in zip(
                self.figure.data,
                (list(self.lattice.ids), sorted(self.targets), [self.focus]),
                (
                    [
                        "#236bac" if i in current else "#95568e" if i in self.protected else "#818991"
                        for i in self.lattice.ids
                    ],
                    "#28a462",
                    "#ce4537",
                ),
                (5, 11, 6),
            ):
                trace.x, trace.y, trace.z = p[ids].T.tolist()
                trace.customdata = ids
                trace.marker = dict(
                    color=color, size=size, opacity=0.45 if trace is self.figure.data[1] else 0.95
                )
                trace.hovertemplate = "Site %{customdata} · (%{x:.2f}, %{y:.2f}, %{z:.2f}) Å<extra></extra>"
        self.status.value = f"Si sites {sorted(current)} · target {sorted(self.targets)} · protected {sorted(self.protected)} · atom {self.atom} · focus {self.focus}"
        if self.env is not None:
            self.status.value += f" · {escape(self.env.last_event)} · reward {self.env.total_reward:.3f}"

    def goals(self):
        if self.custom_goals:
            return self.custom_goals
        props = {
            "Si pattern": dict(si_sites=tuple(sorted(self.targets))),
            "Raise by 0.30 Å": dict(offsets=((self.atom, 0, 0, 0.3),), tolerance_A=0.09),
            "Invert buckling": dict(buckling=((self.atom, -1, 0.2),)),
            "Thermal stability": dict(min_time_fs=96.0, maintain=True),
        }
        return (
            FabricationGoal(
                name=self.objective.value,
                protected_sites=tuple(sorted(self.protected)),
                **props[self.objective.value],
            ),
        )

    def prepare(self):
        from fabrication_gym.environments.research_config import FabricationConfig, Specimen
        from fabrication_gym.environments.atomistic import AtomicFabricationEnv
        from fabrication_gym.physics.atomic_motion import MotionConfig

        spec = Specimen(
            self.lattice.nx,
            self.lattice.ny,
            tuple(sorted(self.initial)),
            bond_A=self.lattice.bond,
            vacuum_A=float(self.lattice.box[2]),
        )
        mode = self.mode.value
        factory = {"putting_dune": FabricationConfig.putting_dune,
                   "experimental_stem": FabricationConfig.experimental}.get(mode, FabricationConfig)
        beam_settings = {"dune_rate_provider": "distance_formula_v1"} if mode == "putting_dune" else {}
        cfg = factory(
            mode=mode, **beam_settings,
            specimen=spec,
            episode_steps=self.budget.value,
            exposure_budget=self.exposure_budget.value,
            sensitive_sites=self.sensitive,
            motion=MotionConfig(
                pbc=self.lattice.pbc,
                directions=((0.0, 0.0, 1.0), (1.0, 0.0, 1.0)) if mode == "impact_motion" else ((0.0, 0.0, 1.0),),
                temperature_K=300.0
                if self.objective.value == "Thermal stability" and self.mode.value != "fast"
                else 0.0,
            ),
        )
        env = AtomicFabricationEnv(cfg, self.goals())
        env.reset(seed=self.seed.value)
        if self.env is not None:
            self.env.close()
        self.env = env
        self.refresh()
        return env

    def _show(self):
        self.refresh()
        with self.out:
            self.out.clear_output(wait=True)
            self.env.render().show(renderer="plotly_mimetype")

    def step(self):
        e = self.env or self.prepare()
        if e._done:
            raise ValueError("Episode has ended. Prepare a specimen to start again.")
        if e.mode == "unbiased_md":
            action = 0
        elif e.mode == "direct_force":
            f = np.array([v.value for v in self.force])
            norm = np.linalg.norm(f)
            if norm > e.config.max_force:
                raise ValueError(f"Maximum force is {e.config.max_force:g} eV/Å")
            action = np.array(
                [
                    2 * (self.atom + 0.5) / len(e.species) - 1,
                    *(f / max(1e-12, norm)),
                    2 * norm / e.config.max_force - 1,
                    self.duration.value,
                ],
                np.float32,
            )
        else:
            action = [
                self.atom,
                self.focus,
                self.dose.value,
                self.direction.value if e.mode == "impact_motion" else 0,
            ]
        result = e.step(action)
        self._show()
        return result

    def run(self):
        from fabrication_gym.evaluation.benchmarks import controller
        e = self.env or self.prepare()
        rng = np.random.default_rng(self.seed.value)
        while not e._done:
            e.step(controller(e, rng))
        self._show()

    def save_goal(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        save_goals(self.directory / "custom_goal.json", self.goals(), self.lattice)
        self.status.value = "Saved custom_goal.json"

    def load_goal(self):
        goals = load_goals(self.directory / "custom_goal.json", self.lattice)
        self._dirty()
        self.targets = set(goals[0].si_sites or ())
        self.protected = set(goals[0].protected_sites)
        self.custom_goals = goals
        self.refresh()

    def export(self):
        if not self.env:
            raise ValueError("Prepare and run a specimen before export")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.env.save(self.directory / "custom_episode.npz")
        self.env.render().write_html(self.directory / "custom_episode.html", auto_play=False)
        self.status.value = "Saved custom_episode.npz and custom_episode.html"


class StructureDesigner(LatticeEditor):
    """A clickable participant design, reusable from each subsequent notebook cell."""

    def __init__(self, design=None, settings=None, directory="runs"):
        import ipywidgets as w
        import plotly.graph_objects as go
        from fabrication_gym.environments.design import RunSettings, StructureDesign
        self.name = w.Text(description="Name")
        self.nx = w.IntText(description="Cells x")
        self.ny = w.IntText(description="Cells y")
        self.layer = w.ToggleButtons(options=("Target Si", "Initial Si", "Protected", "Sensitive"))
        self.displacement = w.IntText(description="Start hops")
        self.actions = w.IntText(description="Actions")
        self.exposure = w.IntText(description="Exposure")
        self.scenario = w.Dropdown(description="Site rates", options=("fabrication", "stochastic"))
        self.seed = w.IntText(value=17, description="Preview seed")
        self.path = w.Text(value=str(Path(directory) / "structure.json"), description="JSON path")
        self.status = w.HTML()
        self.figure = go.Figure([go.Scatter(mode="lines", hoverinfo="skip", line=dict(color="#afbdc1", width=1)),
                                       go.Scatter(mode="markers"), go.Scatter(mode="markers")])
        self.figure.update_layout(height=380, margin=dict(l=12, r=12, t=8, b=12), showlegend=False,
                                  clickmode="event", xaxis=dict(visible=False),
                                  yaxis=dict(visible=False, scaleanchor="x"), plot_bgcolor="#f4f7f7")
        self._load(design or StructureDesign("Silicon pair", 4, 3, (12, 13)))
        # A FigureWidget embedded in a VBox sends its constructor snapshot to
        # the browser. Populate the drawing before constructing the live widget.
        self.figure = go.FigureWidget(self.figure)
        for trace in self.figure.data[1:]:
            trace.on_click(self._click)
        settings = settings or RunSettings()
        self.displacement.value, self.actions.value = settings.displacement, settings.actions
        self.exposure.value, self.scenario.value = settings.exposure, settings.scenario
        self.widget = w.VBox([
            self.name, w.HBox([self.nx, self.ny, self.button("Create blank cell", self.blank)]),
            self.layer, self.figure,
            w.HTML("Green rings mark targets. Blue sites contain initial Si. Purple sites are protected and amber sites are sensitive."),
            w.HBox([self.displacement, self.actions, self.exposure]), w.HBox([self.scenario, self.seed]),
            w.HBox([self.button("Generate start", self.generate), self.button("Clear start", self.clear_initial),
                    self.button("Validate", self.validate)]),
            w.HBox([self.path, self.button("Export design", self.save), self.button("Import design", self.load)]),
            self.status,
        ])

    def _load(self, design):
        self.lattice = Lattice(design.nx, design.ny)
        self.nx.value, self.ny.value, self.name.value = design.nx, design.ny, design.name
        self.layers = {"Target Si": set(design.target), "Initial Si": set(design.initial or ()),
                       "Protected": set(design.protected), "Sensitive": set(design.sensitive)}
        self.refresh()

    def blank(self):
        self.lattice = Lattice(self.nx.value, self.ny.value)
        self.layers = {key: set() for key in self.layers}
        self.refresh()

    def select(self, site):
        if site not in self.lattice.ids:
            raise ValueError("Unknown site")
        self.layers[self.layer.value].symmetric_difference_update({site})
        self.refresh()

    def refresh(self):
        lat, layers = self.lattice, self.layers
        xy = lat.positions[:, :2]
        bonds = lat.edges[np.linalg.norm(xy[lat.edges[:, 0]] - xy[lat.edges[:, 1]], axis=1) < lat.bond*1.01]
        lines = [p for i, j in bonds for p in (xy[i], xy[j], (None, None))]
        target = sorted(layers["Target Si"])
        with self.figure.batch_update():
            edges, sites, rings = self.figure.data
            edges.x, edges.y = zip(*lines)
            sites.x, sites.y = xy.T.tolist()
            sites.customdata = lat.ids.tolist()
            sites.marker = dict(size=12, color=[
                "#21639b" if i in layers["Initial Si"] else "#895995" if i in layers["Protected"]
                else "#df982c" if i in layers["Sensitive"] else "#87999c" for i in lat.ids])
            rings.x, rings.y = xy[target].T.tolist()
            rings.customdata = target
            rings.marker = dict(symbol="circle-open", size=20, color="#1c8052", line=dict(width=2))
            sites.hovertemplate = rings.hovertemplate = "Site %{customdata}<extra></extra>"
        self.status.value = " · ".join(f"{key} {sorted(value)}" for key, value in layers.items())

    def structure(self, *, include_initial=True):
        from fabrication_gym.environments.design import StructureDesign
        if (self.nx.value, self.ny.value) != (self.lattice.nx, self.lattice.ny):
            raise ValueError("Apply the new dimensions with Create blank cell")
        return StructureDesign(self.name.value, self.lattice.nx, self.lattice.ny, self.layers["Target Si"],
                               self.layers["Protected"], self.layers["Sensitive"],
                               self.layers["Initial Si"] if include_initial and self.layers["Initial Si"] else None)

    def settings(self):
        from fabrication_gym.environments.design import RunSettings
        return RunSettings(self.displacement.value, self.actions.value, self.exposure.value, self.scenario.value)

    def generate(self):
        from fabrication_gym.environments.design import episode_target
        start = episode_target(self.structure(include_initial=False), self.settings(), self.seed.value, lattice=self.lattice)
        self.layers["Initial Si"] = set(start.initial)
        self.refresh()

    def clear_initial(self):
        self.layers["Initial Si"].clear()
        self.refresh()

    def validate(self):
        from fabrication_gym.environments.design import episode_target
        from fabrication_gym.environments.lattice import matching_distance
        design = self.structure()
        task = episode_target(design, self.settings(), self.seed.value, manual=design.initial is not None, lattice=self.lattice)
        distance = matching_distance(self.lattice.target_distances(task.editable, task.sites), task.initial)
        self.status.value = f"Graph-reachable in {distance} ideal exchanges. Experimental feasibility is unverified."
        return distance

    def save(self):
        self.validate()
        self.structure().save(self.path.value)
        self.status.value = f"Saved {escape(self.path.value)}"

    def load(self):
        from fabrication_gym.environments.design import StructureDesign
        self._load(StructureDesign.load(self.path.value))
