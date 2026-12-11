"""Compact substitutional target definitions and reproducible structural admission."""
from functools import lru_cache
from heapq import heappush, heappop
from importlib.resources import files
import json
import numpy as np
from .lattice import Lattice, TargetStructure, match
from .research_config import Specimen, FabricationConfig
from fabrication_gym.physics.atomic_motion import MotionConfig
from fabrication_gym.evaluation.provenance import INTERACTING

COMPACT_PROFILES = ("compact_si_dimer_v1","compact_si_trimer_v1","silicon_chevron_v1","custom_si_structure_v1")


@lru_cache(maxsize=1)
def layouts():
    return json.loads(files("fabrication_gym.data").joinpath("compact_layouts.json").read_text())


def route(lattice, initial, target, protected):
    """A* on indistinguishable Si occupancies with a minimum-matching lower bound."""
    start, goal = tuple(sorted(initial)), tuple(sorted(target))
    locked = set(protected)
    if len(start) not in (2,3) or len(locked) != len(protected) or any(
            type(i) is not int or i not in lattice.ids for i in protected):
        raise ValueError("Choose two or three dopants and distinct in-range protected sites")
    lattice.validate(TargetStructure(start, goal, "custom", tuple(i for i in lattice.ids if i not in locked)))
    frontier = [(0,0,start)]
    previous = {start:None}
    cost = {start:0}
    while frontier and len(previous) <= 100000:
        _,g,state = heappop(frontier)
        if g != cost[state]:
            continue
        if state == goal:
            moves = []
            while previous[state] is not None:
                state, move = previous[state]
                moves.append(move)
            return moves[::-1]
        for a in state:
            for b in lattice.neighbors[a]:
                b = int(b)
                if b in locked or b in state:
                    continue
                new = tuple(sorted((set(state)-{a}) | {b}))
                if cost.get(new, float("inf")) <= g+1:
                    continue
                previous[new] = (state,(a,b))
                cost[new] = g+1
                h = match(lattice.hops,new,goal)[0]
                heappush(frontier,(g+1+h,g+1,new))
    raise ValueError("No construction witness within the bounded graph search")


def configuration(task,row,scenario,observation,record,optimized,background_damage,relative_beam,damage_limit):
    return FabricationConfig.literature(mode=INTERACTING, interaction_scenario=scenario,
        specimen=Specimen(nx=row["nx"],ny=row["ny"],si_sites=tuple(row["initial"])),
        motion=MotionConfig(minimizer="compact_v1" if optimized is not False else "reference"),
        task_profile=task,observation="compact" if observation=="compact" else "participant_full",
        record=record,goal_capacity=1,exposure_budget=row["exposure_budget"],episode_steps=row["episode_steps"],
        background_damage=background_damage,relative_beam=relative_beam,damage_limit=damage_limit)


def verify_witness(config, goal, moves):
    """Cold witnesses are separate preparations. No live episode or sampling RNG is reused."""
    from dataclasses import replace
    from .atomistic import AtomicFabricationEnv
    from fabrication_gym.simulation.literature_backend import applicability,realize_and_hold
    states = []
    for start,steps in [(config.specimen.si_sites,moves),(goal.si_sites,())]:
        cfg = replace(config, specimen=replace(config.specimen,si_sites=start),record=False)
        probe_goal = goal if steps else replace(goal,si_sites=config.specimen.si_sites)
        with AtomicFabricationEnv(config=cfg,goals=probe_goal) as e:
            e.reset(seed=0)
            def state(kind):
                st = e.structure
                if applicability(e) or not np.isfinite(e.md["forces"]).all():
                    raise ValueError("Unsupported relaxed or held substitutional geometry")
                si = np.flatnonzero(e.species==14);sites=st.site[si]
                states.append(dict(stage=kind,sites=sites.tolist(),coordination=st.coordination[si].tolist(),
                    Si_height_A=st.height[si].tolist(),max_force_eV_A=float(np.linalg.norm(e.md["forces"],axis=1).max()),
                    min_self_image_A=float(min(e.lattice.box[:2])),pair_hops=[int(e.lattice.hops[a,b]) for j,a in enumerate(sites) for b in sites[j+1:]],
                    pair_distance_A=[float(np.linalg.norm(e.lattice.delta(e.md["positions"][a]-e.md["positions"][b]))) for j,a in enumerate(si) for b in si[j+1:]]))
            state("initial" if steps else "independent target minimum")
            if not steps:
                expected=e.structure.site.copy()
                for f in e.engine.advance(4,phase="Unbiased product hold"):
                    e.md,e.structure=f,e._structure_at(f["unwrapped"])
                    if (not np.array_equal(e.structure.site,expected) or not e.structure.intact or e.structure.collision
                            or not all(np.isfinite(f[k]).all() for k in ("forces","velocities","unwrapped","potential_eV","kinetic_eV"))):
                        raise ValueError("Independent target hold failed")
                state("independent target hold")
            for a,b in steps:
                si,c=np.argsort(e.structure.site)[[a,b]]
                if e.species[si]!=14 or e.species[c]!=6 or not e.structure.graph[si,c]:
                    raise ValueError("Invalid witness step")
                result,why=realize_and_hold(e,int(si),int(c))
                if result is None:
                    raise ValueError(f"Witness product {a} to {b}: {why}")
                e.md,e.structure=result[1][-1]
                state("witness held product")
            if sorted(e.structure.site[e.species==14]) != sorted(goal.si_sites):
                raise ValueError("Target absent after witness")
    return states


def custom_layout(initial_sites,target_sites,protected_sites,cell,exposure_budget,episode_steps):
    if initial_sites is None or target_sites is None:
        raise ValueError("Supply initial_sites and target_sites for the custom profile")
    lat=Lattice(*cell)
    moves=route(lat,initial_sites,target_sites,protected_sites)
    return dict(nx=lat.nx,ny=lat.ny,initial=list(initial_sites),target=list(target_sites),protected=list(protected_sites),
                witness=moves,exposure_budget=exposure_budget,episode_steps=episode_steps)
