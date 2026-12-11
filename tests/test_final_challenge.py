import json
from importlib.resources import files

import numpy as np
import pytest

from fabrication_gym.environments.research import CompactBeamActions, make_hackathon_env
from fabrication_gym.evaluation.challenge import FAMILIES, competition_score, evaluate_policy, layout_signature, make_challenge_env
from fabrication_gym.environments.compact_tasks import layouts
from fabrication_gym.evaluation.retention import measure
from fabrication_gym.environments.lattice import Lattice


def test_split_fingerprints_and_witnesses():
    old={layout_signature(Lattice(r["nx"],r["ny"]),r["initial"],r["target"],r["protected"])
         for splits in layouts().values() for rows in splits.values() for r in rows}
    families=json.loads(files("fabrication_gym.data").joinpath("challenge_layouts_v1.json").read_text())["families"]
    for family in FAMILIES:
        splits=families[family]
        assert [len(splits[s]) for s in ("train","validation","held_out")]==[6,3,6]
        for rows in splits.values():
            for row in rows:
                l=Lattice(row["nx"],row["ny"])
                key=layout_signature(l,row["initial"][::-1],row["target"],row["protected"])
                assert key==row["signature"] and key not in old
                old.add(key)
                sites=set(row["initial"])
                for a,b in row["witness"]:
                    assert a in sites and b not in sites and l.adj[a,b] and not {a,b}.intersection(row["protected"])
                    sites.remove(a); sites.add(b)
                assert sites==set(row["target"]) and row["target_retained_1ps"] and row["witness_lower_bound"]>=.012


@pytest.mark.parametrize("complete,damage,invalid,unresolved,score", [
    (True,False,False,False,.9),(False,False,False,False,-.2),(False,True,False,False,-.7),
    (False,False,False,True,-.7),(True,False,True,False,-1)])
def test_frozen_score(complete,damage,invalid,unresolved,score):
    assert competition_score(completed=complete,damage=damage,invalid=invalid,unresolved=unresolved,
                             delivered_s=5,budget_s=10)==score


def test_invalid_competition_ledgers():
    for delivered in [np.nan,-1,11]:
        with pytest.raises(ValueError):
            competition_score(completed=False,damage=False,delivered_s=delivered,budget_s=10)
    with pytest.raises(ValueError):
        competition_score(completed=True,damage=True,delivered_s=0,budget_s=10)
    assert evaluate_policy(lambda obs,mask:None,"adjacent_dimer")["score"]==-1


@pytest.mark.parametrize("family",FAMILIES)
def test_challenge_continuation(family,tmp_path):
    with make_challenge_env(family,scenario="conservative",rejection_diagnostics=True) as e:
        obs,info=e.reset(seed=59)
        assert e.observation_space.contains(obs)
        a=int(np.flatnonzero(info["model_applicability_mask"])[-1])
        f=tmp_path/"state.npz";e.save(f)
        with CompactBeamActions.load(f) as resumed:
            orig=e.step(a);copy=resumed.step(a)
            assert orig[-1]["action_receipt"]==copy[-1]["action_receipt"] and orig[1:4]==copy[1:4]


def test_drift_and_compact_bond_measurement():
    with make_hackathon_env("custom_si_structure_v1",initial_sites=(1,2),target_sites=(13,38)) as env:
        env.reset(seed=0);b=env.unwrapped; x=b.md["unwrapped"];shift=np.array([b.lattice.box[0]+1.,-.25,0.])
        def read(frame):
            return measure(b.lattice,b.species,b.lattice.ids,b.structure.site,x,x,b.structure.graph,b.structure.height,frame)
        s=read(dict(b.md,unwrapped=x+shift))
        assert s["retained"] and s["bonds_SiSi"]==1 and s["max_registered_displacement_A"]<1e-12
        assert not read(dict(b.md,forces=b.md["forces"]*np.nan))["retained"]
        assert not read(dict(b.md,unwrapped=x*np.nan))["finite"]


def test_rejected_receipt_and_exposure():
    from dataclasses import replace
    from fabrication_gym.environments.tasks import choose_action
    with make_hackathon_env("compact_si_trimer_v1",split="held_out",variant=0,interaction_scenario="favorable") as env:
        b=env.unwrapped;b.config=replace(b.config,rejection_diagnostics=True)
        # Replay a fixed documented failure without accessing a research archive.
        for seed in (7401,):
            env.reset(seed=seed)
            rng=np.random.default_rng(seed+700000)
            while True:
                a=choose_action(env,"random",rng)
                _,_,term,trunc,info=env.step(a)
                if term or trunc:break
            if info["termination_reason"]=="literature realization failed":
                rc=info["action_receipt"];ev=rc["sampled_events"][-1]
                assert rc["exposure"]["physical_beam_on_s"]==ev["time_s"]>0 and not rc["goal_complete"]
                d=ev["rejected_product"];assert d["rng_before_draw"] and len(d["pre_x_A"])==len(b.species)
                if ev["reason"]!="protected product":
                    assert d["missing_bonds"] and d["registered_sites"]==d["expected_sites"]
                    assert np.linalg.norm(d["minimum_force_eV_A"],axis=1).max()<.03
                return
        pytest.fail("Expected rejected fixture was absent")


def test_damage_fraction_uses_reduced_structure(monkeypatch):
    from fabrication_gym.simulation import literature_backend
    # Select the positive damage channel with the largest rate at this actual focus.
    def damage(rates,remaining,rng):
        return min(.125,remaining),int(np.argmax(np.asarray(rates).reshape(-1,2)[:,1]))*2+1
    monkeypatch.setattr(literature_backend,"next_hit",damage)
    def first_allowed(obs, mask):
        return int(np.flatnonzero(mask)[0])

    result = evaluate_policy(first_allowed, "adjacent_dimer", seed=1)
    assert result["damage"] and not result["completed"] and result["score"]==-.7
    assert result["structural_scope"] in ("verified vacancy product","unresolved vacancy")
    assert (result["target_fraction"] is None)==(result["structural_scope"]=="unresolved vacancy")
    recorded = evaluate_policy(first_allowed, "adjacent_dimer", seed=1, return_replay=True)
    replay = recorded.pop("replay")
    assert recorded == result
    assert replay.frames and any(trace.type == "scatter3d" for trace in replay.data)
