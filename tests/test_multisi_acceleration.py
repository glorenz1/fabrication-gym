"""Regression fixtures for the versioned multi-dopant and pristine-carbon options."""
from dataclasses import replace
from itertools import combinations
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from fabrication_gym.physics.compact_tersoff import checked
from fabrication_gym.environments.research import CompactBeamActions, FabricationConfig, RelativeBeam
from fabrication_gym.physics import background_damage as bg
from fabrication_gym.simulation import literature_backend as beam
from fabrication_gym.environments.tasks import FABRICATION_PROFILES, make_hackathon_env, choose_action, task_case, variant_count
from fabrication_gym.environments.research_config import Specimen


@pytest.mark.parametrize("task",FABRICATION_PROFILES)
def test_new_profiles_and_masks(task):
    with make_hackathon_env(task,split="validation",observation="full") as env:
        check_env(env,skip_render_check=True)
        obs,info=env.reset(seed=15)
        assert env.observation_space.contains(obs)
        b=env.unwrapped
        table=env._commands()
        for command in table[table[:,0]>=0]:
            assert b.legal_action_mask()[tuple(command)]
        np.testing.assert_equal(info["model_applicability_mask"],env.legal_action_mask())
        assert env.action_space.n==9*sum(b.species==14)


def test_layout_partitions_and_witnesses():
    for task in FABRICATION_PROFILES:
        seen=set()
        for split in ("train","validation","held_out"):
            for j in range(variant_count(task,split)):
                row=task_case(task,split,j)
                assert (row.initial,row.target) not in seen
                seen.add((row.initial,row.target))
                sites=list(row.initial)
                for start,end in row.witness:
                    assert start in sites and end not in sites and end not in row.protected
                    sites[sites.index(start)]=end
                assert sorted(sites)==sorted(row.target)


def test_force_kernel_updates_coordinates_and_types():
    for layout in (0,1):
        with make_hackathon_env('hybrid_multi_si_independent_v1',variant=layout,optimized=True) as env:
            env.reset(seed=1);m=env.unwrapped.engine.model
            for amount in (0,.07):
                x=env.unwrapped.md['unwrapped']+np.random.default_rng(172).normal(size=(96,3))*amount
                ref,f=m.checked(x);u,g=checked(m,x)
                np.testing.assert_allclose(g,f,rtol=1e-12,atol=1e-12)
                assert abs(u-ref)<1e-10


def test_pristine_phonon_cross_section():
    # Published normal-carbon 100 kV 95% confidence interval, supplementary histogram.
    assert .24<bg.pristine_section(100)*1e8<.45
    assert 0<bg.pristine_section(55)<bg.pristine_section(60)<bg.pristine_section(85)
    with pytest.raises(ValueError):bg.pristine_section(140)


def test_background_population_and_normalization():
    with make_hackathon_env(FABRICATION_PROFILES[-1],background_damage=bg.MODEL) as env:
        env.reset(seed=4);b=env.unwrapped
        owner,near=beam.channels(b);far,extra=bg.background_rates(b,b.md['positions'][near[0]])
        assert len(set(near))==9 and len(far)>0 and set(near).isdisjoint(far)
        assert np.all(extra[:,0]==0) and np.all(extra[:,1]>0)
        assert np.all(b.lattice.hops[np.ix_(b.structure.site[far],b.structure.site[np.unique(owner)])]>=4)
    rng=np.random.default_rng(450)
    counts=np.zeros(4)
    for _ in range(12000):
        _,idx=bg.sample_with_background(np.array([[.3,.2],[0,.5]]),1,2.,rng)
        counts[{None:0,0:1,1:2,3:3}[idx]]+=1
    p=np.exp(-2)
    np.testing.assert_allclose(counts/counts.sum(),[p,(1-p)*.3,(1-p)*.2,(1-p)*.5],atol=.012)


def test_rare_background_below_ulp():
    class ZeroBits:
        def integers(self,n):return 0
        def random(self):return .25
    assert bg._rare_bernoulli(1e-25,ZeroBits())
    assert not bg._rare_bernoulli(0.,ZeroBits())


def test_background_vacancy_restores(tmp_path,monkeypatch):
    monkeypatch.setattr(bg,'sample_with_background',lambda rates,n,dwell,rng:(.5,2*n+1))
    with make_hackathon_env(FABRICATION_PROFILES[0],record=True,background_damage=bg.MODEL) as env:
        _,info=env.reset(seed=17);b=env.unwrapped
        o,r,t,tr,i=env.step(int(np.flatnonzero(info['action_mask'])[0]))
        p=b.terminal_damage_product
        assert t and env.observation_space.contains(o)
        assert p['verified'] and p['si_id'] is None and p['removed_id'] not in p['active_ids']
        assert i['action_receipt']['sampled_events'][0]['channel']=='pristine-carbon knock-on'
        assert len(b.render().frames)==7
        path=tmp_path/'background.npz';env.save(path)
        with CompactBeamActions.load(path) as resumed:
            assert resumed.unwrapped.terminal_damage_product==p


def test_separate_domains_and_relative_control():
    with make_hackathon_env(FABRICATION_PROFILES[-1],relative_beam=RelativeBeam(1.5,(.1,10.))) as env:
        _,i=env.reset(seed=3);b=env.unwrapped
        assert i['model_anchor_mask'].sum()==9
        ring=beam.channels(b)[1]
        b.structure.graph[np.flatnonzero(b.species==14)[1],ring[0]]=True
        assert 'share' in beam.applicability(b)
    with pytest.raises(ValueError):FabricationConfig.literature(mode=FABRICATION_PROFILES[-1],independent_min_hops=7)


def test_three_si_domain_exit_and_exposure(monkeypatch):
    from fabrication_gym.environments.research import AtomicFabricationEnv, FabricationGoal
    # In this 96-site periodic cell all allowed triples have no in-domain onward edge.
    from fabrication_gym.environments.lattice import Lattice
    l=Lattice(6,4)
    sites=next(s for s in combinations(range(96),3) if all(l.hops[a,b]>=8 and
        np.linalg.norm(l.delta(l.positions[a]-l.positions[b])[:2])>=8 for a,b in combinations(s,2)))
    cfg=FabricationConfig.literature(mode=FABRICATION_PROFILES[-1],specimen=Specimen(nx=6,ny=4,si_sites=sites))
    goal=(*sites[:2],int(l.neighbors[sites[2]][0]))
    with AtomicFabricationEnv(cfg,goals=FabricationGoal(si_sites=goal)) as env:
        env.reset(seed=7)
        assert beam.applicability(env) is None
        owner,ids=beam.channels(env);old=env.structure.site.copy()
        monkeypatch.setattr(beam,'next_hit',lambda rates,seconds,rng:(.3,0))
        _,_,_,tr,i=env.step(np.array([owner[0],old[ids[0]],0,0]))
        assert tr and np.isclose(env.exposure,.3) and env.structure.site[owner[0]]==old[ids[0]]
        assert i['action_receipt']['sampled_events'][0]['domain_exit']


def test_checkpoint_and_recording_do_not_change_draws(tmp_path):
    with make_hackathon_env(FABRICATION_PROFILES[2],record=True) as a, make_hackathon_env(FABRICATION_PROFILES[2]) as b:
        _,info=a.reset(seed=903);b.reset(seed=903)
        path=tmp_path/'intact.npz';a.save(path)
        with CompactBeamActions.load(path) as restored:
            dose=int(np.flatnonzero(info['action_mask'])[1])
            outputs=[e.step(dose) for e in (a,b,restored)]
            for out in outputs[1:]:
                assert out[4]['action_receipt']['sampled_events']==outputs[0][4]['action_receipt']['sampled_events']
                assert out[1:4]==outputs[0][1:4]


def test_disabled_background_preserves_original_draws():
    with make_hackathon_env('hybrid_single_si_navigation_v1') as a, make_hackathon_env('hybrid_single_si_navigation_v1',optimized=False,background_damage=None) as b:
        _,i=a.reset(seed=902);b.reset(seed=902)
        for _ in range(5):
            action=choose_action(a,'dose_aware',np.random.default_rng(0))
            x,y=a.step(action),b.step(action)
            assert x[4]['action_receipt']['sampled_events']==y[4]['action_receipt']['sampled_events']
            assert x[1:4]==y[1:4]
            if x[2] or x[3]:break
