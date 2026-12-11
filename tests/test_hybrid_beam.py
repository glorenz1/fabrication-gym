from copy import deepcopy
from dataclasses import replace
import json
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest
from fabrication_gym.environments.research import AtomicFabricationEnv, CompactBeamActions, FabricationConfig, RelativeBeam
from fabrication_gym.environments.tasks import HYBRID_PROFILES,PHYSICS_PROFILES,make_hackathon_env
from fabrication_gym.simulation import literature_backend as rate, hybrid_products as product
from fabrication_gym.evaluation.recoil_library import recording,search
from fabrication_gym.physics.atomic_motion import AtomicMotion
from fabrication_gym.evaluation.structural_analysis import analyze
from fabrication_gym.physics.literature_rates import site_hazards


def action(info):return int(np.flatnonzero(info['structural_action_mask'])[2])


@pytest.mark.parametrize('profile',HYBRID_PROFILES)
def test_hybrid_gym_profiles(profile):
    with make_hackathon_env(profile) as env:
        check_env(env,skip_render_check=True)
        _,i=env.reset(seed=6)
        assert i['model_applicability_mask'].sum()==(18 if profile==HYBRID_PROFILES[2] else 9)


@pytest.mark.parametrize('record',[True,False])
def test_reduced_vacancy_force_and_checkpoint(tmp_path,monkeypatch,record):
    monkeypatch.setattr(rate,'next_hit',lambda rates,remaining,rng:(.7,1))
    with make_hackathon_env(HYBRID_PROFILES[0],record=record) as env:
        _,i=env.reset(seed=5);b=env.unwrapped;shape=b.md['positions'].shape;state=deepcopy(b.np_random.bit_generator.state)
        o,r,t,tr,i=env.step(action(i));p=i['terminal_damage_product'];hit=i['action_receipt'];ids=np.array(p['active_ids'])
        assert p['verified'] and t and not tr and r<0 and not i['goal_complete']
        assert p['removed_id'] not in ids and np.array_equal(ids,np.delete(b.lattice.ids,p['removed_id']))
        assert p['vacant_sites']==[p['removed_site']] and len(p['frames'])==6
        np.testing.assert_array_equal(p['species'],b.species[ids]);np.testing.assert_array_equal(p['mass_u'],b.mass[ids])
        f=p['frames'][-1];m=AtomicMotion(f['unwrapped_A'],p['species'],p['cell_A'],b.engine.config,velocities=f['velocities_A_fs'])
        np.testing.assert_allclose(m.physical_force,f['forces_eV_A'],rtol=1e-9,atol=1e-8)
        assert m.energy==pytest.approx(f['potential_eV'],abs=1e-8)
        assert b.np_random.bit_generator.state==state and shape==b.md['positions'].shape and env.observation_space.contains(o)
        assert hit['physical_ejection_verified'] is None and hit['recoils'] is None and hit['explicitly_resolved_recoil'] is False
        assert hit['event_times_s']==[.7] and hit['vacancy_hold_fs']==4*b.config.motion.dt_fs and hit['damage_budget_used']==1
        assert hit['exposure']['physical_beam_on_s']==.7 and i['reward_components']['target_completion_bonus']==0
        env.save(tmp_path/'v.npz')
        with CompactBeamActions.load(tmp_path/'v.npz') as restored:
            assert restored.unwrapped.terminal_damage_product==p
            with pytest.raises(gym.error.ResetNeeded):restored.step(0)
            restored.reset(seed=3);assert restored.unwrapped.terminal_damage_product is None


def test_unresolved_damage_counted_once(monkeypatch):
    calls=[]
    def knock(*args):calls.append(1);return .17,1
    def fail(*a,**k):raise FloatingPointError('nonfinite test fixture')
    monkeypatch.setattr(rate,'next_hit',knock);monkeypatch.setattr(product,'AtomicMotion',fail)
    with make_hackathon_env(HYBRID_PROFILES[0]) as env:
        _,i=env.reset(seed=3);o,r,t,tr,i=env.step(action(i));a=i['action_receipt']
        assert calls==[1] and t and not tr and env.observation_space.contains(o)
        assert a['damage_budget_increment']==1 and a['sampled_event']=='modeled carbon knock-on' and a['damage_failure_kind']=='numerical failure'
        assert a['structural_product_status']=='unresolved damage product' and not a['realization_success'] and r<0


@pytest.mark.parametrize('choice',[0,2])
def test_sampled_exchange_endpoint(monkeypatch,choice):
    events=iter([(.1,choice),(9.9,None)])
    monkeypatch.setattr(rate,'next_hit',lambda *args:next(events))
    with make_hackathon_env(HYBRID_PROFILES[0]) as env:
        _,i=env.reset(seed=1);b=env.unwrapped;s=b.structure.site.copy();si=np.flatnonzero(b.species==14)[0]
        ids=np.flatnonzero(b.structure.graph[si]);target=s[ids[0]]
        a=np.flatnonzero((env._commands()[:,1]==target)&(env._commands()[:,2]==2))[0]
        _,_,_,_,i=env.step(int(a));r=i['action_receipt'];e=r['sampled_events'][0]
        assert e['intended']==(choice==0) and e['realized'] and e['realization']==product.EXCHANGE
        assert b.structure.site[si]==s[e['carbon_id']] and b.structure.site[e['carbon_id']]==s[si]
        assert b.structure.intact and e['hold_fs']>0 and r['explicitly_resolved_recoil'] is False


@pytest.mark.parametrize('numerical',[False,True])
def test_exchange_failure_no_retry(monkeypatch,numerical):
    monkeypatch.setattr(rate,'next_hit',lambda *x:(.1,0))
    def fail(*args):
        if numerical:raise FloatingPointError('bad force')
        return None,'rejected endpoint'
    monkeypatch.setattr(rate,'realize_and_hold',fail)
    with make_hackathon_env(HYBRID_PROFILES[1]) as e:
        _,i=e.reset(seed=12);o,r,t,tr,i=e.step(action(i));a=i['action_receipt']
        assert len(a['sampled_events'])==1 and not a['sampled_events'][0]['realized']
        assert t==numerical and tr!=numerical and not a['goal_complete'] and e.observation_space.contains(o)
        assert a['action_category']==('numerical failure' if numerical else 'failed structural realization')


def test_multi_shared_carbon_and_domain_exit(monkeypatch):
    with make_hackathon_env(HYBRID_PROFILES[2]) as env:
        _,i=env.reset(seed=2);b=env.unwrapped
        # Hold an ideal, fully registered two-hop scaffold fixed during preparation.
        # A relaxed close pair may reconstruct before a beam action can be offered.
        a=5;two=int(np.flatnonzero(b.graph_hops[a]==2)[0])
        cfg=replace(b.config,specimen=replace(b.config.specimen,relax=False))
        with CompactBeamActions(AtomicFabricationEnv(cfg),si_slots=2) as close:
            _,i=close.reset(seed=2,options={'si_sites':[a,two],'goals':{'si_sites':(int(b.lattice.neighbors[a][0]),two)}})
            assert not i['model_applicability_mask'].any() and 'share' in i['literature_applicability_reason']
            _,_,t,tr,i=close.step(action(i));assert tr and not t and i['action_receipt']['exposure']['charged']==0
        _,i=env.reset(seed=2);b=env.unwrapped
        # Start at the exact limit and select a physical channel moving closer.
        a=5;other=int(np.flatnonzero(b.graph_hops[a]==8)[-1])
        _,i=env.reset(seed=8,options={'si_sites':[a,other],'goals':{'si_sites':(int(b.lattice.neighbors[a][0]),other)}})
        assert i['model_applicability_mask'].any()
        owners,ids=rate.channels(b);assert len(ids)==len(set(ids))==6
        j=next(j for j,k in enumerate(ids) if owners[j]==a and b.graph_hops[k,other]==7)
        monkeypatch.setattr(rate,'next_hit',lambda *args:(.1,j*2))
        _,_,t,tr,i=env.step(action(i));ev=i['action_receipt']['sampled_events'][-1]
        assert tr and not t and ev['realized'] and 'domain_exit' in ev
        assert b.structure.site[a]==ids[j] and i['action_receipt']['exposure']['charged']==.1


def test_checkpoint_continuation_and_relative_beam(tmp_path):
    cfg=FabricationConfig.hybrid(relative_beam=RelativeBeam(1.5,(.1,10)))
    with AtomicFabricationEnv(cfg) as env:
        _,i=env.reset(seed=82);id=int(np.flatnonzero(i['model_anchor_mask'])[0])
        a={'atom_id':id,'offset_A':np.array([.21,-.3]),'dwell_s':np.array(.22)}
        before=env.md['positions'][id].copy();_,_,t,tr,i=env.step(a);assert not(t or tr)
        rr=i['action_receipt'];np.testing.assert_allclose(rr['command']['focus_lab_A'],before+[.21,-.3,0])
        assert rr['exposure']['physical_beam_on_s']==.22
        env.save(tmp_path/'ck.npz')
        with AtomicFabricationEnv.load(tmp_path/'ck.npz') as restored:
            assert restored.step(a)[-1]['action_receipt']==env.step(a)[-1]['action_receipt']


def test_first_event_law_seeded_identical():
    for seed in (122,210):
        with make_hackathon_env(PHYSICS_PROFILES[1]) as old,make_hackathon_env(HYBRID_PROFILES[1]) as new:
            _,i=old.reset(seed=seed);new.reset(seed=seed)
            for _ in range(6):
                a=action(i);_,_,t,tr,i=old.step(a);_,_,tt,cc,j=new.step(a)
                left,right=i['action_receipt'],j['action_receipt']
                assert (t,tr)==(tt,cc) and left['exposure']==right['exposure']
                for k in ('rates_per_s','time_s','type','si_id','carbon_id'):
                    assert [x[k] for x in left['sampled_events']]==[x[k] for x in right['sampled_events']]
                if t or tr:break


def test_independent_rates_normal_fixed_focus(monkeypatch):
    with make_hackathon_env(HYBRID_PROFILES[2]) as env:
        _,i=env.reset(seed=10);b=env.unwrapped
        owners,atoms=rate.channels(b);seen=[]
        def observe(rates,remaining,rng):seen.append(rates.copy());return remaining,None
        monkeypatch.setattr(rate,'next_hit',observe)
        _,_,_,_,i=env.step(action(i));r=i['action_receipt']
        focus=r['command']['focus_lab_A']
        expected=np.vstack([site_hazards(b.config.probe,b.md['positions'][atoms[owners==s]],focus,b.lattice.box,b.lattice.pbc,b.beam_keV) for s in np.unique(owners)])
        np.testing.assert_allclose(seen[0].reshape(-1,2),expected)
        assert len(set(atoms))==6 and r['sampled_event']=='no structural change' and r['event_times_s']==[]
        assert r['command']['incident_direction']==[0,0,1]


def test_vacancy_verifier_separates_missing_from_ambiguous(monkeypatch):
    monkeypatch.setattr(rate,'next_hit',lambda *x:(.15,1))
    with make_hackathon_env(HYBRID_PROFILES[0]) as e:
        _,i=e.reset(seed=7);e.step(action(i));b=e.unwrapped;p=deepcopy(b.terminal_damage_product)
        assert p['verified'];product.validate_saved_product(b,p)
        corrupt=deepcopy(p);corrupt['frames'][-1]['forces_eV_A'].append([0,0,0])
        with pytest.raises(ValueError,match='per surviving atom'):product.validate_saved_product(b,corrupt)
        p['frames'][-1]['unwrapped_A'][0]=p['frames'][-1]['unwrapped_A'][1]
        with pytest.raises(ValueError,match='Collision'):product.validate_saved_product(b,p)


def test_readonly_recording_retrieval(tmp_path):
    from hashlib import sha256
    f=tmp_path/'r.npz'
    x=np.zeros((2,3));z=np.array([14,6]);np.savez(f,unwrapped=[x,x],velocities=[x,x],species=z,box=[12,13,14],atom_ids=[0,1],pbc=[1,1,0])
    row=dict(key='example',backend='diagnostic',verified_outcome='recovery',preparation='test',source=f.name,sha256=sha256(f.read_bytes()).hexdigest())
    index=tmp_path/'index.json';index.write_text(json.dumps(dict(recordings=[row])))
    assert search(index,backend='other')==[] and search(index,outcome='recovery')==[row]
    _,arr=recording(index,'example')
    before={k:(v[0] if k in ('unwrapped','velocities') else v) for k,v in arr.items()}
    recording(index,'example',initial=before)
    with pytest.raises(ValueError,match='Incompatible'):recording(index,'example',initial=dict(before,velocities=x+1))
    row['sha256']='0'*64;index.write_text(json.dumps(dict(recordings=[row])))
    with pytest.raises(ValueError,match='checksum'):recording(index,'example')


def test_vacancy_replay_uses_only_active_ids(monkeypatch):
    monkeypatch.setattr(rate,'next_hit',lambda *x:(.25,1))
    with make_hackathon_env(HYBRID_PROFILES[0],record=True) as env:
        _,i=env.reset(seed=5);env.step(action(i));b=env.unwrapped
        fig=b.render();v=b.terminal_damage_product;assert len(fig.frames)==len(v['frames'])+1
        for k,f in enumerate(fig.frames):
            ids=set(np.concatenate([q.customdata for q in f.data if q.name in ('Silicon atoms','Carbon atoms')]))
            assert len(ids)==len(b.species)-(k>0) and (v['removed_id'] in ids)==(k==0)
            assert not any('Δv' in (q.name or '') for q in f.data)
        assert fig.layout.sliders and fig.layout.updatemenus


def test_sampled_knockon_survives_realizer_exception(monkeypatch):
    monkeypatch.setattr(rate,'next_hit',lambda *args:(.4,1))
    def unavailable(*args):raise RuntimeError('back-end allocation failed')
    monkeypatch.setattr(product,'realize_vacancy',unavailable)
    with make_hackathon_env(HYBRID_PROFILES[0]) as env:
        _,i=env.reset(seed=11);_,r,t,tr,i=env.step(action(i));a=i['action_receipt']
        assert t and not tr and a['sampled_event']=='modeled carbon knock-on' and a['action_category']=='numerical failure'
        assert a['damage_budget_increment']==1 and a['damage_classification']=='unresolved damage product'
        assert a['exposure']['charged']==.4 and r<0
