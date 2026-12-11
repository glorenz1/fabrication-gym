from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from fabrication_gym.environments.research import AtomicFabricationEnv, CompactBeamActions, FabricationConfig, FabricationGoal, RelativeBeam, Specimen, make_hackathon_env
from fabrication_gym.simulation import literature_backend
from fabrication_gym.physics.atomic_motion import MotionConfig
from fabrication_gym.environments.compact_tasks import COMPACT_PROFILES,layouts,route
from fabrication_gym.physics.interacting_si import neighborhoods,descriptor,hazard_table
from fabrication_gym.physics.literature_rates import site_hazards
from fabrication_gym.evaluation.provenance import INTERACTING
from fabrication_gym.environments.lattice import Lattice
from fabrication_gym.evaluation.structural_analysis import analyze


@contextmanager
def specimen(si=(5,7),scenario="nominal",mode=INTERACTING,**kw):
    cfg=FabricationConfig.literature(mode=mode,interaction_scenario=scenario,specimen=Specimen(si_sites=si),
                                    motion=MotionConfig(minimizer="compact_v1"),**kw)
    with CompactBeamActions(AtomicFabricationEnv(cfg),si_slots=len(si),angle_index=0) as wrapper:
        wrapper.reset(seed=18)
        yield wrapper


def shared_fixture(b):
    c=next(c for c,(owners,_) in neighborhoods(b).items() if len(owners)>1)
    owners,ids,rates=hazard_table(b,b.md["positions"][c])
    return c,owners,ids,rates


@pytest.mark.parametrize("scenario",["nominal","conservative","favorable"])
def test_shared_exchange_is_one_marginal_with_disjoint_damage(scenario):
    with specimen(scenario=scenario) as e:
        b=e.unwrapped;c,owners,ids,r=shared_fixture(b);mask=ids==c
        original=site_hazards(b.config.probe,b.md["positions"][[c]],b.md["positions"][c],b.lattice.box,b.lattice.pbc,b.beam_keV)[0]
        assert np.all(np.isfinite(r)) and (r>=0).all()
        assert sorted(owners[mask].tolist())==[-1,5,7]
        assert np.count_nonzero(r[mask,1])==1 and len(set(r[mask&(owners>=0),0]))==1
        assert r[mask].sum()<=original.sum()*(1+1e-14)
        if scenario=="nominal":np.testing.assert_allclose(r[mask].sum(0),original,rtol=1e-14,atol=0)
        other=hazard_table(b,b.md['positions'][c]+[.75,0,0])[2]
        assert not np.array_equal(other,r)


@pytest.mark.parametrize("scenario",["nominal","conservative","favorable"])
def test_isolated_limit_matches_seeded_literature_clock(scenario):
    with specimen((5,),scenario) as new,specimen((5,),mode="literature_beam_v1") as old:
        for _ in range(6):
            a=int(np.flatnonzero(new.legal_action_mask())[-1])
            outputs=[e.step(a) for e in (new,old)]
            left,right=[o[-1]["action_receipt"] for o in outputs]
            assert left["exposure"]==right["exposure"]
            for field in ("time_s","si_id","carbon_id","type","rates_per_s","realized"):
                assert [r[field] for r in left["sampled_events"]]==[r[field] for r in right["sampled_events"]]
            np.testing.assert_array_equal(new.unwrapped.structure.site,old.unwrapped.structure.site)
            if any(outputs[0][2:4]):break


def test_classification_survives_permutation_periodic_translation_and_reflection():
    with specimen() as e:
        b=e.unwrapped;c,_,_,_=shared_fixture(b)
        original=descriptor(b,c)
        p=np.random.default_rng(28).permutation(len(b.species))
        # Invert about the midpoint of a bond, an exact honeycomb symmetry.
        center=(b.lattice.positions[5]+b.lattice.positions[6])/2
        for sign in (1,-1):
            x=center+sign*(b.md['positions'][p]-center)
            x += np.array([b.lattice.box[0],-2*b.lattice.box[1],0.])
            st=analyze(b.lattice,x,b.species[p]);assert st.intact
            proxy=SimpleNamespace(species=b.species[p],md={"positions":x},structure=st,lattice=b.lattice)
            desc=descriptor(proxy,int(np.flatnonzero(p==c)[0]))
            assert original["category"]==desc["category"]=="shared"
            assert original["silicon_neighbor_count"]==desc["silicon_neighbor_count"]==2
            for key in original["bond_lengths_A"]:
                np.testing.assert_allclose(sorted(original['bond_lengths_A'][key]),sorted(desc['bond_lengths_A'][key]))
            assert desc['si_pairs'][0]['same_buckling_side']==original['si_pairs'][0]['same_buckling_side']


def test_shared_swap_reclassifies_and_full_dwell_consumed(monkeypatch):
    with specimen() as e:
        b=e.unwrapped;c,owners,ids,_=shared_fixture(b);si=5;alternate=7
        j=int(np.flatnonzero((owners==alternate)&(ids==c))[0])
        action=int(np.flatnonzero((e._commands()[:,0]==si)&(e._commands()[:,1]==b.structure.site[c])&(e._commands()[:,2]==1))[0])
        calls=[]
        def hit(r,remaining,rng):
            calls.append(r.copy())
            return (.375,2*j) if len(calls)==1 else (remaining,None)
        monkeypatch.setattr(literature_backend,"next_hit",hit)
        _,_,_,_,i=e.step(action);rc=i["action_receipt"];ev=rc["sampled_events"][0]
        assert ev["realized"] and not ev["intended"] and ev["si_id"]==alternate
        assert ev["eligible_si_ids"]==[5,7] and ev["local_environment"]["category"]=="shared"
        assert len(calls)==2 and calls[1].shape!=calls[0].shape
        assert rc["exposure"]["physical_beam_on_s"]==5 and rc["exchange_hold_fs"]==2
        assert b.structure.graph[si,alternate] and b.structure.intact and np.all(b.structure.coordination==3)
        assert set(b.structure.site)==set(b.lattice.ids)


def test_shared_vacancy_and_continuation(tmp_path,monkeypatch):
    with specimen() as e:
        b=e.unwrapped;c,owners,ids,_=shared_fixture(b);idx=int(np.flatnonzero((owners<0)&(ids==c))[0])
        monkeypatch.setattr(literature_backend,"next_hit",lambda *args:(.23,2*idx+1))
        o,r,t,tr,i=e.step(int(np.flatnonzero(e.legal_action_mask())[0]))
        p=i["terminal_damage_product"];assert t and not tr and not i['goal_complete'] and e.observation_space.contains(o)
        assert p['removed_id']==c and c not in p['active_ids'] and p['verified']
        assert p['neighbor_si_ids']==[5,7] and set(p['silicon_coordination_after'])=={'5','7'}
        assert all(len(f["forces_eV_A"])==len(b.species)-1 for f in p["frames"])
        assert i['action_receipt']['recoils'] is None and i['action_receipt']['damage_budget_increment']==1
        e.save(tmp_path/'damage.npz')
        with CompactBeamActions.load(tmp_path/'damage.npz') as restored:
            assert restored.unwrapped.terminal_damage_product==p


def test_protected_event_preserved_and_not_resampled(monkeypatch):
    with specimen() as e:
        b=e.unwrapped
        e.reset(seed=8,options={'goals':FabricationGoal(si_sites=(4,7),protected_sites=(6,))})
        owners,ids,_=hazard_table(b,b.md['positions'][4])
        j=int(np.flatnonzero((owners==5)&(ids==6))[0])
        monkeypatch.setattr(literature_backend,"next_hit",lambda *args:(.25,j*2))
        _,_,t,tr,i=e.step(int(np.flatnonzero(e.legal_action_mask())[0]))
        rc=i["action_receipt"];ev,=rc["sampled_events"]
        assert tr and not t and not rc['goal_complete'] and not ev['realized'] and ev['reason']=='protected product'
        assert rc['exposure']['physical_beam_on_s']==.25 and b.structure.site[6]==6


@pytest.mark.parametrize("profile",COMPACT_PROFILES[:3])
def test_compact_gym_and_checkpoint(profile,tmp_path):
    with make_hackathon_env(profile,interaction_scenario='conservative') as e:
        check_env(e,skip_render_check=True)
        _,i=e.reset(seed=225);a=int(np.flatnonzero(e.legal_action_mask())[-1])
        e.save(tmp_path/'state.npz')
        with CompactBeamActions.load(tmp_path/'state.npz') as restored:
            assert restored.step(a)[-1]['action_receipt']==e.step(a)[-1]['action_receipt']


def test_custom_validation_relative_and_cycle_cost():
    with make_hackathon_env('custom_si_structure_v1',initial_sites=(13,38),target_sites=(1,2),
                           protected_sites=(8,),relative_beam=RelativeBeam(1.5,(.1,10.))) as e:
        obs,i=e.reset(seed=3);b=e.unwrapped
        assert not i['model_anchor_mask'][b.species==14].any()
        paid=dict(accepted=True,complete=False,exposure=1,damage=0,invalid=False)
        r=b.config.rewards
        assert sum(r.participant_components(2,1,**paid).values())+sum(r.participant_components(1,2,**paid).values())<=0
    with pytest.raises(ValueError):make_hackathon_env('custom_si_structure_v1',initial_sites=(0,1),target_sites=(2,2))
    with pytest.raises(ValueError):route(Lattice(),(5,7),(4,6),(4,))


def test_fixed_splits_and_model_domain():
    seen=set()
    for sets in layouts().values():
        for rows in sets.values():
            for r in rows:
                signature=(r['nx'],r['ny'],tuple(r['initial']),tuple(r['target']))
                assert signature not in seen;seen.add(signature)
    with pytest.raises(ValueError):FabricationConfig.literature(interaction_scenario="conservative")
    with specimen((7,6,8)) as e:
        b=e.unwrapped;assert all(k=='compact_three' for _,k in neighborhoods(b).values())
        b.structure.intact=False
        assert literature_backend.applicability(b)


def test_intermediate_target_and_reciprocal_cycle(monkeypatch):
    with specimen(record=True) as e:
        b=e.unwrapped
        e.reset(seed=1,options={'goals':FabricationGoal(si_sites=(5,6))})
        before=b.structure.site.copy();clocks=[]
        def hit(rates,remaining,rng):
            if len(clocks)==2:return remaining,None
            owners,ids,_=hazard_table(b,b.md['positions'][6])
            j=int(np.flatnonzero((owners==7)&(ids==6))[0])
            clocks.append(remaining)
            return .2,2*j
        monkeypatch.setattr(literature_backend,"next_hit",hit)
        a=int(np.flatnonzero((e._commands()[:,0]==7)&(e._commands()[:,1]==6)&(e._commands()[:,2]==2))[0])
        _,reward,t,tr,i=e.step(a)
        rc=i['action_receipt'];events=rc['sampled_events']
        assert not (t or tr or i['goal_complete']) and [r['time_s'] for r in events]==[.2,.4]
        assert set(events[0]['product_si_sites'])=={5,6} and np.array_equal(before,b.structure.site)
        assert i['reward_components']['target_progress']==0 and reward<0 and rc['exposure']['physical_beam_on_s']==10
        snapshots=b.commands[-1]['command']['literature']['conditional_environments']
        assert [s['start_s'] for s in snapshots]==[0.,.2,.4]
        assert all(c['exchange_products'] for s in snapshots for c in s['channels'])


def test_unsupported_relative_anchor_stops_with_zero_exposure():
    with make_hackathon_env(COMPACT_PROFILES[0],relative_beam=RelativeBeam(1.5,(.1,10.))) as e:
        _,i=e.reset(seed=31);b=e.unwrapped
        c=int(np.flatnonzero((b.species==6)&~i['model_anchor_mask'])[0])
        _,_,t,tr,i=e.step(dict(atom_id=c,offset_A=np.zeros(2),dwell_s=np.array(.5)))
        r=i['action_receipt']
        assert tr and not t and r['action_category']=='unsupported configuration'
        assert r['sampled_events']==[] and r['exposure']['physical_beam_on_s']==0
