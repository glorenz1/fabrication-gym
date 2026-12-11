from dataclasses import replace
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from fabrication_gym.environments.research import AtomicFabricationEnv, FabricationConfig, CompactBeamActions
from fabrication_gym.environments.tasks import PHYSICS_PROFILES, make_hackathon_env
from fabrication_gym.simulation import literature_backend as backend
from fabrication_gym.physics import literature_rates as lr
from fabrication_gym.physics.beam_model import max_recoil_eV, ELEMENTARY_CHARGE_C
from fabrication_gym.physics.probe import ScanningProbe
from fabrication_gym.physics.physical_exposure import irradiate


@pytest.mark.parametrize("energy",[50,55,60,65])
def test_threshold_window_and_convergence(energy):
    raw=[lr.cross_section(energy,t) for t in lr.FIT]
    np.testing.assert_allclose(raw,[lr.cross_section(energy,t,order=128) for t in lr.FIT],rtol=1e-10)
    exclusive=lr.event_sections(energy)
    assert np.all(np.isfinite(exclusive)) and np.all(exclusive>0)
    assert exclusive.sum()==pytest.approx(raw[0],rel=1e-13,abs=0)
    assert lr.maximum_energy(energy,12.,0.)==pytest.approx(max_recoil_eV(energy,12.))
    assert lr.maximum_energy(energy,12.,800)>lr.maximum_energy(energy,12.,0.)
    assert lr.cross_section(energy,25.,variance=0.)==0
    assert lr.cross_section(energy,lr.FIT[0],mass_u=13.) < raw[0]
    assert lr.velocity_variance('classical')<lr.VZ2
    with pytest.raises(ValueError):lr.velocity_variance('phonon',13.)


def test_flux_integral_and_periodic_site_hazards():
    p=ScanningProbe(fwhm_A=lr.EFFECTIVE_FWHM_A);box=np.array([24,24,30])
    xy=np.arange(-12,12,.2);x,y=np.meshgrid(xy,xy)
    pos=np.column_stack((x.ravel(),y.ravel(),0*x.ravel()))
    axis=np.array([0.,0.,1.]);focus=np.zeros(3);pbc=np.array([True,True,False])
    f,_=p.flux(pos,focus,axis,box,pbc,np.zeros(len(pos)))
    assert f.sum()*.2**2==pytest.approx(p.current_pA*1e-12/ELEMENTARY_CHARGE_C,rel=1e-10)
    small=np.array([4.,4.,30.])
    xy=np.arange(-2,2,.05);x,y=np.meshgrid(xy,xy)
    samples=np.column_stack((x.ravel(),y.ravel(),0*x.ravel()))
    tiled=lr.normal_flux(p,samples,focus,small,pbc)
    assert tiled.sum()*.05**2==pytest.approx(p.current_pA*1e-12/ELEMENTARY_CHARGE_C,rel=1e-12)
    at=np.array([[0.,0,0],[1.4,0,0]])
    r=lr.site_hazards(p,at,focus,box,pbc,60)
    assert r[0,0]>r[1,0]>0
    np.testing.assert_allclose(r,lr.site_hazards(p,at,focus+[24,0,0],box,pbc,60))
    assert not lr.site_hazards(replace(p,current_pA=0),at,focus,box,pbc,60).any()


@pytest.mark.parametrize("task",PHYSICS_PROFILES)
def test_gym_and_actions(task):
    with make_hackathon_env(task) as env:
        check_env(env,skip_render_check=True)
        _,info=env.reset(seed=42)
        if task==PHYSICS_PROFILES[2]:
            from fabrication_gym.evaluation.benchmarks import controller
            for kind in ('random','heuristic'):
                a=controller(env.unwrapped,np.random.default_rng(52),kind)
                assert env.action_space.contains(a) and info['model_anchor_mask'][a['atom_id']]
        else:
            assert sum(info['model_applicability_mask'])==9


def test_recompute_reciprocal_identity_then_censored_knockon(monkeypatch):
    sequence=iter([(1.,0),(.25,1)])
    hazards=[]
    def draw(rates,remaining,rng):
        hazards.append(rates.copy());return next(sequence)
    monkeypatch.setattr(backend,'next_hit',draw)
    with make_hackathon_env(PHYSICS_PROFILES[0],record=True) as env:
        _,i=env.reset(seed=2);e=env.unwrapped
        sites=e.structure.site.copy();species=e.species.copy();mass=e.mass.copy()
        a=int(np.flatnonzero(i['model_applicability_mask'])[1])
        obs,r,t,tr,i=env.step(a);receipt=i['action_receipt'];ex,ko=receipt['sampled_events']
        assert not np.allclose(hazards[0],hazards[1]) and ex['realized'] and ko['realized'] is None
        assert sites[ex['carbon_id']]==e.structure.site[ex['si_id']]
        assert sites[ex['si_id']]==e.structure.site[ex['carbon_id']]
        np.testing.assert_array_equal(e.species,species);np.testing.assert_array_equal(e.mass,mass)
        assert receipt['exposure']['requested']==5 and receipt['exposure']['charged']==1.25
        assert receipt['incident_electrons']==pytest.approx(35e-12*1.25/ELEMENTARY_CHARGE_C)
        assert receipt['damage_budget_used']==1 and e.damage==e.synthetic_damage==0
        assert t and not tr and not receipt['goal_complete'] and receipt['modeled_knock_on']
        assert receipt['model_parameters']['variance_z_m2_s2']==lr.VZ2
        assert receipt['post_event_topology_valid'] is None and receipt['topology_valid']
        assert receipt['physical_ejection_verified'] is None and receipt['recoils'] is None
        assert i['reward_components']['target_completion_bonus']==0
        assert i['termination_reason']=='modeled knock-on' and env.observation_space.contains(obs)


def test_failed_product_and_unsupported_geometry(monkeypatch):
    monkeypatch.setattr(backend,'next_hit',lambda *args:(.2,0))
    monkeypatch.setattr(backend,'realize_and_hold',lambda *args:(None,"fixture rejected product"))
    with make_hackathon_env(PHYSICS_PROFILES[0]) as e:
        _,i=e.reset(seed=1);p=e.unwrapped.md['unwrapped'].copy()
        _,_,done,cut,i=e.step(int(np.flatnonzero(i['action_mask'])[0]))
        np.testing.assert_array_equal(p,e.unwrapped.md['unwrapped'])
        assert not done and cut and not i['goal_complete'] and i['action_receipt']['realization_success'] is False
    with CompactBeamActions(AtomicFabricationEnv(FabricationConfig.literature()), si_slots=2) as e:
        _,i=e.reset(seed=1,options={'si_sites':[5,24],'goals':{'si_sites':(4,24)}})
        assert i['structural_action_mask'].any() and not i['model_applicability_mask'].any()
        _,_,done,cut,i=e.step(int(np.flatnonzero(i['structural_action_mask'])[0]))
        assert cut and not done and i['action_receipt']['exposure']['charged']==0.


def test_restart_recording_independence(tmp_path):
    envs=[make_hackathon_env(PHYSICS_PROFILES[1],record=r) for r in [True,False]]
    try:
        for e in envs:e.reset(seed=805)
        first=envs[0].step(2)
        assert first[-1]['action_receipt']==envs[1].step(2)[-1]['action_receipt']
        envs[0].save(tmp_path/'ep.npz')
        with CompactBeamActions.load(tmp_path/'ep.npz') as restored:
            a=int(np.flatnonzero(envs[0].legal_action_mask())[-1])
            assert restored.step(a)[-1]['action_receipt']==envs[0].step(a)[-1]['action_receipt']
    finally:
        for e in envs:e.close()


def test_event_driven_exposure_and_zero_clocks():
    cfg=FabricationConfig.electron_impact(record=False)
    with AtomicFabricationEnv(cfg) as env:
        env.reset(seed=9);p=env.md['positions'][4]
        args=env.engine,env.lattice,p
        zero=irradiate(*args,0,cfg.probe,np.random.default_rng(6))
        assert zero['delivered_s']==zero['incident_electrons']==zero['md_fs']==0
        row=irradiate(*args,.1,cfg.probe,np.random.default_rng(6),response_fs=4,recovery_fs=3,
                      hold_fs=2,max_hits=1)
        assert len(row['events'])==1 and 0<row['delivered_s']<.1
        hit=row['events'][0];assert hit['energy_eV']>0 and hit['beam_axis']==[0,0,1]
        assert row['md_fs']>=4 and row['beam_blanked_recovery_fs']<=3


def test_competing_wait_survival_and_no_current():
    from fabrication_gym.simulation.collision_response import next_hit
    rates=np.array([.4,.06]);rng=np.random.default_rng(845)
    samples=[next_hit(rates,1.6,rng) for _ in range(24000)]
    observed=np.array([sum(i==j for _,i in samples)/len(samples) for j in (0,1,None)])
    p0=np.exp(-rates.sum()*1.6)
    theory=np.r_[(1-p0)*rates/rates.sum(),p0]
    np.testing.assert_allclose(observed,theory,rtol=0,atol=.009)
    assert np.mean([w for w,i in samples])==pytest.approx((1-p0)/rates.sum(),abs=.012)
    assert next_hit([0,0],1.6,rng)==(1.6,None)
    assert next_hit(rates,0.,rng)==(0.,None)


def test_release_domain_and_zero_current_dose():
    cfg=FabricationConfig.literature()
    with pytest.raises(ValueError):
        replace(cfg, motion=replace(cfg.motion,directions=((1.,0.,0.),)))
    with CompactBeamActions(AtomicFabricationEnv(replace(cfg,probe=replace(cfg.probe,current_pA=0.))),si_slots=1) as e:
        _,i=e.reset(seed=6)
        a=int(np.flatnonzero(i['action_mask'])[0]);_,_,_,_,i=e.step(a)
        r=i['action_receipt']
        assert r['incident_electrons']==0 and r['sampled_events']==[] and r['exposure']['delivered']==1
        _,i=e.reset(seed=6,options={'beam_keV':54.})
        assert not i['model_applicability_mask'].any()
        _,_,t,tr,i=e.step(a)
        assert tr and not t and i['action_receipt']['exposure']['charged']==0


def test_real_physical_sampler_energy_and_momentum_closure():
    from fabrication_gym.physics.units import FS
    from fabrication_gym.physics.probe import ElasticCollisions
    from fabrication_gym.physics.beam_model import LIGHT_SPEED_A_FS, U_REST_EV
    mass=np.array([12.011]);v=np.array([[.007,-.012,.018]])
    s=ElasticCollisions(60,[0,0,1],mass,np.array([6]),v)
    dv=s.impulse(0,.90,1.23)
    q=mass[0]*dv
    work=((2*v[0]*mass[0]+q)@q)*FS**2/(2*mass[0])
    incoming=np.array([0.,0.,s.electron_p])
    outgoing=incoming-q*U_REST_EV/LIGHT_SPEED_A_FS
    loss=s.electron_E-np.hypot(510998.95,np.linalg.norm(outgoing))
    assert work==pytest.approx(loss,abs=3e-4)
