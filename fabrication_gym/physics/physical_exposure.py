"""Optional fixed-normal irradiation experiment on an AtomicMotion engine.
Positions are piecewise frozen on the instrument clock. Between impacts an equilibrium
classical velocity ensemble approximates the rapidly decorrelating nuclear velocities.
The original Gym impact scheduler remains available independently.
"""
import numpy as np
from fabrication_gym.physics.units import FS, KB
from .beam_model import ELEMENTARY_CHARGE_C
from .probe import ElasticCollisions
from fabrication_gym.simulation.collision_response import next_hit, endpoint, classify, hold_evidence
from .impact_motion import apply_recorded_impulse
from fabrication_gym.evaluation.structural_analysis import analyze, sheet_translation


def irradiate(engine, lattice, focus, dwell_s, probe, rng, *, thermal_samples=8,
              response_fs=160., recovery_fs=100., hold_fs=16., temperature_K=300., max_hits=100):
    """Mutates the supplied engine. Returns beam dose, finite-time MD and marked collisions."""
    cfg=engine.config
    if (cfg.recoil_eV is not None or not np.array_equal(cfg.directions,((0.,0.,1.),))
            or cfg.beam_keV!=60 or not np.array_equal(cfg.pbc,(True,True,False))
            or any(probe.drift_A_s) or probe.min_angle_deg<=0 or cfg.stride!=1
            or np.count_nonzero(engine.species==14)!=1):
        raise ValueError("Use a 60 keV single-Si slab, stride one, fixed normal beam and sampled recoil")
    if (not np.isfinite([dwell_s,response_fs,recovery_fs,hold_fs,temperature_K]).all()
            or dwell_s<0 or not 0<hold_fs<=response_fs or recovery_fs<=0 or temperature_K<=0
            or type(thermal_samples) is not int or thermal_samples<1 or type(max_hits) is not int or max_hits<1):
        raise ValueError("Invalid exposure or recovery settings")
    steps=np.rint(np.array([response_fs,recovery_fs,hold_fs])/cfg.dt_fs).astype(int)
    if not np.allclose(steps*cfg.dt_fs,[response_fs,recovery_fs,hold_fs]) or steps[2]<2:
        raise ValueError("Verification and recovery times must resolve to whole MD steps")
    axis=np.array([0.,0.,1.]); xmin=np.sin(np.deg2rad(probe.min_angle_deg)/2)**2
    mass=engine.mass_u;origin=engine.snapshot()["unwrapped"];start=engine.time_fs
    elapsed=blanked=0.;hits=[];reason="dwell complete";integrated_hazard=0.
    focus=np.asarray(focus,float).copy()
    if focus.shape!=(3,) or not np.isfinite(focus).all():
        raise ValueError("Supply one finite laboratory focus")
    while elapsed<dwell_s:
        frame=engine.snapshot()
        shift=sheet_translation(lattice,frame["unwrapped"],origin,engine.species)
        state=analyze(lattice,frame["unwrapped"],engine.species,site_shift=shift)
        if not state.intact or state.collision:
            reason="unsupported pre-impact structure";break
        ensembles=rng.normal(size=(thermal_samples,len(mass),3))*np.sqrt(KB*temperature_K/mass)[None,:,None]/FS
        ensembles-=np.average(ensembles,axis=1,weights=mass)[:,None,:]
        scatters=[];rates=[]
        for v in ensembles:
            sc=ElasticCollisions(cfg.beam_keV,axis,mass,engine.species,v)
            sigma=sc.cross_section(xmin)
            flux,_=probe.flux(frame["positions"],focus,axis,engine.box,np.array(cfg.pbc),sigma)
            rates.append(flux*sigma/thermal_samples);scatters.append(sc)
        rates=np.array(rates)
        wait,mark=next_hit(rates.ravel(),dwell_s-elapsed,rng)
        elapsed+=wait;integrated_hazard+=wait*rates.sum()
        if mark is None:break
        k,atom=divmod(mark,len(mass));preK=frame["kinetic_eV"]
        frame["velocities"]=ensembles[k]
        engine.restore_frame(frame,external_force=np.zeros_like(origin))
        frame=engine.snapshot();initial=(frame,state)
        x,phi=scatters[k].sample_angles(rng,atom,xmin)
        hit=apply_recorded_impulse(engine,atom,scatters[k].impulse(atom,x,phi),axis,"screened elastic scattering")
        post=engine.snapshot()
        hit.update(beam_time_s=elapsed,cm_x=x,cm_phi_rad=phi,velocity_refresh_heat_eV=frame["kinetic_eV"]-preK,
                   focus_A=focus.tolist(),transverse_offset_A=lattice.delta(frame["positions"][atom]-focus)[:2].tolist())
        hits.append(hit)
        try:
            response=engine.advance(steps[0],phase="Unbiased impact MD")
            final=[endpoint(lattice,engine.species,initial,f,origin) for f in response[-steps[2]:]]
            outcome=classify(final,complete=True,initial_sites=state.site)
            hit.update(outcome=outcome,hold_evidence=hold_evidence(final),
                       nve_excursion_eV=max(abs(f["potential_eV"]+f["kinetic_eV"]-post["potential_eV"]-post["kinetic_eV"]) for f in response))
            if not all(f["intact"] and not f["collision"] for f in final):
                reason="unresolved or damaged response";break
            site=final[-1]["site_ids"]
            recovery_start=engine.time_fs
            try:
                recovery=engine.advance(steps[1],temperature=temperature_K,damping_fs=25.,phase="Beam-blanked thermal recovery")
            finally:
                blanked+=engine.time_fs-recovery_start
            st=endpoint(lattice,engine.species,initial,recovery[-1],origin)
            if not st["intact"] or st["collision"] or st["site_ids"]!=site:
                reason="unresolved recovery";break
        except (FloatingPointError,OverflowError) as error:
            hit.update(outcome="invalid or unstable structure",reason=str(error))
            reason="numerical failure";break
        if len(hits)>=max_hits and elapsed<dwell_s:
            reason="collision budget exhausted";break
    return dict(protocol="annealed_classical_exposure_v1",requested_s=dwell_s,delivered_s=elapsed,
                incident_electrons=probe.current_pA*1e-12*elapsed/ELEMENTARY_CHARGE_C,
                integrated_retained_hazard=integrated_hazard,beam_blanked_recovery_fs=blanked,
                md_fs=engine.time_fs-start,events=hits,reason=reason,thermal_samples=thermal_samples,
                temperature_K=temperature_K,response_fs=response_fs,recovery_fs=recovery_fs)
