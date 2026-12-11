import numpy as np
import pytest
from scipy.integrate import quad

from fabrication_gym.physics.geometry import Configuration
from fabrication_gym.environments.fabrication_3d import Fabrication3DEnv
from fabrication_gym.physics.probe import ElasticCollisions, ScanningProbe
from fabrication_gym.physics.thermal import ThermalPath
from fabrication_gym.physics.beam_model import ELECTRON_REST_EV, LIGHT_SPEED_A_FS, U_REST_EV


def test_probe_footprint_tilt_depth_and_periodic_images():
    probe = ScanningProbe(fwhm_A=1.3)
    positions = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 2.], [9., 0., 0.]])
    box = np.full(3, 10.)
    pbc = np.array([True, True, False])
    focus = np.zeros(3)
    axis = np.array([0., 0., 1.])
    flux, trans = probe.flux(positions, focus, axis, box, pbc, np.full(4, 0.2))
    assert flux[0] > flux[1] > 0
    assert flux[1] == pytest.approx(flux[3])
    assert trans[0] == trans[1] == trans[3] == 1 and 0 < trans[2] < 1
    tilted, _ = probe.flux(positions, focus, np.array([0.8,0.,0.6]), box, pbc, np.zeros(4))
    assert tilted[1] > flux[1]
    displaced, _ = probe.flux(positions, np.array([1.,0.,0.]), axis, box, pbc, np.zeros(4))
    assert displaced[1] > displaced[0]


def test_screened_rate_and_moving_target_conservation():
    axis = np.array([0.6, 0., 0.8])
    masses = np.array([12., 28.])
    velocities = np.array([[.03,-.01,.04], [-.02,.01,-.04]])
    kernel = ElasticCollisions(60, axis, masses, np.array([6,14]), velocities)
    for j in (0,1):
        s, a, b2 = kernel.screen[j], kernel.a[j], kernel.beta2[j]
        for lower in (0., .4, .95):
            integral = quad(lambda x: (1-b2*x+a*(np.sqrt(x)-x))/(s+x)**2, lower, 1)[0]
            assert kernel.cross_section(lower)[j] == pytest.approx(integral*kernel.scale[j], rel=1e-8)
        assert kernel.cross_section(1.)[j] == 0
        mass = masses[j]*U_REST_EV
        q = kernel.impulse(j,.8,.4) * mass/LIGHT_SPEED_A_FS
        p0 = kernel.atom_gamma[j]*mass*velocities[j]/LIGHT_SPEED_A_FS
        energy_gain = (2*p0@q + q@q)/(np.hypot(mass,np.linalg.norm(p0+q)) + kernel.atom_gamma[j]*mass)
        energy_loss = kernel.electron_E - np.hypot(ELECTRON_REST_EV,np.linalg.norm(kernel.electron_p*axis-q))
        assert energy_gain == pytest.approx(energy_loss,abs=1e-8)
    fixed = ElasticCollisions(60, axis, masses, np.array([6,14]), velocities*0)
    assert not np.array_equal(fixed.impulse(0,.8,.4),kernel.impulse(0,.8,.4))
    assert kernel.cross_section(.4)[1] > 0


def pair_cell():
    return Configuration(np.array([[4.,4.,4.],[5.45,4.,4.]]),np.array([6,6]),np.full(3,12.))


def test_full_dwell_matches_continuous_md_with_no_beam():
    probe = ScanningProbe(current_pA=0, dwell_s_per_unit=2e-15, slices=3)
    env = Fabrication3DEnv(pair_cell(), {0:[1.,1.,1.]}, probe=probe, time_mode="full",md_steps=3)
    env.reset(seed=14)
    reference = env.sim.advance_md(8)["positions"]
    env.reset(seed=14)
    obs, _, _, _, info = env.step([0,1,0])
    np.testing.assert_allclose(obs["positions_A"],reference,atol=1e-12)
    assert info["experiment_time_s"] == pytest.approx(4e-15, abs=1e-24)
    assert info["skipped_idle_s"] == 0 and info["md_time_fs"] == 4.
    assert info["incident_electrons"] == info["applied_hits"] == 0


def test_goal_requires_intact_bonds_and_beam_off_persistence():
    probe = ScanningProbe(current_pA=0,dwell_s_per_unit=.5e-15,slices=1)
    env = Fabrication3DEnv(pair_cell(),{0:[4.,4.,4.]},required_bonds=[(0,1)],probe=probe,
                           tolerance_A=.15,hold_steps=32,trajectory_stride=1)
    env.reset(seed=10)
    _, _, done, _, stable = env.step([0,0,0])
    assert done and stable["hold_steps_completed"] == 32
    assert env.last_trajectory[-1]["phase"] == "beam-off"
    env.reset(seed=10)
    for i in range(2):
        env.sim.apply_velocity_kick(i,[.07,0.,0.])
    env.md = env.sim.get_observation()
    _, _, done, _, transient = env.step([0,0,0])
    assert not done and 0 < transient["hold_steps_completed"] < 32
    env.reset(seed=10)
    env.md = env.sim.move_to_basin((1,), np.array([[0.,0.,4.]]))
    _, _, done, _, damaged = env.step([0,0,0])
    assert not done and damaged["hold_steps_completed"] == 0
    assert damaged["reward_terms"]["damage"] < 0


def test_catalogued_thermal_event_in_long_dark_dwell():
    # Synthetic, independently specified one-way event exercises the idle clock only.
    path = ThermalPath("test hop",(1,),((5.45,4.,4.),),((5.45,4.,7.),),0.05,1e6,.2)
    probe = ScanningProbe(current_pA=0,dwell_s_per_unit=.001,slices=1)
    env = Fabrication3DEnv(pair_cell(),{0:[1.,1.,1.]},probe=probe,thermal_paths=[path],md_steps=1)
    env.reset(seed=31)
    _, _, _, _, info = env.step([0,0,0])
    assert info["applied_hits"] == 0
    assert [name for name,t in info["thermal_events"]] == ["test hop"]
    assert 0 < info["thermal_events"][0][1] < .001
    assert info["skipped_idle_s"] > .00099
