import numpy as np
import pytest

from fabrication_gym.visualization.beam_overlay import BeamGeometry, RECOIL_SCALE_FS, recorded_recoil, recoil_traces


def points(trace):
    return np.column_stack((trace.x, trace.y, trace.z))


@pytest.mark.parametrize(("raw", "tilt", "azimuth"), [
    ((0, 0, 5), 0, None), ((0, 0, -2), 180, None),
    ((0, -3, 4), np.degrees(np.arctan2(3, 4)), 270), ((-1, 1, 0), 90, 135),
])
def test_beam_axis_and_true_convergence(raw, tilt, azimuth):
    focus = np.array([2.1, 5.2, 15.])
    direction = raw / np.linalg.norm(raw)
    geometry = BeamGeometry(raw, 30.0)
    shaft, head, cone, rim = geometry.traces(focus)
    upstream, tip = points(shaft)
    np.testing.assert_array_equal(tip, focus)
    np.testing.assert_allclose((tip-upstream)/np.linalg.norm(tip-upstream), direction)
    np.testing.assert_allclose(points(head)[0], focus)
    assert head.anchor == "tip" and geometry.theta_deg == pytest.approx(tilt)
    assert geometry.phi_deg == azimuth
    vertices = points(cone)
    assert 0 < cone.opacity < 1
    np.testing.assert_allclose(points(rim)[:-1], vertices[1:])
    np.testing.assert_array_equal(vertices[0], focus)
    rays = vertices[1:] - focus
    axial = -rays @ direction
    assert np.all(axial > 0)
    np.testing.assert_allclose((rays + axial[:,None]*direction) @ direction, 0, atol=1e-13)
    angle = np.arctan2(np.linalg.norm(rays + axial[:,None]*direction,axis=1), axial)
    np.testing.assert_allclose(angle, 0.030, atol=1e-13)


def test_recoil_uses_struck_atom_and_instantaneous_hit_history():
    first = dict(atom=0, time_fs=5., energy_eV=2., dv_A_fs=[0,0,.03])
    second = dict(atom=1, time_fs=5., energy_eV=3., dv_A_fs=[-.02,.03,.04])
    f = dict(phase="screened elastic scattering", time_fs=5.,
             command={"atom": 0, "impulses": [first, second]})
    assert recorded_recoil(f) is second
    assert recorded_recoil(dict(f, phase="Unbiased impact MD")) is None
    xyz = np.array([[0.,0.,0.],[1.,2.,3.]])
    shaft, head = recoil_traces(second, xyz, "Nuclear recoil Δv")
    base, tip = points(shaft)
    np.testing.assert_array_equal(base, xyz[1])
    np.testing.assert_allclose(tip-base, np.array(second["dv_A_fs"])*RECOIL_SCALE_FS)
    np.testing.assert_allclose(points(head)[0], tip)
    assert all(not len(t.x) for t in recoil_traces(None,xyz,"Nuclear recoil Δv"))
    assert all(not len(t.x) for t in BeamGeometry((1,0,0),0.).traces(xyz[0])[2:])


def test_renderer_uses_recorded_incidence_index():
    from fabrication_gym.physics.atomic_motion import MotionConfig
    from fabrication_gym.physics.probe import ScanningProbe
    from fabrication_gym.environments.research_config import FabricationConfig
    from fabrication_gym.environments.atomistic import AtomicFabricationEnv

    cfg = FabricationConfig(mode="impact_motion", motion=MotionConfig(
        directions=((0,0,1), (0,-3,4)), impact_steps=2, hold_steps=2, stride=1),
        probe=ScanningProbe(current_pA=0, convergence_mrad=55))
    with AtomicFabricationEnv(cfg) as env:
        env.reset(seed=71)
        env.step([4,4,0,1])
        fig = env.render()
        for scene in (fig, *fig.frames):
            assert not any("atomic path" in t.name.lower() for t in scene.data)
            markers = {t.name for t in scene.data if t.type == "scatter3d" and "markers" in t.mode}
            assert markers == {"Carbon atoms", "Silicon atoms", "Target sites", "Commanded focus"}
            lines = {t.name for t in scene.data if t.type == "scatter3d" and "lines" in t.mode}
            assert lines == {"Bonds", "Incident axis", "Convergence rim", "Nuclear recoil Δv"}
        assert "Awaiting beam aim" in fig.frames[0].layout.annotations[0].text
        frame = fig.frames[1]
        shaft = next(t for t in frame.data if t.name=="Incident axis" and t.type=="scatter3d")
        origin = env.initial["unwrapped"][np.flatnonzero(env.species == 14)[0]]
        focus = origin + env.lattice.delta(np.asarray(env.frames[1]["command"]["focus"]) - origin)
        spot = next(t for t in frame.data if t.name == "Commanded focus")
        np.testing.assert_array_equal(points(spot), focus[None, :])
        assert len(next(t for t in fig.frames[0].data if t.name == "Commanded focus").x) == 0
        axis = points(shaft)[1]-points(shaft)[0]
        np.testing.assert_allclose(axis/np.linalg.norm(axis), [0,-.6,.8], atol=1e-13)
        np.testing.assert_allclose(points(shaft)[1], focus)
        assert all(s in frame.layout.annotations[0].text for s in ("36.9°", "270°", "55 mrad"))
