"""Selected paths in the shared Plotly fabrication renderer."""
import numpy as np
import pytest

from fabrication_gym.visualization.rendering import _action_paths


def frame(action, cmd=None, sites=(0, 1, 2), phase="Guided tilted MD", time_fs=0.0):
    return dict(action=action, command=cmd, site_of_atom=np.array(sites), phase=phase, time_fs=time_fs)


def test_guided_pair_is_selected_by_pre_action_occupancy():
    # Fixture in a fixed periodic image. Si 0 crosses x=10 and y=10 during action 1.
    species = np.array([14, 6, 6])
    xyz = np.array([[[9.6, 9.7, 0.1], [10.9, 10.9, 0.0], [8.5, 9.2, 0.0]],
                    [[9.9, 10.0, -0.5], [10.4, 10.6, 0.8], [8.5, 9.2, 0.1]],
                    [[10.7, 10.9, -0.1], [9.8, 9.7, 0.0], [8.5, 9.2, 0.0]],
                    [[10.3, 10.6, 0.5], [10.1, 10.0, -0.9], [8.5, 9.2, 0.1]],
                    [[9.7, 9.7, 0.1], [10.9, 10.9, 0.0], [8.5, 9.2, 0.0]]])
    go = dict(atom=0, aim=1)
    back = dict(atom=0, aim=0)  # Site 0 now holds carbon 1.
    frames = [frame(0), frame(1, go, (-1, -1, 2)), frame(1, go, (1, 0, 2)),
              frame(2, back, (-1, -1, 2)), frame(2, back)]
    paths = list(_action_paths(frames, species, xyz, "guided_motion"))
    for i, (active, previous) in enumerate(paths):
        for atom, z in enumerate((14, 6)):
            if i:
                start = 0 if i <= 2 else 2
                np.testing.assert_array_equal(active[z], xyz[start:i + 1, atom])
            else:
                assert not len(active[z])
            if i > 2:
                np.testing.assert_array_equal(previous[z], xyz[:3, atom])
            else:
                assert not len(previous[z])


def test_off_target_recoil_starts_at_the_hit_and_histories_break_between_atoms():
    species = np.array([14, 6, 6])
    xyz = np.arange(8 * 3 * 3, dtype=float).reshape(8, 3, 3)
    aim = dict(atom=1, aim=2)
    after_hit = dict(aim, impulses=[dict(atom=2, time_fs=3.)])
    frames = [frame(0), frame(1, aim), frame(1, aim),
              frame(1, after_hit, phase="screened elastic scattering", time_fs=3.),
              frame(1, after_hit), frame(2, dict(atom=0, aim=0)), frame(2, dict(atom=0, aim=0)),
              frame(3)]  # Invalid action. The completed paths remain available.
    paths = list(_action_paths(frames, species, xyz, "impact_motion"))
    for i in (1, 2):
        np.testing.assert_array_equal(paths[i][0][6], xyz[:i + 1, 1])
        assert not len(paths[i][0][14])
    expected = np.vstack([xyz[:5, 1], np.full((1, 3), np.nan), xyz[3:5, 2]])
    np.testing.assert_array_equal(paths[4][0][6], expected)
    for i in (5, 6, 7):
        np.testing.assert_array_equal(paths[i][1][6], expected)
        assert not len(paths[i][0][6])
    np.testing.assert_array_equal(paths[7][1][14], xyz[4:7, 0])
    assert not len(paths[7][0][14])


@pytest.mark.parametrize("mode", ["fast", "unbiased_md"])
def test_no_selected_md_trail_for_synthetic_jumps_or_passive_frames(mode):
    paths = list(_action_paths([frame(0), frame(1, dict(atom=0, aim=1))], np.array([14, 6]),
                               np.zeros((2, 2, 3)), mode))
    assert all(not len(points) for pair in paths for layer in pair for points in layer.values())
