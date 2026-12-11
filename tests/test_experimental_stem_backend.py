from dataclasses import replace
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from fabrication_gym.environments.research import FabricationConfig, AtomicFabricationEnv, CompactBeamActions
from fabrication_gym.simulation.experimental_stem_backend import experimental_action_mask


def gym_env():
    return AtomicFabricationEnv(
        FabricationConfig.experimental(record=True, dose_levels=(1, 5, 10))
    )


def test_gym_and_abstention(tmp_path):
    base = gym_env()
    check_env(base, skip_render_check=True)
    env = CompactBeamActions(base, si_slots=1)
    _, info = env.reset(seed=7)
    assert (
        env.action_space.n == 9
        and info["action_mask"].sum() == 9
        and not info["experimental_action_mask"].any()
    )
    before = base.md["unwrapped"].copy()
    rng = str(base.np_random.bit_generator.state)
    _, r, done, trunc, info = env.step(1)
    assert (
        trunc
        and not done
        and not info["success"]
        and not info["exchange_success"]
        and r <= 0
    )
    assert (
        not info["response_supported"]
        and info["episode_summary"]["delivered_beam_s"] == 0
    )
    assert info["exposure"] == 0 and str(base.np_random.bit_generator.state) == rng
    np.testing.assert_array_equal(before, base.md["unwrapped"])
    env.save(tmp_path / "ep.npz")
    restored = CompactBeamActions.load(tmp_path / "ep.npz")
    assert restored.unwrapped.mode == "experimental_stem"
    np.testing.assert_array_equal(restored.unwrapped.md["unwrapped"], before)
    restored.close()
    env.close()


def test_supported_sampling_component_preserves_ids_and_masks():
    # This test injects an explicit deterministic law and exercises only the realization code.
    base = gym_env()
    env = CompactBeamActions(base, si_slots=1)
    env.reset(seed=44)
    si = int(np.flatnonzero(base.species == 14)[0])
    dest = base.goals[0].si_sites[0]
    target = int(np.argsort(base.structure.site)[dest])
    k = np.flatnonzero(np.flatnonzero(base.structure.graph[si]) == target)[0] + 1

    class TestLaw:
        def predict(self, *_):
            return np.eye(4)[k]

    base.stem_model.released = True
    base.stem_model.model = TestLaw()
    assert experimental_action_mask(env).sum() == 3
    cmd = next(
        i for i in range(9) if env.action(i)[1] == dest and env.action(i)[2] == 1
    )
    before = base.species.copy()
    _, _, done, trunc, info = env.step(cmd)
    assert (
        done
        and not trunc
        and info["goal_complete"]
        and info["topology_valid"]
        and info["exchange_success"]
    )
    assert info["experimental_outcome"]["realization_success"]
    assert info["experimental_outcome"]["sampled_outcome"] == "intended"
    assert info["episode_summary"]["delivered_beam_s"] == 5.0
    np.testing.assert_array_equal(base.species, before)
    assert base.structure.site[si] == dest and base.structure.site[target] == si


def test_unintended_protected_product_is_atomic():
    from fabrication_gym.environments.goals import FabricationGoal

    cfg = FabricationConfig.experimental()
    base = AtomicFabricationEnv(
        cfg, FabricationGoal(si_sites=(4,), protected_sites=(6,))
    )
    base.reset(seed=6)
    ring = np.flatnonzero(base.structure.graph[5])
    protected = int(np.argsort(base.structure.site)[6])
    k = np.flatnonzero(ring == protected)[0] + 1

    class TestLaw:
        def predict(self, *_):
            return np.eye(4)[k]

    base.stem_model.released = True
    base.stem_model.model = TestLaw()
    before = base.md["unwrapped"].copy()
    _, _, done, trunc, info = base.step(np.array([5, 4, 1, 0]))
    assert (
        trunc
        and not done
        and not info["goal_complete"]
        and info["termination_reason"] == "experimental realization failed"
    )
    assert info["experimental_outcome"]["sampled_outcome"] == "unintended"
    assert (
        info["episode_summary"]["realization_failures"] == 1
        and info["episode_summary"]["delivered_beam_s"] == 5
    )
    np.testing.assert_array_equal(before, base.md["unwrapped"])


def test_incompatible_machine_conditions():
    from fabrication_gym.physics.probe import ScanningProbe

    cfg = FabricationConfig.experimental(
        probe=ScanningProbe(current_pA=35, dwell_s_per_unit=1)
    )
    base = AtomicFabricationEnv(cfg)
    base.reset(seed=7)
    _, _, _, _, i = base.step(np.array([5, 4, 1, 0]))
    assert "90 pA" in i["experimental_outcome"]["reason"]
    with pytest.raises(ValueError):
        replace(cfg, motion=replace(cfg.motion, directions=((1.0, 0.0, 0.0),)))
