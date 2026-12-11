import numpy as np

from fabrication_gym import RunSettings, StructureDesign
from fabrication_gym.evaluation.showcase import Declaration, evaluate


def test_policy_callback_only_observes_public_state():
    # Exactly one possible start, with many distinct hidden transition streams.
    design = StructureDesign("One editable bond", 2, 1, (0,), protected=tuple(range(2, 8)))
    declared = Declaration(design, RunSettings(displacement=1, actions=1, exposure=2), episodes=24)
    fields = {"si_at_site", "target_si", "protected", "atom_at_site", "neighbors",
              "budget", "site_rates", "action_mask"}
    observations = []

    def decide(obs):
        assert set(obs) == fields
        return int(np.flatnonzero(obs["action_mask"])[-1])

    def inspect_observation(obs):
        action = decide(obs)
        observations.append({key: array.copy() for key, array in obs.items()})
        for array in obs.values():
            array.fill(0)
        return action

    config = dict(seed=44, agent_description="Observation-only check", training={}, baselines=())
    pristine = evaluate(declared, decide, **config)["runs"]["participant"]
    mutated = evaluate(declared, inspect_observation, **config)["runs"]["participant"]
    assert len(observations) == len({row["episode_seed"] for row in mutated}) == declared.episodes
    assert len({row["frames"][-1]["event"] for row in mutated}) > 1
    for snapshot in observations:
        for key in fields:
            np.testing.assert_array_equal(snapshot[key], observations[0][key])
    assert [r["frames"] for r in mutated] == [r["frames"] for r in pristine]


def test_periodic_target_complexity_with_isolated_si():
    design = StructureDesign("Trimer and isolated silicon", 2, 2, (0, 7, 9, 15))
    report = evaluate(Declaration(design, RunSettings(), episodes=2),
                      lambda obs: int(np.flatnonzero(obs["action_mask"])[0]),
                      agent_description="First legal action", training={}, seed=7, baselines=())
    assert report["target_geometry"] == dict(silicon_count=4, adjacent_si_pairs=2,
                                              connected_si_groups=2, largest_si_group=3)
