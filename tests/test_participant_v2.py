from dataclasses import replace
import numpy as np
import pytest

from fabrication_gym.environments.research import make_hackathon_env
from fabrication_gym.environments.tasks import V2_PROFILES, task_case, variant_count
from fabrication_gym.agents.controllers import public_action
from fabrication_gym.evaluation.structural_analysis import ActionIntegrity
from fabrication_gym.environments.lattice import Lattice
from fabrication_gym.simulation.training_transitions import FABRICATION_RATES, STOCHASTIC, SENSITIVE_RATES


@pytest.mark.parametrize("task", V2_PROFILES)
def test_frozen_v2_splits_and_positive_probability_witnesses(task):
    lattice = Lattice()
    targets, starts = set(), set()
    scenarios = set()
    for split in ("train", "validation", "held_out"):
        for i in range(variant_count(task, split)):
            case = task_case(task, split, i)
            assert case.target not in targets and case.initial not in starts
            targets.add(case.target)
            starts.add(case.initial)
            scenarios.add(case.scenario)
            occupied = set(case.initial)
            assert 4 <= len(case.witness) <= min(case.exposure_budget, case.episode_steps)
            for source, dest in case.witness:
                law = SENSITIVE_RATES if dest in case.sensitive else (
                    STOCHASTIC if case.scenario == "stochastic" else FABRICATION_RATES)
                assert law.exchange[0] > 0 and dest in lattice.neighbors[source]
                assert dest not in occupied and source in occupied
                assert dest not in case.protected and source not in case.protected
                occupied.remove(source)
                occupied.add(dest)
            assert occupied == set(case.target)
    assert scenarios == {"stochastic", "fabrication"}
    with pytest.raises(ValueError):
        task_case(task, "held_out", variant_count(task, "held_out"))


@pytest.mark.parametrize("task", V2_PROFILES)
def test_v2_public_policy_inputs_and_checkpoint(task, tmp_path):
    from fabrication_gym.environments.research import CompactBeamActions
    with make_hackathon_env(task, split="validation", variant=1) as env:
        obs, info = env.reset(seed=512)
        assert env.observation_space.contains(obs)
        rates = obs["site_rates"]
        np.testing.assert_allclose(rates.sum(axis=2), 1)
        sensitive = env.unwrapped.config.sensitive_sites[0]
        np.testing.assert_array_equal(rates[sensitive, :, 2], SENSITIVE_RATES.damage)
        for policy in ("random", "greedy", "dose_aware"):
            a = public_action(task, obs, info["model_applicability_mask"], np.random.default_rng(8), policy)
            assert info["structural_action_mask"][a]
        env.save(tmp_path/"v2.npz")
        with CompactBeamActions.load(tmp_path/"v2.npz") as restored:
            first = env.step(a)
            second = restored.step(a)
        assert first[-1]["action_receipt"] == second[-1]["action_receipt"]
        assert first[1:4] == second[1:4]
        np.testing.assert_array_equal(first[0]["site_rates"], second[0]["site_rates"])


def test_reformed_bond_is_separate_from_persistent_damage():
    with make_hackathon_env() as env:
        env.reset(seed=0)
        e = env.unwrapped
        state = e.structure
        graph = state.graph.copy()
        i, j = e.lattice.edges[0]
        graph[i, j] = graph[j, i] = False
        broken = replace(state, graph=graph, intact=False, coordination=graph.sum(axis=1))
        watch = ActionIntegrity(state.graph)
        for s, hold in ((broken, False), (state, True), (state, True)):
            watch.observe(e.lattice, s, e.initial_sites, state.graph, e.md, hold=hold)
        row = watch.result(set(), True, final_graph=state.graph)
        assert row["transient_broken_and_reformed_bonds"] == [[i, j]]
        assert row["persistent_structural_damage"] is False and row["ejected_atom_ids"] == []


def test_unconfigured_upstream_dependency_masks_only_model_support(monkeypatch):
    from fabrication_gym.environments.research import AtomicFabricationEnv, CompactBeamActions, FabricationConfig
    monkeypatch.delenv("PUTTING_DUNE_PYTHON", raising=False)
    with CompactBeamActions(AtomicFabricationEnv(FabricationConfig.putting_dune())) as env:
        _, info = env.reset(seed=4)
        assert info["structural_action_mask"].any() and not info["model_applicability_mask"].any()
        assert "PUTTING_DUNE_PYTHON" in info["putting_dune_applicability_reason"]


def test_ejection_requires_persistent_detachment_and_outward_velocity():
    with make_hackathon_env() as env:
        env.reset(seed=6)
        e = env.unwrapped
        start = e.structure
        frame = {k: e.md[k].copy() for k in ("unwrapped", "velocities")}
        frame["unwrapped"][0, 2] += 6.
        frame["velocities"][0, 2] = .1
        detached = e._structure_at(frame["unwrapped"])
        watch = ActionIntegrity(start.graph)
        for _ in range(2):
            watch.observe(e.lattice, detached, e.initial_sites, start.graph, frame, hold=True)
        assert watch.result({0}, True)["ejected_atom_ids"] == [0]
        assert watch.result({0}, False)["ejected_atom_ids"] is None
        frame["velocities"][0, 2] *= -1
        watch.observe(e.lattice, detached, e.initial_sites, start.graph, frame, hold=True)
        assert watch.result({0}, True)["ejected_atom_ids"] == []


def test_optional_electronic_dependency_has_actionable_error(monkeypatch):
    import sys
    from fabrication_gym.physics.tight_binding import TightBinding
    monkeypatch.setitem(sys.modules, "tblite.ase", None)
    with pytest.raises(ImportError, match="reactive"):
        TightBinding([6], [10.,10.,30.], capacity=12, pbc=(True, True, False))
