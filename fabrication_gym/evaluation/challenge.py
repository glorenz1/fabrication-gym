"""Local compact fabrication challenge, with an episode score separate from training reward."""
from dataclasses import replace
from functools import lru_cache
from importlib.resources import files
from itertools import permutations, product
import hashlib
import json
import math
import gymnasium as gym
import numpy as np
from fabrication_gym.environments.actions import CompactBeamActions
from fabrication_gym.environments.compact_tasks import configuration
from fabrication_gym.environments.goals import FabricationGoal

FAMILIES = ("adjacent_dimer","connected_trimer","linear_trimer","chevron")
SCENARIOS = ("favorable","nominal","conservative")


def layout_signature(lattice, initial, target, protected):
    """Canonical colored graph-distance fingerprint. Equal fingerprints may overgroup layouts."""
    shortest = lattice.hops
    groups = tuple(tuple(s) for s in (initial,target,protected))
    signature = min(tuple(int(shortest[a,b]) for i,a in enumerate(order) for b in order[i+1:])
                    for subset in product(*(permutations(g) for g in groups))
                    for order in [sum(subset,())])
    key = (tuple(sorted((lattice.nx,lattice.ny))),tuple(map(len,groups)),signature)
    return hashlib.sha256(repr(key).encode()).hexdigest()


@lru_cache(maxsize=1)
def _manifest():
    return json.loads(files("fabrication_gym.data").joinpath("challenge_layouts_v1.json").read_text())


def make_challenge_env(family, *, split="train", variant=0, scenario="nominal",
                       observation="compact", record=False, optimized=True, relative_beam=None, rejection_diagnostics=False):
    if family not in FAMILIES or split not in ("train","validation","held_out"):
        raise ValueError("Choose a published family and split")
    if scenario not in SCENARIOS or observation not in ("compact","full"):
        raise ValueError("Choose a documented scenario and compact or full observation")
    rows=_manifest()["families"][family][split]
    if type(variant) is not int or not 0<=variant<len(rows):
        raise ValueError("Layout index is outside this split")
    row=rows[variant]
    cfg=configuration("compact_challenge_v1/"+family,row,scenario,observation,record,optimized,None,relative_beam,1)
    cfg=replace(cfg,rejection_diagnostics=rejection_diagnostics)
    goal=FabricationGoal(name=row["id"],si_sites=tuple(row["target"]),protected_sites=tuple(row["protected"]))
    env=gym.make("fabrication_gym/AtomicFabrication-v0",config=cfg,goals=goal)
    return env if relative_beam is not None else CompactBeamActions(env,si_slots=len(row["initial"]),angle_index=0)


def competition_score(*, completed, damage, delivered_s, budget_s, invalid=False, unresolved=False):
    """Signed terminal score. Inputs are accumulated and verified by the evaluator."""
    if not math.isfinite(budget_s) or budget_s<=0 or not math.isfinite(delivered_s) or not 0<=delivered_s<=budget_s+1e-9:
        raise ValueError("Invalid physical exposure ledger")
    if completed and (damage or unresolved):
        raise ValueError("Damage or unresolved structure cannot be a verified completion")
    if invalid:
        return -1.
    if unresolved or damage:
        return -.7
    if not completed:
        return -.2
    return 1.-.2*min(1.,delivered_s/budget_s)


def evaluate_policy(policy, family, *, split="validation", variant=0, scenario="nominal", seed=0,
                    return_replay=False):
    """Score policy(obs, applicable_mask). Set return_replay to include the episode's Plotly figure."""
    with make_challenge_env(family, split=split, variant=variant, scenario=scenario, record=return_replay) as env:
        result = _evaluate_episode(policy, env, seed)
        if return_replay:
            result["replay"] = env.unwrapped.render()
        return result


def _evaluate_episode(policy, env, seed):
    obs,info=env.reset(seed=seed)
    invalid=False
    while True:
        mask=info["model_applicability_mask"].copy()
        try:
            action=policy(obs,mask.copy())
        except Exception as error:
            action=None
            policy_error=type(error).__name__
        else:
            policy_error=None
        if action is None:
            b=env.unwrapped
            return dict(completed=False,damage=False,delivered_s=float(b.exposure*b.config.probe.dwell_s_per_unit),
                        budget_s=float(b.config.exposure_budget*b.config.probe.dwell_s_per_unit),invalid=True,
                        unresolved=False,score=-1.,terminal=policy_error or "participant stopped",actions=b.steps,
                        target_fraction=len(set(b.structure.site[b.species==14])&set(b.goals[0].si_sites))/len(b.goals[0].si_sites))
        invalid |= (isinstance(action,(bool,np.bool_)) or not env.action_space.contains(action) or not mask[int(action)])
        obs,_,term,trunc,info=env.step(action)
        if term or trunc:
            break
    b=env.unwrapped;reason=info["termination_reason"];budget=b.config.exposure_budget*b.config.probe.dwell_s_per_unit
    result=dict(completed=bool(info["goal_complete"]),damage=bool(b.modeled_knock_on),delivered_s=float(b.exposure*b.config.probe.dwell_s_per_unit),
                budget_s=float(budget),invalid=bool(invalid),unresolved=reason not in ("goal complete","modeled knock-on","action limit","exposure budget"))
    goals = set(b.goals[0].si_sites)
    sites = set(b.structure.site[b.species == 14])
    fraction = len(sites & goals) / len(goals)
    scope = "last accepted intact structure" if result["unresolved"] else "intact endpoint"
    product = b.terminal_damage_product
    if product is not None:
        fraction = None
        scope = "unresolved vacancy"
        if product["verified"]:
            species = np.asarray(product["species"])
            final_sites = np.asarray(product["frames"][-1]["site_ids"])
            fraction = len(set(final_sites[species == 14]) & goals) / len(goals)
            scope = "verified vacancy product"
    return dict(**result, score=competition_score(**result), terminal=reason, actions=b.steps,
                target_fraction=fraction, structural_scope=scope)
