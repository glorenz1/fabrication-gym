"""Evaluate a saved starter checkpoint on a declared custom structure."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from atomfab_gym.agents.reference import BASELINES, ExposureAgent, ppo_policy
from atomfab_gym.agents.tabular_agent import Agent
from .policy import EvaluationPlan, evaluate, export_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("declaration", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training", type=Path, help="Training configuration JSON")
    parser.add_argument("--description", default="Checkpoint policy")
    parser.add_argument("--baselines", nargs="*", choices=BASELINES, default=BASELINES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Replay a previously reported evaluation seed")
    args = parser.parse_args()
    declaration = EvaluationPlan.load(args.declaration)
    training = json.loads(args.training.read_text()) if args.training else {}
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    if training.get("checkpoint_sha256", digest) != digest:
        parser.error("The checkpoint differs from the training record")
    training.update(checkpoint=args.checkpoint.name, checkpoint_sha256=digest)
    if args.checkpoint.suffix == ".zip":
        from sb3_contrib import MaskablePPO
        policy = ppo_policy(MaskablePPO.load(args.checkpoint))
    else:
        data = json.loads(args.checkpoint.read_text())
        cls = ExposureAgent if data.get("format") == "graphene-exposure-agent-v1" else Agent
        policy = cls.load(args.checkpoint)
    report = evaluate(declaration, policy, agent_description=args.description, training=training, seed=args.seed,
                      baselines=args.baselines)
    for path in export_report(report, args.output):
        print(path)


if __name__ == "__main__":
    main()
