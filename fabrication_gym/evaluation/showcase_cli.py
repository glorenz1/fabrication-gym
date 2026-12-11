"""Evaluate a saved starter checkpoint on a declared custom structure."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from fabrication_gym.agents.participants import ExposureAgent, ppo_policy
from .showcase import Declaration, evaluate, export_showcase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("declaration", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True, help="Training configuration JSON")
    parser.add_argument("--description", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Replay a previously reported evaluation seed")
    args = parser.parse_args()
    declaration = Declaration.load(args.declaration)
    training = json.loads(args.training.read_text())
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    if training.get("checkpoint_sha256", digest) != digest:
        parser.error("The checkpoint differs from the training record")
    training.update(checkpoint=args.checkpoint.name, checkpoint_sha256=digest)
    if args.checkpoint.suffix == ".zip":
        from sb3_contrib import MaskablePPO
        policy = ppo_policy(MaskablePPO.load(args.checkpoint))
    else:
        policy = ExposureAgent.load(args.checkpoint)
    report = evaluate(declaration, policy, agent_description=args.description, training=training, seed=args.seed)
    for path in export_showcase(report, args.output):
        print(path)


if __name__ == "__main__":
    main()
