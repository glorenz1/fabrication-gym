"""Refit the submitted agent and compare its frozen-policy replay with the submission."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

from agent import Agent
from graphene_rl import CustomFabricationEnv, StructureDesign
from graphene_rl.participants import record_training
from graphene_rl.showcase import Declaration, evaluate, export_showcase

SOURCE = Path(__file__).resolve().parent


def without_timing(episode):
    times = {"inference_s", "simulator_s", "episode_s"}
    return dict(episode, metrics={k: v for k, v in episode["metrics"].items() if k not in times})


def reproduce(destination):
    destination = Path(destination).resolve()
    if destination == SOURCE:
        raise ValueError("Choose a separate output directory to preserve the reference submission")
    destination.mkdir(parents=True, exist_ok=True)
    reference = json.loads((SOURCE / "showcase.json").read_text())
    saved = json.loads((SOURCE / "training.json").read_text())
    design = StructureDesign.load(SOURCE / "structure.json")
    declaration = Declaration.load(SOURCE / "declaration.json")
    if design != declaration.structure or declaration.digest != reference["declaration_sha256"]:
        raise ValueError("The drawing or declaration differs from the evaluated target")
    design.save(destination / "structure.json")
    declaration.save(destination / "declaration.json")
    for file in ("agent.py", "reproduce.py", "constraints.txt"):
        copyfile(SOURCE / file, destination / file)
    config = {k: v for k, v in saved.items() if k not in ("checkpoint", "checkpoint_sha256")}
    with CustomFabricationEnv(design, declaration.settings) as env:
        model = Agent.train(env, steps=config["steps"], seed=config["seed"], **config["parameters"])
    checkpoint = destination / saved["checkpoint"]
    model.save(checkpoint)
    training = record_training(checkpoint, **config)
    if training != saved:
        raise ValueError("Retraining produced a different checkpoint")
    report = evaluate(declaration, Agent.load(checkpoint), agent_description=reference["agent_description"],
                      training=training, seed=reference["evaluation_seed"], baselines=tuple(reference["comparisons"]))
    for name, episodes in report["runs"].items():
        if list(map(without_timing, episodes)) != list(map(without_timing, reference["runs"][name])):
            raise ValueError(f"Trajectory or metric mismatch for {name}")
    if report["target_geometry"] != reference["target_geometry"] or report["comparisons"] != reference["comparisons"]:
        raise ValueError("The target geometry or paired baseline comparisons differ")
    export_showcase(report, destination)
    print(f"Reproduced the checkpoint and {sum(map(len, report['runs'].values()))} episode records in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    reproduce(parser.parse_args().output)
