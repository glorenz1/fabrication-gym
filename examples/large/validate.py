"""Train or replay optional participant designs using the public fabrication workflow."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from sb3_contrib import MaskablePPO

from graphene_rl import CustomFabricationEnv, StructureDesign
from graphene_rl.design import write_json
from graphene_rl.participants import ExposureAgent, ppo_policy, ppo_settings, train_ppo
from graphene_rl.showcase import Declaration, evaluate, export_showcase

ROOT = Path(__file__).resolve().parent
DESIGNS = ("fused-rings", "letter-h", "ring", "utk")
SEED = 8675309
DESCRIPTIONS = {
    "exposure": "Greedy selects the silicon and neighbor. The learned six-entry reward table selects exposure.",
    "ppo": "Masked PPO selects the silicon, neighbor and exposure jointly. The simulator supplies the legality mask.",
}


def untimed(episode):
    return dict(episode, metrics={k: v for k, v in episode["metrics"].items()
                                 if k not in ("inference_s", "simulator_s", "episode_s")})


def run(name, output, replay):
    folder = ROOT / name
    design = StructureDesign.load(folder / "structure.json")
    declaration = Declaration.load(folder / "declaration.json")
    if design != declaration.structure:
        raise ValueError("The imported design differs from the formal declaration")
    reference = None
    for algorithm, description in DESCRIPTIONS.items():
        destination = output / name / algorithm
        destination.mkdir(parents=True, exist_ok=True)
        checkpoint = ((folder if replay else output / name) / algorithm /
                      ("agent.json" if algorithm == "exposure" else "agent.zip"))
        if replay:
            training = json.loads((checkpoint.parent / "training.json").read_text())
        else:
            training = dict(algorithm=algorithm, steps=2048, seed=17, settings=asdict(declaration.settings),
                            design=asdict(design), checkpoint=checkpoint.name, numpy=version("numpy"),
                            torch=version("torch"), sb3_contrib=version("sb3-contrib"))
            started = perf_counter()
            with CustomFabricationEnv(design, declaration.settings) as env:
                args = dict(steps=training["steps"], seed=training["seed"])
                if algorithm == "exposure":
                    model = ExposureAgent.train(env, **args)
                else:
                    training["ppo"] = ppo_settings() | dict(policy_kwargs={"net_arch": [32, 32]})
                    model = train_ppo(env, **args, **training["ppo"])
                    training["steps_run"] = model.num_timesteps
                model.save(checkpoint)
            training["fit_and_save_s"] = perf_counter() - started
            training["checkpoint_sha256"] = sha256(checkpoint.read_bytes()).hexdigest()
            write_json(destination / "training.json", training)
        if sha256(checkpoint.read_bytes()).hexdigest() != training["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash differs from the training record")
        policy = (ExposureAgent.load(checkpoint) if algorithm == "exposure"
                  else ppo_policy(MaskablePPO.load(checkpoint, device="cpu")))
        report = evaluate(declaration, policy, agent_description=description, training=training,
                          seed=SEED, baselines=("greedy", "planner"))
        export_showcase(report, destination)
        if replay:
            saved = json.loads((checkpoint.parent / "showcase.json").read_text())
            if saved["declaration_sha256"] != report["declaration_sha256"]:
                raise ValueError("Declaration fingerprint differs on replay")
            for controller, rows in report["runs"].items():
                if list(map(untimed, rows)) != list(map(untimed, saved["runs"][controller])):
                    raise ValueError(f"Replay differs for {name}/{algorithm}/{controller}")
        controls = {k: list(map(untimed, report["runs"][k])) for k in ("greedy", "planner")}
        if reference is not None and reference != controls:
            raise ValueError("Reference trials differ between the two trained agents")
        reference = controls
        print(name, algorithm, report["summaries"]["participant"]["completion_rate"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "replay"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--design", choices=DESIGNS)
    args = parser.parse_args()
    if args.mode == "replay" and args.output.resolve() == ROOT:
        parser.error("Choose a separate replay output directory")
    for name in ([args.design] if args.design else DESIGNS):
        run(name, args.output, args.mode == "replay")
