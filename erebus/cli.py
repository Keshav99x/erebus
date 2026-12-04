"""Run with python -m erebus from the project root."""
import argparse
import json
import sys
from .runtime import path, write_json, environment, setup_runtime


def parser():
    p = argparse.ArgumentParser(prog="erebus", description="Reproducible local underwater detection workflows")
    commands = p.add_subparsers(dest="command", required=True)
    d = commands.add_parser("doctor", help="Check package versions and actual CUDA computation")
    d.add_argument("--output", default="artifacts/environment.json")
    d.add_argument("--require-cuda", action="store_true")
    infer = commands.add_parser("infer", help="Stream local image/video predictions to a fresh directory")
    infer.add_argument("--model", default="UnSwarm/best.pt")
    infer.add_argument("--source", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument("--device", default="auto")
    infer.add_argument("--imgsz", type=int, default=640)
    infer.add_argument("--conf", type=float, default=0.4)
    infer.add_argument("--max-frames", type=int, default=0, help="0 means all frames")
    infer.add_argument("--save-media", action="store_true", help="Save annotated frames as JPEGs")
    prep = commands.add_parser("prepare-data", help="Rebuild from preserved sources with grouped splits and clipped boxes")
    prep.add_argument("--output", default="data/processed/underwater_v1")
    prep.add_argument("--seed", type=int, default=20261204)
    prep.add_argument("--copy-images", action="store_true", help="Copy image bytes instead of creating relative symlinks")
    prep.add_argument("--dry-run", action="store_true")
    audit = commands.add_parser("audit-data", help="Check all prepared labels, groups, image and label hashes")
    audit.add_argument("--dataset", default="data/processed/underwater_v1")
    audit.add_argument("--output")
    train = commands.add_parser("train", help="Train from a local COCO pretrained checkpoint using a YAML experiment")
    train.add_argument("--config", default="configs/baseline.yaml")
    train.add_argument("--output", required=True)
    train.add_argument("--device")
    train.add_argument("--epochs", type=int)
    train.add_argument("--batch", type=int)
    train.add_argument("--selection", help="Train-only selection JSON; never changes validation or test")
    evaluate = commands.add_parser("evaluate", help="Evaluate validation, or explicitly unlock final held-out test")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--data", default="data/processed/underwater_v1/dataset.yaml")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--imgsz", type=int, default=320)
    evaluate.add_argument("--batch", type=int, default=16)
    evaluate.add_argument("--split", choices=("val", "test"), default="val")
    evaluate.add_argument("--final-test", action="store_true")
    evaluate.add_argument("--historical", action="store_true", help="Explicitly mark evaluation of a checkpoint without matching training provenance")
    select = commands.add_parser("select", help="Select a training-only labeling budget, with hidden ground truth")
    select.add_argument("--dataset", default="data/processed/underwater_v1")
    select.add_argument("--method", choices=("random", "uncertainty", "uncertainty-diversity"), default="random")
    select.add_argument("--budget", type=int, required=True)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--scores", help="Training-only prediction score JSON produced by score-pool")
    select.add_argument("--output", required=True)
    score = commands.add_parser("score-pool", help="Predict training images only; no candidate labels read")
    score.add_argument("--dataset", default="data/processed/underwater_v1")
    score.add_argument("--model", required=True)
    score.add_argument("--device", default="auto")
    score.add_argument("--imgsz", type=int, default=320)
    score.add_argument("--output", required=True)
    coop = commands.add_parser("cooperative-replay", help="Validation-only three-agent 2D engineering replay")
    coop.add_argument("--config", default="configs/cooperative_replay.yaml")
    coop.add_argument("--output", required=True)
    coop.add_argument("--device", default="auto")
    coop.add_argument("--scenes", type=int, help="Override distinct validation scene count")
    coop.add_argument("--cache", help="Reuse an integrity-checked completed run's observations.json")
    budget = commands.add_parser("cooperative-budget", help="Compare byte-limited sharing using frozen validation observations")
    budget.add_argument("--config", default="configs/cooperative_budget.yaml")
    budget.add_argument("--cache", default="artifacts/cooperative/replay-v1-verified/observations.json")
    budget.add_argument("--output", required=True)
    channel = commands.add_parser("cooperative-channel", help="Stress frozen budget packets with synthetic loss/delay/deadlines")
    channel.add_argument("--config", default="configs/cooperative_channel.yaml")
    channel.add_argument("--budget-run", default="artifacts/cooperative/budget-v1")
    channel.add_argument("--output", required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "doctor":
            setup_runtime()
            result = environment(check_cuda=True)
            write_json(path(args.output), result)
            print(json.dumps(result, indent=2))
            return 2 if args.require_cuda and not result["cuda_compute_verified"] else 0
        if args.command == "prepare-data":
            from .data import prepare
            result = prepare(args)
        elif args.command == "audit-data":
            from .data import audit
            result = audit(args)
        elif args.command in {"infer", "train", "evaluate"}:
            from . import model
            result = getattr(model, args.command)(args)
        elif args.command == "cooperative-replay":
            from .cooperative.runner import run
            result = run(args)
        elif args.command == "cooperative-budget":
            from .cooperative.budget_runner import run
            result = run(args)
        elif args.command == "cooperative-channel":
            from .cooperative.channel_runner import run
            result = run(args)
        else:
            from . import selection
            result = selection.score_pool(args) if args.command == "score-pool" else selection.select(args)
        print(json.dumps(result, indent=2, default=str))
        return 0
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as exc:
        print(f"erebus: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
