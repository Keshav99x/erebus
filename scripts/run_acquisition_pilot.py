"""One reproducible shared-seed acquisition comparison; run from the workspace.

This is a small pilot, not a final held-out-test or significance study.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from erebus.runtime import ROOT, path, sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/acquisition/pilot-seed42")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-budget", type=int, default=256)
    parser.add_argument("--total-budget", type=int, default=512)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.total_budget <= args.seed_budget:
        parser.error("Total budget must exceed the shared seed budget.")
    output = path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    manifest = path("data/processed/underwater_v1/manifest.jsonl")
    protocol = {"status": "running", "acquisition_seed": args.seed, "shared_seed_budget": args.seed_budget,
                "total_budget": args.total_budget, "methods": ["random", "uncertainty", "uncertainty-diversity"],
                "dataset_manifest_sha256": sha256(manifest), "config_sha256": sha256(path("configs/baseline.yaml")),
                "config": "configs/baseline.yaml", "device": args.device, "test_evaluated": False,
                "replicates": 1, "pilot_only": True, "completed_phases": []}
    write_json(output / "protocol.json", protocol)
    def run(label, command):
        print("Starting " + label, flush=True)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        with (output / "logs" / (label + ".log")).open("w") as logfile:
            result = subprocess.run([sys.executable, "-m", "erebus", *map(str, command)], cwd=ROOT, env=env,
                                    stdout=logfile, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{label} failed (exit {result.returncode}); see {output / 'logs' / (label + '.log')}")
        protocol["completed_phases"].append(label)
        write_json(output / "protocol.json", protocol)
    def train(label, selection):
        destination = output / ("train-" + label)
        run("train-" + label, ["train", "--selection", selection, "--output", destination, "--device", args.device])
        return destination / "yolo/weights/best.pt"
    def evaluate(label, checkpoint):
        destination = output / ("eval-" + label)
        run("eval-" + label, ["evaluate", "--model", checkpoint, "--output", destination, "--device", args.device])
        return json.loads((destination / "metrics.json").read_text())
    results = {}
    try:
        seed_selection = output / "seed.json"
        run("seed-selection", ["select", "--method", "random", "--budget", args.seed_budget, "--seed", args.seed, "--output", seed_selection])
        checkpoint = train("seed", seed_selection)
        results["seed"] = evaluate("seed", checkpoint)
        scores = output / "scores.json"
        run("score-pool", ["score-pool", "--model", checkpoint, "--output", scores, "--device", args.device])
        for method in protocol["methods"]:
            selection = output / (method + ".json")
            run("select-" + method, ["select", "--method", method, "--budget", args.total_budget, "--seed", args.seed,
                                     "--scores", scores, "--output", selection])
            checkpoint = train(method, selection)
            results[method] = evaluate(method, checkpoint)
            write_json(output / "comparison.json", results)
        protocol["status"] = "complete"
        with (output / "comparison.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=["method", "budget", "precision", "recall", "map50", "map50_95"])
            writer.writeheader()
            for method, result in results.items():
                metrics = result["metrics"]
                writer.writerow({"method": method, "budget": args.seed_budget if method == "seed" else args.total_budget,
                                 "precision": metrics["metrics/precision(B)"], "recall": metrics["metrics/recall(B)"],
                                 "map50": metrics["metrics/mAP50(B)"], "map50_95": metrics["metrics/mAP50-95(B)"]})
    except Exception as exc:
        protocol.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(output / "protocol.json", protocol)
    print(json.dumps({"output": str(output), "status": protocol["status"]}), flush=True)


if __name__ == "__main__":
    main()
