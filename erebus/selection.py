"""Label-blind training-pool selection. Confidence is a heuristic, not calibration."""
from pathlib import Path
import json
import random
import numpy as np
from .runtime import path, sha256, write_json, setup_runtime, device


def training_pool(dataset):
    root = path(dataset)
    audit = json.loads((root / "audit.json").read_text())
    if sha256(root / "manifest.jsonl") != audit["manifest_sha256"]:
        raise ValueError("Dataset manifest differs from its audit.")
    if sha256(root / "pool.jsonl") != audit["pool_index_sha256"]:
        raise ValueError("Label-free pool index differs from its audit.")
    records = [json.loads(line) for line in (root / "pool.jsonl").read_text().splitlines()]
    allowed_fields = {"id", "image", "group", "image_sha256", "split"}
    if any(set(r) != allowed_fields for r in records):
        raise ValueError("Selection input must contain only label-free pool fields.")
    train = {r["id"]: r for r in records if r["split"] == "train"}
    if len(train) != audit["splits"]["train"]["images"]:
        raise ValueError("Training pool count does not match the audit.")
    return root, train, audit["manifest_sha256"]


def choose(ids, budget, method, seed, scores=None):
    ids = sorted(ids)
    if not 0 < budget <= len(ids):
        raise ValueError("Budget must be between 1 and the available candidate count.")
    if method == "random":
        return random.Random(seed).sample(ids, budget)
    if not scores or any(i not in scores for i in ids):
        raise ValueError("Every candidate needs a label-blind model score.")
    ranked = sorted(ids, key=lambda i: (-scores[i]["uncertainty"], i))
    if method == "uncertainty":
        return ranked[:budget]
    if method != "uncertainty-diversity":
        raise ValueError("Unknown selection method.")
    # Shortlist uncertain images, then cover their normalized color features.
    # This simple low-level diversity baseline is not a learned semantic metric.
    pool = ranked[:min(len(ranked), 3 * budget)]
    features = np.asarray([scores[i]["feature"] for i in pool], dtype=np.float32)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Features must be finite vectors of a consistent dimension.")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.maximum(norms, 1e-12)
    minimum = np.full(len(pool), np.inf, dtype=np.float32)
    used = np.zeros(len(pool), dtype=bool)
    selected, index = [], 0
    for _ in range(budget):
        selected.append(pool[index]); used[index] = True
        distances = np.sum((features - features[index]) ** 2, axis=1)
        minimum = np.minimum(minimum, distances)
        minimum[used] = -1
        index = int(np.argmax(minimum))
    return selected


def select(args):
    output = path(args.output)
    if output.exists():
        raise FileExistsError(output)
    root, pool, manifest = training_pool(args.dataset)
    scored, seed_ids = None, []
    if args.scores:
        record = json.loads(path(args.scores).read_text())
        if record["dataset_manifest_sha256"] != manifest:
            raise ValueError("Scores belong to a different dataset version.")
        seed_ids = record["labeled_seed_ids"]
        if len(seed_ids) != len(set(seed_ids)) or not set(seed_ids) <= pool.keys():
            raise ValueError("Invalid seed IDs or non-training samples in score file.")
        scored = record["scores"]
        candidates = sorted(set(pool) - set(seed_ids))
        if set(scored) != set(candidates):
            raise ValueError("Scores must cover exactly the training candidates, excluding seed IDs.")
    else:
        candidates = sorted(pool)
        if args.method != "random":
            raise ValueError("Uncertainty methods require --scores from a seed-only trained checkpoint.")
    acquired = choose(candidates, args.budget - len(seed_ids), args.method, args.seed, scored)
    result = {"split": "train", "method": args.method, "seed": args.seed, "budget": args.budget,
              "dataset_manifest_sha256": manifest, "selected_ids": sorted(seed_ids + acquired),
              "labeled_seed_ids": seed_ids, "scores_sha256": sha256(path(args.scores)) if args.scores else None,
              "candidate_ground_truth_used_for_selection": False,
              "uncertainty_definition": "1 - maximum predicted detection confidence (1 for no detection)",
              "diversity_definition": "farthest-first Euclidean coverage of normalized RGB histograms within top 3x-budget uncertain candidates"}
    write_json(output, result)
    return {"output": str(output), "samples": len(result["selected_ids"]), "method": args.method}


def score_pool(args):
    import cv2
    from .model import load_model
    root, pool, manifest = training_pool(args.dataset)
    output = path(args.output)
    if output.exists():
        raise FileExistsError(output)
    provenance = path(args.model).parents[2] / "run.json"
    lineage = json.loads(provenance.read_text()) if provenance.is_file() else {}
    if lineage.get("command") != "train" or lineage.get("dataset_manifest_sha256") != manifest or not lineage.get("selection"):
        raise ValueError("Pool scoring requires a matching seed-subset training run, not a historical/full-data model.")
    seed_selection = json.loads(Path(lineage["selection"]).read_text())
    if seed_selection["dataset_manifest_sha256"] != manifest:
        raise ValueError("Seed subset uses a different manifest.")
    seed_ids = seed_selection["selected_ids"]
    if not set(seed_ids) <= pool.keys() or len(seed_ids) != len(set(seed_ids)):
        raise ValueError("Seed subset contains duplicate/non-training IDs.")
    candidates = [pool[i] for i in sorted(set(pool) - set(seed_ids))]
    setup_runtime()
    chosen = device(args.device)
    model = load_model(args.model)
    report = {"dataset_manifest_sha256": manifest, "seed_checkpoint_sha256": sha256(path(args.model)),
              "labeled_seed_ids": seed_ids, "candidate_ground_truth_used": False,
              "device": chosen, "imgsz": args.imgsz, "scores": {}}
    for start in range(0, len(candidates), 16):
        rows = candidates[start:start+16]
        filenames = [str(root / r["image"]) for r in rows]
        results = model.predict(filenames, device=chosen, imgsz=args.imgsz, conf=0.05, save=False, verbose=False)
        for record, result in zip(rows, results):
            frame = cv2.cvtColor(cv2.resize(result.orig_img, (64, 64)), cv2.COLOR_BGR2RGB)
            feature = np.concatenate([np.histogram(frame[:, :, c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(np.float32)
            feature /= max(float(np.linalg.norm(feature)), 1e-12)
            confidence = result.boxes.conf.tolist()
            report["scores"][record["id"]] = {"uncertainty": 1 - max(confidence, default=0), "feature": feature.tolist()}
        if start % 512 == 0:
            print(f"Scored {min(start+16, len(candidates))}/{len(candidates)} training candidates", flush=True)
    write_json(output, report)
    return {"output": str(output), "candidates": len(report["scores"]), "labeled_seed": len(seed_ids)}
