"""Small wrappers around installed Ultralytics APIs with explicit provenance."""
from pathlib import Path
import json
import time
import yaml
from .runtime import ROOT, path, sha256, write_json, environment, device, new_run


def load_model(filename):
    from ultralytics import YOLO
    filename = path(filename)
    if not filename.is_file():
        raise FileNotFoundError(f"Model file not found: {filename}. Automatic model downloads are disabled; supply an existing checkpoint.")
    return YOLO(str(filename))


def resolved_dataset(filename, output, selection=None):
    filename = path(filename)
    config = yaml.safe_load(filename.read_text())
    if not isinstance(config, dict) or not {"train", "val", "names"} <= config.keys():
        raise ValueError("Dataset YAML must contain train, val and names.")
    # Prepared data paths are relative to their own YAML, regardless of Ultralytics settings.
    root = Path(config.get("path", "."))
    root = root if root.is_absolute() else filename.parent / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if "download" in config:
        raise ValueError("Dataset download hooks are not allowed in reproducible local runs.")
    config["path"] = str(root)
    if selection:
        selected = json.loads(path(selection).read_text())
        if selected.get("split") != "train":
            raise ValueError("Selections must contain training data only.")
        if selected["dataset_manifest_sha256"] != sha256(root / "manifest.jsonl"):
            raise ValueError("Selection belongs to a different dataset manifest.")
        records = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
        allowed = {r["id"]: r for r in records if r["split"] == "train"}
        ids = selected["selected_ids"]
        if not ids or len(ids) != len(set(ids)) or any(i not in allowed for i in ids):
            raise ValueError("Selection is empty, duplicated, or includes non-training IDs.")
        listing = output / "selected-train.txt"
        listing.write_text("".join(str(root / allowed[i]["image"]) + "\n" for i in ids))
        config["train"] = str(listing)
    result = output / "dataset.resolved.yaml"
    result.write_text(yaml.safe_dump(config, sort_keys=False))
    return result, root


def infer(args):
    source = path(args.source)
    if not source.exists():
        raise FileNotFoundError(f"Input does not exist: {source}")
    if args.max_frames < 0 or not 0 <= args.conf <= 1 or args.imgsz < 32:
        raise ValueError("Require max-frames >= 0, confidence in [0,1], and image size >= 32.")
    chosen = device(args.device)
    output = new_run(args.output)
    model = load_model(args.model)
    run = {"command": "infer", "model": str(path(args.model)), "model_sha256": sha256(path(args.model)),
           "source": str(source), "device": chosen, "imgsz": args.imgsz, "confidence": args.conf,
           "max_frames": args.max_frames, "environment": environment(), "status": "running"}
    if source.is_file():
        run["source_sha256"] = sha256(source)
    write_json(output / "run.json", run)
    generator = model.predict(source=str(source), stream=True, device=chosen, conf=args.conf,
                              imgsz=args.imgsz, save=False, verbose=False)
    count = 0
    started = time.perf_counter()
    try:
        with (output / "predictions.jsonl").open("w") as stream:
            for result in generator:
                boxes = []
                for xyxy, confidence, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
                    boxes.append({"xyxy": xyxy, "confidence": confidence, "class_id": int(cls), "class_name": model.names[int(cls)]})
                stream.write(json.dumps({"frame": count, "source": str(result.path), "shape": result.orig_shape, "detections": boxes, "speed_ms": result.speed}) + "\n")
                if args.save_media:
                    result.save(filename=str(output / f"frame-{count:06d}.jpg"))
                count += 1
                if args.max_frames and count >= args.max_frames:
                    break
        run.update(status="complete", frames=count, elapsed_seconds=time.perf_counter() - started)
    except Exception as exc:
        run.update(status="failed", error=str(exc))
        raise
    finally:
        generator.close()
        write_json(output / "run.json", run)
    return {"output": str(output), "frames": count, "device": chosen}


def train(args):
    config = yaml.safe_load(path(args.config).read_text())
    output = new_run(args.output)
    chosen = device(args.device or str(config.get("device", "auto")))
    model_file = path(config.pop("model"))
    data_file = config.pop("data")
    for key in ("project", "name", "exist_ok", "resume", "device"):
        config.pop(key, None)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch is not None:
        config["batch"] = args.batch
    dataset_file, root = resolved_dataset(data_file, output, args.selection)
    if not (root / "audit.json").exists():
        raise ValueError("Use prepare-data first; training requires an audited local dataset.")
    model = load_model(model_file)
    if len(model.names) != 80:
        raise ValueError("The baseline must start from an 80-class COCO pretrained checkpoint, not a historical underwater model that may have seen the new test split.")
    config.update(data=str(dataset_file), device=chosen, project=str(output), name="yolo", exist_ok=False)
    run = {"command": "train", "environment": environment(), "model_sha256": sha256(model_file),
           "initial_model": str(model_file), "dataset_manifest_sha256": sha256(root / "manifest.jsonl"),
           "selection": str(path(args.selection)) if args.selection else None, "parameters": config,
           "selection_sha256": sha256(path(args.selection)) if args.selection else None,
           "test_evaluated": False, "status": "running"}
    write_json(output / "run.json", run)
    try:
        model.train(**config)
        run.update(status="complete", best_checkpoint=str(output / "yolo/weights/best.pt"))
    except Exception as exc:
        run.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(output / "run.json", run)
    return {"output": str(output), "status": run["status"]}


def evaluate(args):
    if args.split == "test" and not args.final_test:
        raise ValueError("Test is held out. Use --final-test only after freezing the experiment protocol.")
    output = new_run(args.output)
    chosen = device(args.device)
    dataset_file, root = resolved_dataset(args.data, output)
    lineage_file = path(args.model).parents[2] / "run.json"
    lineage = json.loads(lineage_file.read_text()) if lineage_file.is_file() else {}
    if not args.historical and (lineage.get("command") != "train" or lineage.get("dataset_manifest_sha256") != sha256(root / "manifest.jsonl")):
        raise ValueError("Checkpoint training provenance does not match this split. Supply --historical to label a diagnostic evaluation as potentially contaminated.")
    model = load_model(args.model)
    expected_names = yaml.safe_load(dataset_file.read_text())["names"]
    expected_names = list(expected_names.values()) if isinstance(expected_names, dict) else expected_names
    if [model.names[i] for i in range(len(model.names))] != expected_names:
        raise ValueError("Checkpoint classes/order do not match this dataset's ontology.")
    result = model.val(data=str(dataset_file), split=args.split, device=chosen, imgsz=args.imgsz, conf=0.001,
                       batch=args.batch, workers=0, project=str(output), name="yolo", plots=True, verbose=False)
    report = {"model_sha256": sha256(path(args.model)), "dataset_manifest_sha256": sha256(root / "manifest.jsonl"),
              "split": args.split, "device": chosen, "environment": environment(), "metrics": result.results_dict,
              "evaluated_class_ids": result.box.ap_class_index.tolist(), "per_class_map50_95": {}, "per_class": {},
              "speed_ms": result.speed, "historical_model_may_have_seen_regrouped_data": args.historical}
    for index, cid in enumerate(result.box.ap_class_index):
        name = model.names[int(cid)]
        report["per_class_map50_95"][name] = float(result.box.ap[index])
        report["per_class"][name] = {"precision": float(result.box.p[index]), "recall": float(result.box.r[index]),
                                      "ap50": float(result.box.ap50[index]), "ap50_95": float(result.box.ap[index]),
                                      "instances": int(result.nt_per_class[int(cid)])}
    report["confusion_matrix"] = {"confidence_threshold": 0.001, "iou_threshold": 0.45,
                                  "orientation": "rows=predicted, columns=actual; final index=background",
                                  "class_names": expected_names + ["background"],
                                  "counts": result.confusion_matrix.matrix.tolist()}
    write_json(output / "metrics.json", report)
    return report
