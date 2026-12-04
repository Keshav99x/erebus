"""Create a new clipped, group-disjoint dataset without changing source data."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import random
import re
import shutil
import yaml
from PIL import Image
from .runtime import ROOT, path, sha256, write_json

NAMES = ["rov", "fish", "other_sea_life", "plant", "trash"]
TRASHCAN = {"rov": 0, "plant": 3, "animal_fish": 1, **{n: 2 for n in ("animal_starfish", "animal_shells", "animal_crab", "animal_eel", "animal_etc")}}
ROBOFLOW = {0: 1, 1: 2, 3: 4}
SPLITS = ("train", "val", "test")


def clip_coco_box(box, width, height):
    """Clip COCO xywh to the image; return normalized YOLO box, or None."""
    if width <= 0 or height <= 0 or len(box) != 4 or not all(math.isfinite(x) for x in box):
        raise ValueError("Invalid image dimensions or non-finite box.")
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return None
    left, top = max(0.0, x), max(0.0, y)
    right, bottom = min(float(width), x + w), min(float(height), y + h)
    if right <= left or bottom <= top:
        return None
    return [(left + right) / (2 * width), (top + bottom) / (2 * height), (right - left) / width, (bottom - top) / height]


def source_group(source, stem):
    if source == "trashcan":
        match = re.match(r"(vid_\d+)_frame\d+", stem)
        if not match:
            raise ValueError(f"Unrecognized TrashCAN video filename: {stem}")
        return "trashcan:" + match.group(1)
    return "roboflow:" + stem.split(".rf.")[0]


def label_text(labels):
    return "".join(str(int(c)) + " " + " ".join(f"{v:.8f}" for v in box) + "\n" for c, box in labels)


def read_sources(workspace):
    samples, changes, excluded = [], Counter(), []
    inputs = []
    base = workspace / "UnSwarm/dataset/instance_version"
    for split in ("train", "val"):
        annotation_path = base / f"instances_{split}_trashcan.json"
        inputs.append({"path": str(annotation_path.relative_to(workspace)), "sha256": sha256(annotation_path)})
        coco = json.loads(annotation_path.read_text())
        categories = {c["id"]: c["name"] for c in coco["categories"]}
        anns = defaultdict(list)
        for ann in coco["annotations"]:
            anns[ann["image_id"]].append(ann)
        for image in coco["images"]:
            source = base / split / image["file_name"]
            if not source.is_file():
                raise FileNotFoundError(source)
            with Image.open(source) as handle:
                width, height = handle.size
                handle.verify()
            if (width, height) != (image["width"], image["height"]):
                raise ValueError(f"COCO dimensions differ from image: {source}")
            labels = []
            for ann in anns[image["id"]]:
                name = categories[ann["category_id"]]
                if name.startswith("trash_"):
                    cls = 4
                elif name in TRASHCAN:
                    cls = TRASHCAN[name]
                else:
                    raise ValueError(f"Unknown COCO class: {name}")
                box = clip_coco_box(ann["bbox"], width, height)
                if box is None:
                    changes["trashcan_degenerate_or_outside_boxes_removed"] += 1
                    continue
                x, y, w, h = ann["bbox"]
                original = [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
                if any(abs(a - b) > 1e-10 for a, b in zip(box, original)):
                    changes["trashcan_boxes_clipped"] += 1
                labels.append((cls, box))
            samples.append({"id": "trashcan_" + source.stem, "source": "trashcan", "original_split": split,
                            "source_image": str(source.relative_to(workspace)), "original_group": source_group("trashcan", source.stem),
                            "width": width, "height": height, "labels": labels, "image_sha256": sha256(source), "locked_test": False})
    base = workspace / "UnSwarm/Underwater Trash.v9i.yolov8"
    for split in ("train", "valid", "test"):
        for source in sorted((base / split / "images").glob("*.jpg")):
            label_file = base / split / "labels" / (source.stem + ".txt")
            if not label_file.is_file():
                raise FileNotFoundError(label_file)
            with Image.open(source) as handle:
                width, height = handle.size
                handle.verify()
            raw, invalid = [], None
            for line in label_file.read_text().splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Invalid YOLO row in {label_file}")
                values = list(map(float, fields))
                cls, x, y, w, h = values
                if not all(math.isfinite(v) for v in values) or cls != int(cls):
                    raise ValueError(f"Invalid YOLO values in {label_file}")
                if int(cls) == 2:
                    invalid = "undefined_source_class_2"
                    changes["undefined_class_2_annotations_excluded"] += 1
                elif int(cls) not in ROBOFLOW:
                    raise ValueError(f"Unknown Roboflow class {cls}")
                raw.append((int(cls), x, y, w, h))
            if invalid:
                excluded.append({"image": str(source.relative_to(workspace)), "original_split": split, "reason": invalid, "source_label_sha256": sha256(label_file)})
                continue
            labels = []
            for cls, x, y, w, h in raw:
                box = clip_coco_box([(x - w / 2) * width, (y - h / 2) * height, w * width, h * height], width, height)
                if box is None:
                    changes["roboflow_degenerate_or_outside_boxes_removed"] += 1
                    continue
                if any(abs(a - b) > 1e-8 for a, b in zip(box, (x, y, w, h))):
                    changes["roboflow_boxes_clipped"] += 1
                labels.append((ROBOFLOW[cls], box))
            samples.append({"id": "roboflow_" + source.stem, "source": "roboflow", "original_split": split,
                            "source_image": str(source.relative_to(workspace)), "original_group": source_group("roboflow", source.stem),
                            "width": width, "height": height, "labels": labels, "image_sha256": sha256(source),
                            "source_label_sha256": sha256(label_file), "locked_test": split == "test"})
    return samples, dict(changes), excluded, inputs


def merged_groups(samples):
    """Union video/source groups if an image hash also links them."""
    parent = {s["original_group"]: s["original_group"] for s in samples}
    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group
    by_hash = {}
    for s in samples:
        group = s["original_group"]
        other = by_hash.setdefault(s["image_sha256"], group)
        a, b = find(group), find(other)
        if a != b:
            parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for sample in samples:
        sample["group"] = find(sample["original_group"])
        groups[sample["group"]].append(sample)
    return groups


def assign_splits(samples, seed=20261204, ratios=(0.7, 0.15, 0.15)):
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError("Three positive split ratios must sum to 1.")
    groups = merged_groups(samples)
    vectors = {}
    for group, rows in groups.items():
        vec = [0] * 7  # five object classes and image counts for two source domains
        for row in rows:
            vec[5 + (row["source"] == "roboflow")] += 1
            for cls, _ in row["labels"]:
                vec[cls] += 1
        vectors[group] = vec
    totals = [sum(vec[i] for vec in vectors.values()) for i in range(7)]
    targets = [[max(1.0, total * ratio) for total in totals] for ratio in ratios]
    counts = [[0] * 7 for _ in SPLITS]
    assigned = {}
    for group, rows in groups.items():
        if any(s["locked_test"] for s in rows):
            assigned[group] = 2
            counts[2] = [a + b for a, b in zip(counts[2], vectors[group])]
    order = sorted(set(groups) - assigned.keys())
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: sum(vectors[g][i] / max(totals[i], 1) for i in range(5)), reverse=True)
    for group in order:
        vec = vectors[group]
        costs = []
        for j in range(3):
            costs.append(sum(((counts[j][i] + vec[i] - targets[j][i]) ** 2 - (counts[j][i] - targets[j][i]) ** 2) / targets[j][i] for i in range(7)))
        choice = min(range(3), key=lambda j: costs[j])
        assigned[group] = choice
        counts[choice] = [a + b for a, b in zip(counts[choice], vec)]
    for sample in samples:
        sample["split"] = SPLITS[assigned[sample["group"]]]
    return samples


def audit_records(records):
    groups, hashes = defaultdict(set), defaultdict(set)
    summary = {s: {"images": 0, "groups": set(), "annotations": Counter(), "sources": Counter(), "empty_labels": 0} for s in SPLITS}
    seen = set()
    for record in records:
        if record["id"] in seen:
            raise ValueError(f"Duplicate sample ID: {record['id']}")
        seen.add(record["id"])
        split = record["split"]
        groups[record["group"]].add(split)
        hashes[record["image_sha256"]].add(split)
        stat = summary[split]
        stat["images"] += 1
        stat["groups"].add(record["group"])
        stat["sources"][record["source"]] += 1
        stat["empty_labels"] += not record["labels"]
        if record.get("locked_test") and split != "test":
            raise ValueError("Official source test sample moved out of test.")
        for cls, box in record["labels"]:
            if cls not in range(5) or len(box) != 4 or not all(math.isfinite(v) for v in box):
                raise ValueError("Invalid class or box.")
            x, y, w, h = box
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("Out-of-range normalized box.")
            if min(x-w/2, y-h/2) < -1e-7 or max(x+w/2, y+h/2) > 1+1e-7:
                raise ValueError("Box extends outside image.")
            stat["annotations"][NAMES[cls]] += 1
    if any(len(v) > 1 for v in groups.values()) or any(len(v) > 1 for v in hashes.values()):
        raise ValueError("Cross-split group or exact-image leakage detected.")
    for stat in summary.values():
        stat["groups"] = len(stat["groups"])
        stat["annotations"] = dict(stat["annotations"])
        stat["sources"] = dict(stat["sources"])
    return {"splits": summary, "cross_split_group_overlap": 0, "cross_split_exact_image_overlap": 0, "samples": len(records)}


def prepare(args):
    output = path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a dataset: {output}")
    samples, changes, excluded, inputs = read_sources(ROOT)
    samples = assign_splits(samples, args.seed)
    audit = audit_records(samples)
    for split, stats in audit["splits"].items():
        if set(stats["annotations"]) != set(NAMES):
            raise ValueError(f"Split {split} lacks class coverage: {stats['annotations']}")
    if getattr(args, "dry_run", False):
        audit.update(changes=changes, excluded_images=len(excluded), dry_run=True)
        return audit
    output.mkdir(parents=True)
    for split in SPLITS:
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    for sample in sorted(samples, key=lambda s: s["id"]):
        source = ROOT / sample["source_image"]
        image = output / "images" / sample["split"] / (sample["id"] + source.suffix.lower())
        label = output / "labels" / sample["split"] / (sample["id"] + ".txt")
        if args.copy_images:
            shutil.copyfile(source, image)
        else:
            image.symlink_to(Path(__import__('os').path.relpath(source, image.parent)))
        text = label_text(sample["labels"])
        label.write_text(text)
        sample.update(image=str(image.relative_to(output)), label=str(label.relative_to(output)), label_sha256=hashlib.sha256(text.encode()).hexdigest())
    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(s, sort_keys=True) + "\n" for s in sorted(samples, key=lambda s: s["id"])))
    # Selection code consumes this label-free index, never the annotation manifest.
    pool_keys = ("id", "image", "group", "image_sha256", "split")
    (output / "pool.jsonl").write_text("".join(json.dumps({k: s[k] for k in pool_keys}, sort_keys=True) + "\n" for s in sorted(samples, key=lambda s: s["id"])))
    config = {"path": ".", "train": "images/train", "val": "images/val", "test": "images/test", "nc": 5, "names": NAMES}
    (output / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    audit.update(seed=args.seed, requested_ratios=[0.7, 0.15, 0.15], changes=changes, excluded_images=len(excluded),
                 excluded_by_original_split=dict(Counter(r["original_split"] for r in excluded)),
                 undefined_class_policy="Exclude entire images containing source class 2; preserve source annotations for review, avoiding unlabeled objects.",
                 retained_original_roboflow_test_preserved=True, source_annotations=inputs, manifest_sha256=sha256(manifest),
                 pool_index_sha256=sha256(output / "pool.jsonl"),
                 historical_underwater_checkpoints_not_unbiased_for_new_split=True)
    write_json(output / "audit.json", audit)
    write_json(output / "excluded.json", excluded)
    return audit


def audit(args):
    root = path(args.dataset)
    records = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    result = audit_records(records)
    for record in records:
        image, label = root / record["image"], root / record["label"]
        if not image.is_file() or not label.is_file():
            raise ValueError(f"Missing materialized sample: {record['id']}")
        if sha256(image) != record["image_sha256"] or sha256(label) != record["label_sha256"]:
            raise ValueError(f"Materialized file hash changed: {record['id']}")
        if label.read_text() != label_text(record["labels"]):
            raise ValueError(f"Label content differs from manifest: {record['id']}")
    result["materialized_hashes_verified"] = True
    if args.output:
        write_json(path(args.output), result)
    return result
