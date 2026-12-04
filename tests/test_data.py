from copy import deepcopy
from types import SimpleNamespace
import pytest
from erebus.data import clip_coco_box, source_group, assign_splits, audit_records, label_text


def sample(identity, group, sha=None, cls=0, locked=False):
    return {"id": identity, "original_group": group, "source": "trashcan", "image_sha256": sha or identity,
            "labels": [(cls, [0.5, 0.5, 0.2, 0.2])], "locked_test": locked}


def test_clipping_keeps_visible_intersection():
    assert clip_coco_box([-10, 10, 30, 50], 100, 100) == pytest.approx([0.1, 0.35, 0.2, 0.5])
    assert clip_coco_box([90, 95, 20, 20], 100, 100) == pytest.approx([0.95, 0.975, 0.1, 0.05])
    assert clip_coco_box([120, 10, 2, 2], 100, 100) is None
    assert clip_coco_box([10, 10, -2, 5], 100, 100) is None
    with pytest.raises(ValueError):
        clip_coco_box([0, 0, float("nan"), 5], 100, 100)


def test_grouping_joins_frames_and_augmented_variants():
    assert source_group("trashcan", "vid_000054_frame0000008") == source_group("trashcan", "vid_000054_frame0000137")
    assert source_group("roboflow", "fish_jpg.rf.abc") == source_group("roboflow", "fish_jpg.rf.def")
    with pytest.raises(ValueError):
        source_group("trashcan", "unknown-format")


def test_split_is_deterministic_and_unions_duplicate_images():
    rows = [sample(f"frame{i}", f"video{i//2}", cls=i % 5) for i in range(80)]
    rows += [sample("duplicate", "other-video", sha="frame0", locked=True)]
    first = assign_splits(deepcopy(rows), seed=42)
    second = assign_splits(deepcopy(rows), seed=42)
    assert [(r["id"], r["split"]) for r in first] == [(r["id"], r["split"]) for r in second]
    assert {r["split"] for r in first if r["id"] in {"frame0", "frame1", "duplicate"}} == {"test"}
    assert audit_records(first)["cross_split_group_overlap"] == 0


def test_audit_rejects_leakage_and_invalid_geometry():
    rows = assign_splits([sample(str(i), str(i)) for i in range(30)])
    bad = deepcopy(rows)
    bad[1]["group"] = bad[0]["group"]
    bad[1]["split"] = "test" if bad[0]["split"] != "test" else "train"
    with pytest.raises(ValueError, match="leakage"):
        audit_records(bad)
    bad = deepcopy(rows)
    bad[0]["labels"] = [(0, [0.99, 0.5, 0.2, 0.2])]
    with pytest.raises(ValueError, match="outside"):
        audit_records(bad)


def test_serialized_box_rounding_is_still_valid():
    text = label_text([(4, clip_coco_box([-0.01, 0, 100.02, 100.01], 100, 100))])
    assert text == "4 0.50000000 0.50000000 1.00000000 1.00000000\n"


def test_source_rebuild_excludes_unknown_objects_instead_of_creating_false_negatives(tmp_path):
    import json
    from PIL import Image
    from erebus.data import read_sources
    instance = tmp_path / "UnSwarm/dataset/instance_version"
    for split in ("train", "val"):
        directory = instance / split
        directory.mkdir(parents=True)
        name = f"vid_000001_frame000000{1 if split == 'train' else 2}.jpg"
        Image.new("RGB", (100, 100), "blue").save(directory / name)
        (instance / f"instances_{split}_trashcan.json").write_text(json.dumps({
            "images": [{"id": 1, "file_name": name, "width": 100, "height": 100}],
            "categories": [{"id": 9, "name": "trash_bottle"}],
            "annotations": [{"image_id": 1, "category_id": 9, "bbox": [-10, 10, 40, 50]}]}))
    roboflow = tmp_path / "UnSwarm/Underwater Trash.v9i.yolov8/train"
    (roboflow / "images").mkdir(parents=True)
    (roboflow / "labels").mkdir()
    Image.new("RGB", (100, 100), "green").save(roboflow / "images/unknown.jpg")
    (roboflow / "labels/unknown.txt").write_text("2 0.5 0.5 0.1 0.1\n3 0.6 0.6 0.1 0.1\n")
    rows, changes, excluded, _ = read_sources(tmp_path)
    assert len(rows) == 2
    assert len(excluded) == 1
    assert changes["trashcan_boxes_clipped"] == 2
    assert not any("unknown" in r["id"] for r in rows)
