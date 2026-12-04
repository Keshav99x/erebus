from types import SimpleNamespace
import hashlib
import json
import pytest
from erebus.model import resolved_dataset
from erebus.selection import training_pool


def test_nontraining_selection_is_rejected_before_training(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "dataset.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames: [rov, fish, other_sea_life, plant, trash]\n")
    manifest = dataset / "manifest.jsonl"
    manifest.write_text(json.dumps({"id": "held-out", "split": "test", "image": "images/test/held-out.jpg"}) + "\n")
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"split": "train", "dataset_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "selected_ids": ["held-out"]}))
    with pytest.raises(ValueError, match="non-training"):
        resolved_dataset(dataset / "dataset.yaml", tmp_path, selection)


def test_label_free_pool_rejects_tampering_and_labels(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("unread annotations\n")
    pool = tmp_path / "pool.jsonl"
    pool.write_text(json.dumps({"id": "a", "image": "a.jpg", "group": "video", "image_sha256": "abc", "split": "train", "labels": []}) + "\n")
    audit = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
             "pool_index_sha256": hashlib.sha256(pool.read_bytes()).hexdigest(), "splits": {"train": {"images": 1}}}
    (tmp_path / "audit.json").write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="label-free"):
        training_pool(tmp_path)
    pool.write_text("tampered\n")
    with pytest.raises(ValueError, match="pool index"):
        training_pool(tmp_path)
