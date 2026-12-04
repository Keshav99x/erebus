"""Post-selection diagnostics only; never used to acquire candidate images."""
from pathlib import Path
from collections import Counter
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from erebus.runtime import ROOT, sha256, write_json
from erebus.data import NAMES


def main():
    manifest = ROOT / "data/processed/underwater_v1/manifest.jsonl"
    records = {r["id"]: r for r in map(json.loads, manifest.read_text().splitlines())}
    result = {"purpose": "Post-selection diagnostics using ground truth after all selections were frozen",
              "used_for_selection": False, "manifest_sha256": sha256(manifest), "pilots": {}}
    for directory in sorted((ROOT / "artifacts/acquisition").glob("pilot-seed*")):
        protocol = json.loads((directory / "protocol.json").read_text())
        if protocol["status"] != "complete":
            raise ValueError(f"Complete the experiment before label analysis: {directory}")
        scores = json.loads((directory / "scores.json").read_text())
        pilot = {"candidate_count": len(scores["scores"]),
                 "no_detection_score_ties": sum(r["uncertainty"] == 1 for r in scores["scores"].values()),
                 "methods": {}}
        for method in protocol["methods"]:
            selection_file = directory / f"{method}.json"
            selection = json.loads(selection_file.read_text())
            acquired = sorted(set(selection["selected_ids"]) - set(selection["labeled_seed_ids"]))
            rows = [records[i] for i in acquired]
            assert all(r["split"] == "train" for r in rows)
            objects = Counter(NAMES[c] for r in rows for c, _ in r["labels"])
            pilot["methods"][method] = {"acquired_images": len(rows), "empty_images": sum(not r["labels"] for r in rows),
                "distinct_groups": len({r["group"] for r in rows}),
                "source_images": dict(Counter(r["source"] for r in rows)),
                "objects_by_class": {name: objects[name] for name in NAMES},
                "selection_sha256": sha256(selection_file)}
        result["pilots"][directory.name] = pilot
    write_json(ROOT / "artifacts/reports/selection-composition.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
