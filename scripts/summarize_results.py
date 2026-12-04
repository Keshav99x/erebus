"""Export measured validation results and a small comparison figure."""
from pathlib import Path
import csv
import json
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from erebus.runtime import ROOT, write_json, setup_runtime


def main():
    setup_runtime()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    baseline = ROOT / "artifacts/evaluation/baseline-n-val/metrics.json"
    if baseline.exists():
        result = json.loads(baseline.read_text())
        rows.append({"run": "full-data-pilot", "seed": 42, "method": "full-data", "budget": 9691,
                     **result["metrics"], "trash_recall": result["per_class"]["trash"]["recall"],
                     "plant_recall": result["per_class"]["plant"]["recall"]})
    for directory in sorted((ROOT / "artifacts/acquisition").glob("pilot-seed*")):
        protocol = json.loads((directory / "protocol.json").read_text())
        if protocol["status"] != "complete":
            raise RuntimeError(f"Pilot incomplete: {directory}")
        results = json.loads((directory / "comparison.json").read_text())
        for method, result in results.items():
            rows.append({"run": directory.name, "seed": protocol["acquisition_seed"], "method": method,
                         "budget": protocol["shared_seed_budget"] if method == "seed" else protocol["total_budget"],
                         **result["metrics"], "trash_recall": result["per_class"]["trash"]["recall"],
                         "plant_recall": result["per_class"]["plant"]["recall"]})
    output = ROOT / "artifacts/reports"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "validation-results.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader(); writer.writerows(rows)
    methods = ["seed", "random", "uncertainty", "uncertainty-diversity"]
    summary = {"test_evaluated": False, "pilot_only": True, "rows": rows, "by_method": {}}
    for method in methods:
        selected = [r for r in rows if r["method"] == method]
        if not selected:
            continue
        entry = {"sampling_replicates": len(selected), "budget": selected[0]["budget"], "metrics": {}}
        for metric in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "trash_recall", "plant_recall"):
            values = [r[metric] for r in selected]
            entry["metrics"][metric] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values) if len(values)>1 else None,
                                         "values": values}
        summary["by_method"][method] = entry
    write_json(output / "pilot-summary.json", summary)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    for ax, metric, title in zip(axes, ("metrics/mAP50-95(B)", "trash_recall"), ("Validation mAP@50–95", "Validation trash recall")):
        available = [m for m in methods if m in summary["by_method"]]
        means = [summary["by_method"][m]["metrics"][metric]["mean"] for m in available]
        errors = [summary["by_method"][m]["metrics"][metric]["sample_std"] or 0 for m in available]
        labels = [m.replace("uncertainty-diversity", "Uncertainty\n+ diversity").replace("uncertainty", "Uncertainty").replace("random", "Random").replace("seed", "Seed only") + f"\n({summary['by_method'][m]['budget']} images)" for m in available]
        ax.bar(range(len(available)), means, yerr=errors, capsize=4, color=["#94a3b8", "#2563eb", "#0891b2", "#7c3aed"][:len(available)])
        ax.set_xticks(range(len(available)), labels, fontsize=8)
        ax.set_ylim(0, max(0.15, max([v+e for v,e in zip(means,errors)],default=0)*1.25))
        ax.set_title(title);ax.grid(axis="y", alpha=0.2);ax.set_axisbelow(True)
    fig.suptitle("Erebus acquisition pilot — validation only; bars show mean ± sampling SD", fontsize=11)
    fig.savefig(output / "acquisition-pilot.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"output": str(output), "runs": len(rows), "by_method": summary["by_method"]}, indent=2))


if __name__ == "__main__":
    main()
