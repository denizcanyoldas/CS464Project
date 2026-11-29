"""Aggregate the 27 paired ZooLake validation runs and recreate the report figure."""

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results/imbalance")
    parser.add_argument("--figure", type=Path, default=PROJECT_ROOT / "report/progress_figures/class-weight-experiments.png")
    args = parser.parse_args()
    work = args.results_dir
    expected = {
        (model, seed, aug, weights)
        for model, aug_options in (("deepnet", (False, True)), ("efficientnet-v2-s", (False,)))
        for seed in (464, 465, 466) for aug in aug_options for weights in ("uniform", "average", "inverse")
    }
    metrics = ("macro_f1", "minority_macro_f1", "weighted_f1", "accuracy", "minority_precision", "minority_recall")
    support_path = work / "class_support.csv"
    if not support_path.is_file():
        support_path = work / "deepnet/class_support.csv"
    with support_path.open(encoding="utf-8", newline="") as stream:
        support = list(csv.DictReader(stream))
    tail = {r["label"] for r in support if r["minority"] == "True"}
    rows = []
    for dirs in ("deepnet", "efficientnet-v2-s"):
        for path in (work / dirs).glob("*.json"):
            run = json.loads(path.read_text(encoding="utf-8"))
            v = run["validation"]
            assert path.with_suffix(".pt").stat().st_size > 100_000
            assert len(v["per_class"]) == 35 and sum(i["support"] for i in v["per_class"].values()) == 2690
            assert run["validation_rows"] == 2690 and run["train_rows"] == (12556 if dirs == "deepnet" else 3139)
            assert len(run["history"]) == run["max_epochs"]
            assert max(item["macro_f1"] for item in run["history"]) == v["macro_f1"]
            for metric, check in (
                ("macro_f1", statistics.mean(p["f1"] for p in v["per_class"].values())),
                ("minority_macro_f1", statistics.mean(v["per_class"][c]["f1"] for c in tail)),
                ("weighted_f1", sum(p["f1"] * p["support"] for p in v["per_class"].values()) / 2690),
                ("accuracy", np.trace(v["confusion_counts"]) / 2690),
            ):
                assert math.isclose(v[metric], check, rel_tol=1e-10)
            rows.append({
                "model": run["model"], "seed": run["seed"], "d4_training": run["d4_training"],
                "class_weights": run["class_weights"], "epoch": v["epoch"],
                **{m: v[m] for m in metrics[:4]},
                **{f"minority_{metric}": statistics.mean(v["per_class"][c][metric] for c in tail)
                   for metric in ("precision", "recall")},
            })
    seen = {(r["model"], r["seed"], r["d4_training"], r["class_weights"]) for r in rows}
    assert len(seen) == len(rows) and seen == expected, f"Missing conditions: {sorted(expected - seen)}"
    rows.sort(key=lambda r: (r["model"], r["d4_training"], r["class_weights"], r["seed"]))
    with (work / "summary_by_seed.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    schemes = ("uniform", "average", "inverse")
    groups = defaultdict(dict)
    for row in rows:
        groups[row["model"], row["d4_training"], row["class_weights"]][row["seed"]] = row

    summaries = []
    for (model, aug, scheme), group in groups.items():
        summaries.append({
            "model": model, "d4_training": aug, "class_weights": scheme,
            **{f"{m}_{func}": statistic(row[m] for row in group.values())
               for m in metrics for func, statistic in (("mean", statistics.mean), ("sd", statistics.stdev))},
        })
    with (work / "summary_grouped.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    def series(model, aug, scheme, metric):
        return np.array([groups[model, aug, scheme][seed][metric] for seed in (464, 465, 466)])

    paired = []
    for model, augmentations in (("deepnet", (False, True)), ("efficientnet-v2-s", (False,))):
        for aug in augmentations:
            for scheme in ("average", "inverse"):
                paired.append({
                    "model": model, "contrast": f"{scheme} minus uniform, D4={aug}",
                    **{metric: (series(model, aug, scheme, metric) - series(model, aug, "uniform", metric)).tolist()
                       for metric in metrics},
                })
    for scheme in schemes:
        paired.append({
            "model": "deepnet", "contrast": f"D4 minus no augmentation, weights={scheme}",
            **{metric: (series("deepnet", True, scheme, metric) - series("deepnet", False, scheme, metric)).tolist()
               for metric in metrics},
        })
    (work / "paired_deltas.json").write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.35), sharey=True)
    colors = ("#26687A", "#AB481F", "#566675")
    xs = np.arange(3)
    families = (("deepnet", False, "DeepNet, no D4"),
                ("deepnet", True, "DeepNet, D4"),
                ("efficientnet-v2-s", False, "EfficientNetV2-S, no D4"))
    for index, (model, aug, label) in enumerate(families):
        for axis, metric in zip(axes, metrics[:2]):
            data = [series(model, aug, scheme, metric) for scheme in schemes]
            offset = (index - 1) * 0.2
            axis.errorbar(xs + offset, [np.mean(s) for s in data],
                          yerr=[np.std(s, ddof=1) for s in data], fmt="o", capsize=3,
                          color=colors[index], label=label)
    for ax, title in zip(axes, ("All 35 classes", "Nine minority classes")):
        ax.set(title=title, xticks=xs, xticklabels=["Uniform", "Averaged", "Inverse frequency"],
               ylim=(-0.025, 0.76))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D5E2E6")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Validation macro-F1")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0.115, 1, 1))
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=210, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
