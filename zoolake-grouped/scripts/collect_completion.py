"""Collect auditable completion results without fitting or running inference."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from itertools import product
from pathlib import Path
import shutil
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from export_test_results import split_identity
from run_final_study import complete, read_toml, stage_runs
from zoolake.__main__ import partitions, read_json, read_split, sha256


METRICS = ("macro_f1", "minority_macro_f1", "weighted_f1", "accuracy")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scores(metrics, view):
    result = metrics["views"][view]
    labels = metrics["labels"]
    counts = np.array(result["confusion_counts"])
    support = counts.sum(axis=1)
    if support.sum() != metrics["n_eval"] or np.any(support <= 0):
        raise ValueError("Invalid evaluation counts.")
    f1 = 2 * counts.diagonal() / (support + counts.sum(axis=0))
    rare = np.isin(labels, metrics["minority_labels_from_full_training"])
    calculated = dict(macro_f1=f1.mean(), minority_macro_f1=f1[rare].mean(),
                      weighted_f1=np.average(f1, weights=support), accuracy=counts.trace()/counts.sum())
    for key, value in calculated.items():
        if key in result and not np.isclose(value, result[key], atol=1e-10, rtol=0):
            raise ValueError(f"Inconsistent {view} {key}")
    return calculated


def curves(rows, out):
    grid = defaultdict(dict)
    for row in rows:
        if row["run"].startswith("transfer-"):
            key = row["fraction"], row["augment"], row["view"]
            if row["seed"] in grid[key]:
                raise ValueError("Duplicate replication seed.")
            grid[key][row["seed"]] = row
    summary = []
    for (fraction, aug, view), seeds in sorted(grid.items()):
        if set(seeds) != {464, 465, 466}:
            raise ValueError("Each replication condition needs three distinct seeds.")
        entry = dict(fraction=fraction, augment=aug, view=view)
        for metric in METRICS:
            values = [float(row[metric]) for row in seeds.values()]
            entry[metric + "_mean"] = mean(values)
            entry[metric + "_sd"] = stdev(values)
        summary.append(entry)
    if len(summary) != 16:
        raise ValueError("Incomplete replication grid.")
    write_csv(out / "b0_summary.csv", summary)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharex=True)
    for ax, metric, title in zip(axes, METRICS, ("Macro-F1", "Minority macro-F1")):
        for aug, view in product(("none", "d4"), ("single", "d4")):
            rows = [r for r in summary if (r["augment"], r["view"]) == (aug, view)]
            ax.errorbar([r["fraction"] for r in rows], [r[metric + "_mean"] for r in rows],
                        yerr=[r[metric + "_sd"] for r in rows], capsize=3,
                        color="#006572" if aug == "none" else "#c65a21",
                        fmt="o-" if view == "single" else "s--",
                        label=f"{'Plain' if aug == 'none' else 'D4'} training · "
                              f"{'one view' if view == 'single' else 'TTA'}")
        ax.set(title=title, xlabel="Training budget (%)", xticks=[10, 25, 50, 100])
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle("EfficientNet-B0 · validation mean and sample SD across three seeds")
    fig.tight_layout(rect=(0, .12, 1, .97))
    fig.savefig(out / "learning_curves.png", dpi=180)
    plt.close(fig)


def collect(runs, split, out, partial=False):
    manifest, digest = read_split(split)
    identity = split_identity(split, {"split_sha256": digest})
    archive = Path("results/efficientnet-replication")
    old = read_json(archive / "split_identity.json")
    if identity["portable_membership_sha256"] != old["portable_membership_sha256"]:
        raise ValueError("Different split membership or nested training subsets.")
    out.mkdir(exist_ok=True, parents=True)
    (out / "split_identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    defaults = read_toml(Path("configs/default.toml"))["training"]
    paths = [(p, True) for p in sorted((archive / "runs").glob("transfer-*"))]
    for stage, plan in read_toml(Path("configs/completion.toml")).items():
        for name, cfg in stage_runs(stage, plan, defaults, None):
            if complete(runs / name, cfg, digest):
                paths.append((runs / name, False))
            elif not partial:
                raise ValueError(f"Missing {name}")
    paths.extend((p, False) for p in sorted(runs.glob("deepnet-*")))
    paths.extend((p, False) for p in sorted((runs / "scratch").glob("seed-*")))
    paths.append((runs / "lr-morph", False))
    if not partial and len(paths) != 41:
        raise ValueError("Expected 12 archived and 29 new fits.")
    summary, details = [], []
    for path, archived in paths:
        meta = read_json(path / "run.json")
        cfg = meta["config"]
        metrics = read_json(path / "metrics.json")
        log = read_json(path / "training_log.json") if (path / "training_log.json").exists() else {}
        labels, train, val, rare = partitions(manifest, cfg)
        if (meta["split_sha256"] != (old["manifest_sha256"] if archived else digest)
                or metrics["partition"] != "validation" or metrics["labels"] != labels
                or metrics["selected_training_counts"] != Counter(r["label"] for r in train)
                or sorted(metrics["minority_labels_from_full_training"]) != rare
                or metrics["n_eval"] != len(val)):
            raise ValueError(f"Mismatched validation inputs for {path}")
        if not archived:
            complete(path, cfg, digest)
            dest = out / "runs" / path.name
            dest.mkdir(parents=True, exist_ok=True)
            for name in ["run.json", "metrics.json", "training_log.json"]:
                if (path / name).exists():
                    shutil.copyfile(path / name, dest / name)
        for view, result in metrics["views"].items():
            row = {k: cfg[k] for k in ("model", "fraction", "seed", "augment", "class_weight", "image_side")}
            summary.append(dict(run=path.name, **row, view=view, best_epoch=log.get("best_epoch"),
                                epochs=len(log.get("epochs", [])), device=log.get("device", "cpu"),
                                **scores(metrics, view)))
            for label in labels:
                details.append(dict(run=path.name, view=view, label=label, minority=label in rare,
                                    **result["per_class"][label]))
    write_csv(out / "validation.csv", summary)
    write_csv(out / "per_class.csv", details)
    if not partial:
        curves(summary, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("artifacts/splits/splits.json"))
    parser.add_argument("--runs", type=Path, default=Path("artifacts/completion"))
    parser.add_argument("--out", type=Path, default=Path("results/completion"))
    parser.add_argument("--partial", action="store_true", help="Inspect available runs without plotting a grid")
    args = parser.parse_args()
    collect(args.runs, args.split, args.out, args.partial)
