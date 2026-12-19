"""Pair fresh v2 schedule runs with the corresponding capped validation runs."""
import argparse
from pathlib import Path

from collect_completion import read_json, write_csv
from extend_scratch import capped_runs


def compare(archive, runs, output):
    rows = []
    for seed, fraction, aug in capped_runs(archive / "experiment_summary.csv", 50):
        name = f"seed-{seed}_fraction-{fraction}_augment-{aug}"
        before, after = archive / name, runs / name
        baseline = read_json(before / "metrics.json")
        refit = read_json(after / "metrics.json")
        for key in ("partition", "labels", "selected_training_counts", "minority_labels_from_full_training"):
            if baseline[key] != refit[key]:
                raise ValueError(f"{key} changed for {name}")
        if baseline["partition"] != "validation":
            raise ValueError("Only validation results may be paired.")
        logs = [read_json(path / "training_log.json") for path in (before, after)]
        for view in ("single", "d4"):
            row = dict(seed=seed, fraction=fraction, augment=aug, view=view)
            for cap, log in zip((50, 60), logs):
                row[f"epochs_{cap}"] = len(log["epochs"])
                row[f"selected_{cap}"] = log["best_epoch"]
            for metric in ("macro_f1", "minority_macro_f1", "accuracy"):
                old, new = [m["views"][view][metric] for m in (baseline, refit)]
                row.update({f"{metric}_50": old, f"{metric}_60": new, f"delta_{metric}": new - old})
            rows.append(row)
    write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts/scratch-v2-final"))
    parser.add_argument("--runs", type=Path, default=Path("results/completion/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/completion/scratch_comparison.csv"))
    args = parser.parse_args()
    compare(args.archive, args.runs, args.out)
