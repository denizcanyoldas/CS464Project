"""Refit only the v2 conditions that exhausted the 50-epoch schedule."""
import argparse
import csv
from pathlib import Path
import tomllib

from run_scratch_v2 import PROJECT_ROOT, load_split, run_one
from run_final_study import complete


def capped_runs(summary, cap):
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    runs = [(int(row["Seed"]), int(row["Fraction"]), row["Augmentation"])
            for row in rows if int(row["EpochsCompleted"]) == cap and row["StoppedEarly"] == "False"]
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("Expected distinct capped runs in the archived v2 summary.")
    return sorted(runs, key=lambda item: (item[0], -item[1], item[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("artifacts/splits/splits.json"))
    parser.add_argument("--data-root", type=Path, default=Path("../data/zoolake"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/completion/scratch"))
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, choices=[464, 465, 466], default=[464, 465, 466])
    args = parser.parse_args()
    with (PROJECT_ROOT / "configs/scratch_v2_final.toml").open("rb") as source:
        config = tomllib.load(source)
    summary = PROJECT_ROOT / config["experiment"]["output_root"] / "experiment_summary.csv"
    runs = capped_runs(summary, config["training"]["epochs"])
    config["training"].update(epochs=60, threads=1, device=args.device)
    manifest, digest = load_split(args.split)
    for seed, fraction, aug in runs:
        if seed not in args.seeds:
            continue
        target = args.out / f"seed-{seed}_fraction-{fraction}_augment-{aug}"
        settings = dict(config["training"], seed=seed, fraction=fraction, augment=aug)
        if not complete(target, settings, digest):
            run_one(config, manifest, digest, args.data_root.resolve(), args.out, seed, fraction, aug)


if __name__ == "__main__":
    main()
