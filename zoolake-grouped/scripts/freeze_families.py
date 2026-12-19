"""Lock all full-budget candidates together, then evaluate each new family once."""
import argparse
from pathlib import Path
import sys

from export_test_results import export, split_identity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zoolake import finalize
from zoolake.__main__ import read_json, sha256


def families(runs):
    return {
        "classical": [runs / "lr-morph"],
        "deepnet": [runs / f"deepnet-{size}-{epochs}" for size, epochs in [(64, 6), (64, 12), (96, 12)]],
        "scratch": [runs / "scratch" / f"seed-464_fraction-100_augment-{aug}" for aug in ("none", "d4")],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "evaluate"))
    parser.add_argument("--runs", type=Path, default=Path("artifacts/completion"))
    parser.add_argument("--split", type=Path, default=Path("artifacts/splits/splits.json"))
    parser.add_argument("--data-root", type=Path, default=Path("../data/zoolake"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/family-study"))
    args = parser.parse_args()
    identity = split_identity(args.split, {"split_sha256": sha256(args.split)})
    original = read_json(Path("results/final-study/test/split_identity.json"))
    if identity["portable_membership_sha256"] != original["portable_membership_sha256"]:
        raise ValueError("The restored membership differs from the original holdout.")
    candidates = families(args.runs)
    # Verify every family before opening any holdout images.
    for family, runs in candidates.items():
        selection = args.out / f"{family}.json"
        verified = finalize._selection(runs, args.split, args.out.resolve())
        if selection.exists():
            if read_json(selection) != verified:
                raise ValueError(f"Changed selection for {family}.")
        elif args.phase == "evaluate":
            raise ValueError("Freeze all families before evaluation.")
        else:
            finalize.freeze(runs, args.split, selection)

    if args.phase == "evaluate":
        for family in candidates:
            selection = args.out / f"{family}.json"
            result = args.out / "test" / family
            if not result.exists():
                finalize.evaluate(selection, args.split, args.data_root, result)
            if (result / "selection.json").read_bytes() != selection.read_bytes():
                raise ValueError(f"Test results for {family} have a different selection.")
            folder = args.out / "export" / family
            if not folder.exists():
                export(result, args.split, folder)
            if read_json(folder / "test_metrics.json") != read_json(result / "metrics.json"):
                raise ValueError(f"Exported metrics for {family} differ from the evaluation.")


if __name__ == "__main__":
    main()
