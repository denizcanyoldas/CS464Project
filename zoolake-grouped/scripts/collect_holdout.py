"""Verify the three new exports and include the archived transfer result once."""
import argparse
from pathlib import Path
import shutil

from collect_completion import read_json, scores, sha256, write_csv


def collect(study, out, historical):
    rows = []
    split_id = read_json(historical / "test/split_identity.json")["portable_membership_sha256"]
    for family in ("classical", "scratch", "deepnet", "transfer"):
        archived = family == "transfer"
        if archived:
            source = historical / "test"
            lock = read_json(historical / "selection.json")
        else:
            source = study / "export" / family
            selection = study / f"{family}.json"
            if selection.read_bytes() != (study / "test" / family / "selection.json").read_bytes():
                raise ValueError(f"Unexpected selection for {family}")
            lock = read_json(selection)
            frozen = read_json(study / "test" / family / "frozen_run.json")
            if frozen["model_sha256"] != lock["chosen"]["model_sha256"]:
                raise ValueError("Test weights differ from the selection.")
            if read_json(source / "test_metrics.json") != read_json(study / "test" / family / "metrics.json"):
                raise ValueError("Export does not match the test evaluation.")
            for candidate in lock["candidates"]:
                path = out / "runs" / Path(candidate["run"]).name
                for name in ("metrics", "run", "training_log"):
                    expected = candidate[f"{name}_sha256"]
                    if expected and sha256(path / f"{name}.json") != expected:
                        raise ValueError(f"Inconsistent published {name} for {path.name}")
        identity = read_json(source / "split_identity.json")
        if identity["portable_membership_sha256"] != split_id or identity["manifest_sha256"] != lock["split_sha256"]:
            raise ValueError("Holdout manifests disagree.")
        chosen = lock["chosen"]
        view = chosen["evaluation_view"]
        result = read_json(source / "test_metrics.json")
        if (result["partition"] != "test" or result["n_eval"] != 2691 or set(result["views"]) != {view}
                or len(result["labels"]) != 35 or len(result["minority_labels_from_full_training"]) != 9):
            raise ValueError("Unexpected test inventory or inference views.")
        rows.append(dict(family=family, model=chosen["model"], view=view,
                         source="historical" if archived else "follow-up",
                         validation_macro_f1=chosen["chosen_validation_macro_f1"],
                         **scores(result, view), model_sha256=chosen["model_sha256"]))
        if not archived:
            directory = (selection.parent / chosen["run"]).resolve()
            checkpoint = directory / chosen["model_file"]
            if sha256(checkpoint) != chosen["model_sha256"]:
                raise ValueError(f"Checkpoint mismatch for {family}")
            shutil.copyfile(checkpoint, out / "runs" / directory.name / checkpoint.name)
            destination = out / "test" / family
            destination.mkdir(exist_ok=True, parents=True)
            for file in source.iterdir():
                shutil.copyfile(file, destination / file.name)
            (out / "selections").mkdir(exist_ok=True)
            shutil.copyfile(selection, out / "selections" / selection.name)
    write_csv(out / "holdout.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("artifacts/family-study"))
    parser.add_argument("--out", type=Path, default=Path("results/completion"))
    parser.add_argument("--historical", type=Path, default=Path("results/final-study"))
    args = parser.parse_args()
    collect(args.study, args.out, args.historical)
