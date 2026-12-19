"""Reproduce the DeepNet control and isolate schedule and resolution changes."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from run_imbalance import EXPECTED_MEMBERSHIP, build_deepnet, fit, load_inputs
from export_test_results import split_identity
from zoolake.__main__ import partitions, read_split, sha256, validate_files, versions


def run(split, root, output):
    manifest, digest = read_split(split)
    if split_identity(split, {"split_sha256": digest})["portable_membership_sha256"] != EXPECTED_MEMBERSHIP:
        raise ValueError("Restore the shared folds before training.")
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    seed = 464
    settings = dict(model="deepnet", fraction=100, seed=seed, augment="d4", class_weight="average",
                    tta=False, batch_size=128, learning_rate=0.001, weight_decay=0.0001,
                    scheduler="cosine", device="cpu", threads=1)
    labels, train, val, minority = partitions(manifest, settings)
    validate_files(root, train + val)
    for side, epochs in [(64, 6), (64, 12), (96, 12)]:
        config = dict(settings, image_side=side, epochs=epochs)
        dest = output / f"deepnet-{side}-{epochs}"
        if dest.exists():
            saved = json.loads((dest / "run.json").read_text())
            if (saved["config"] != config or saved["split_sha256"] != digest or
                    any(sha256(dest / file) != saved[key] for file, key in
                        [("checkpoint.pt", "model_sha256"), ("metrics.json", "metrics_sha256")])):
                raise ValueError(f"Inconsistent run {dest}")
            continue
        print(dest, flush=True)
        data = (*load_inputs(train, root, labels, side), *load_inputs(val, root, labels, side))
        torch.manual_seed(seed)
        model = build_deepnet(len(labels)).to(memory_format=torch.channels_last)
        score, state, history, weights, seconds = fit(
            model, data, labels, minority, seed, True, "average", epochs, False)
        with TemporaryDirectory(dir=output) as temp:
            path = Path(temp) / "run"
            path.mkdir()
            torch.save(dict(model="deepnet", labels=labels, image_side=side, weights=state,
                            batch_size=128, threads=1), path / "checkpoint.pt")
            metrics = dict(partition="validation", labels=labels, n_eval=len(val),
                           minority_labels_from_full_training=minority,
                           selected_training_counts=manifest["partition_class_counts"]["train"],
                           views={"single": score})
            log = dict(device="cpu", epochs=history, best_epoch=score["epoch"], loss_weights=weights)
            for name, obj in [("metrics", metrics), ("training_log", log)]:
                (path / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")
            run_info = dict(config=config, split_sha256=digest, model_file="checkpoint.pt",
                            model_sha256=sha256(path / "checkpoint.pt"), versions=versions(),
                            metrics_sha256=sha256(path / "metrics.json"), training_images=len(train),
                            validation_images=len(val), fit_and_predict_seconds=seconds)
            (path / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")
            path.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("artifacts/splits/splits.json"))
    parser.add_argument("--data-root", type=Path, default=Path("../data/zoolake"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/completion"))
    args = parser.parse_args()
    run(args.split, args.data_root, args.out)
