"""Supplementary CS 464 experiments on the frozen ZooLake validation split."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch import nn
from torchvision import __version__ as torchvision_version
from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from zoolake.cnn import CHANNEL_MEAN, CHANNEL_STD, _tensor_view  # noqa: E402
from zoolake.images import load_canvas  # noqa: E402
from zoolake.metrics import summarize  # noqa: E402


EXPECTED_MEMBERSHIP = "686731c225aaa96ee13bcbeaf29035a3eee08541a2d15e59ee450d840e0e83fc"
WEIGHTINGS = ("uniform", "average", "inverse")


def build_deepnet(classes):
    layers = []
    for input_channels, output_channels in ((3, 16), (16, 24), (24, 32), (32, 48)):
        layers.extend((
            nn.Conv2d(input_channels, output_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.SiLU(),
        ))
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, classes),
    )


def load_inputs(rows, root, labels, side):
    images = np.empty((len(rows), side, side, 3), dtype=np.uint8)
    label_indices = {label: index for index, label in enumerate(labels)}
    targets = torch.tensor([label_indices[row["label"]] for row in rows])
    for index, row in enumerate(rows):
        images[index] = np.asarray(load_canvas(root / row["path"], side))
    return torch.from_numpy(images).permute(0, 3, 1, 2), targets


def normalise(images):
    return ((images.float() / 255 - CHANNEL_MEAN) / CHANNEL_STD).contiguous(
        memory_format=torch.channels_last,
    )


def feature_vectors(model, images):
    with torch.inference_mode():
        parts = [
            model.avgpool(model.features(normalise(batch))).flatten(1)
            for batch in images.split(64)
        ]
    return torch.cat(parts).clone()


def class_weights(targets, classes):
    counts = torch.bincount(targets, minlength=classes)
    if torch.any(counts == 0):
        raise ValueError("Every class must appear in the selected training rows.")
    inverse = len(targets) / (classes * counts.float())
    return {"uniform": torch.ones_like(inverse), "average": (1 + inverse) / 2, "inverse": inverse}


def fit(model, data, labels, minority, seed, augment, scheme, epochs, feature_only):
    train_images, train_targets, val_images, val_targets = data
    weights = class_weights(train_targets, len(labels))[scheme]
    score_args = (labels, [labels[index] for index in val_targets], minority)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    sampler = torch.Generator().manual_seed(seed)
    views = torch.Generator().manual_seed(seed + 10000)
    best_score, best_state, history = None, None, []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_targets), generator=sampler)
        transforms = torch.randint(8, (len(train_targets),), generator=views)
        total_loss = 0.0
        for batch in permutation.split(128):
            inputs = train_images[batch]
            if augment:
                transform_ids = transforms[batch]
                for view in range(1, 8):
                    where = torch.where(transform_ids == view)[0]
                    inputs[where] = _tensor_view(inputs[where], view)
            if not feature_only:
                inputs = normalise(inputs)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), train_targets[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            predictions = torch.cat([
                model(batch if feature_only else normalise(batch)).softmax(dim=1)
                for batch in val_images.split(128)
            ]).numpy()
        score = summarize(score_args[0], score_args[1], {"single": predictions}, score_args[2])["single"]
        score["weighted_f1"] = sum(
            item["f1"] * item["support"] for item in score["per_class"].values()
        ) / len(val_targets)
        history.append({
            "epoch": epoch, "mean_batch_loss": total_loss / len(train_targets),
            **{metric: score[metric] for metric in ("macro_f1", "minority_macro_f1", "weighted_f1", "accuracy")},
        })
        if best_score is None or score["macro_f1"] > best_score["macro_f1"]:
            best_score = {**score, "epoch": epoch}
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        print(f"{seed} {scheme} d4={augment} epoch={epoch} macro={score['macro_f1']:.4f}", flush=True)
    return best_score, best_state, history, weights.tolist(), time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("deepnet", "efficientnet-v2-s"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[464, 465, 466])
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    membership = {
        "labels": split["labels"],
        "rows": sorted((row["path"], row["label"], row["split"], row["sha256"])
                       for row in split["records"]),
        "subsets": {seed: {fraction: sorted(paths) for fraction, paths in fractions.items()}
                    for seed, fractions in split["subsets"].items()},
    }
    canonical = json.dumps(membership, sort_keys=True, separators=(",", ":")).encode()
    membership_digest = sha256(canonical).hexdigest()
    if membership_digest != EXPECTED_MEMBERSHIP:
        raise ValueError(f"The restored fold membership does not match: {membership_digest}")
    labels = split["labels"]
    counts = split["partition_class_counts"]["train"]
    cutoff = sorted(counts.values())[(len(labels) + 3) // 4 - 1]
    minority = [label for label in labels if counts[label] <= cutoff]
    train = [row for row in split["records"] if row["split"] == "train"]
    validation = [row for row in split["records"] if row["split"] == "validation"]
    assert (len(train), len(validation), len(labels), len(minority)) == (12556, 2690, 35, 9)

    feature_only = args.model == "efficientnet-v2-s"
    side, epochs = (96, 30) if feature_only else (64, 6)
    with TemporaryDirectory(dir=args.output) as temporary:
        support_path = Path(temporary) / "class_support.csv"
        with support_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["label", "train", "validation", "test", "minority"])
            for label in labels:
                writer.writerow([label, *(split["partition_class_counts"][fold][label]
                                          for fold in ("train", "validation", "test")), label in minority])
        support_path.replace(args.output / support_path.name)
    train_images, train_targets = load_inputs(train, args.data_root, labels, side)
    val_images, val_targets = load_inputs(validation, args.data_root, labels, side)
    print(f"Loaded {len(train)} training and {len(validation)} validation canvases at {side}px.", flush=True)

    subsets = {}
    if feature_only:
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1
        backbone = efficientnet_v2_s(weights=weights).eval().to(memory_format=torch.channels_last)
        backbone.requires_grad_(False)
        backbone_parameters = sum(parameter.numel() for parameter in backbone.features.parameters())
        index_by_path = {row["path"]: index for index, row in enumerate(train)}
        for seed in args.seeds:
            subsets[seed] = [index_by_path[path] for path in split["subsets"][str(seed)]["25"]]
        unique_indices = sorted(set().union(*subsets.values()))
        positions = {index: position for position, index in enumerate(unique_indices)}
        train_features = feature_vectors(backbone, train_images[unique_indices])
        val_images = feature_vectors(backbone, val_images)
        print(f"Extracted {len(unique_indices)} training and {len(validation)} validation embeddings.", flush=True)

    for seed in args.seeds:
        if feature_only:
            indices = subsets[seed]
            data = train_features[[positions[index] for index in indices]], train_targets[indices], val_images, val_targets
        else:
            data = train_images, train_targets, val_images, val_targets
        for aug in ((False,) if feature_only else (False, True)):
            for scheme in WEIGHTINGS:
                run_name = f"{args.model}-{seed}-{'d4' if aug else 'none'}-{scheme}"
                report_path = args.output / f"{run_name}.json"
                checkpoint_path = args.output / f"{run_name}.pt"
                if report_path.exists() and checkpoint_path.is_file():
                    continue
                torch.manual_seed(seed)
                if feature_only:
                    model = nn.Linear(train_features.shape[1], len(labels))
                else:
                    model = build_deepnet(len(labels)).to(memory_format=torch.channels_last)
                score, state, history, loss_weights, seconds = fit(
                    model, data, labels, minority, seed, aug, scheme, epochs, feature_only,
                )
                payload = {
                    "model": args.model, "seed": seed, "d4_training": aug,
                    "class_weights": scheme, "loss_weights_by_label": dict(zip(labels, loss_weights)),
                    "train_rows": len(data[1]), "validation_rows": len(val_targets),
                    "input_side": side, "max_epochs": epochs, "batch_size": 128,
                    "trainable_parameters": sum(p.numel() for p in model.parameters()),
                    "frozen_feature_parameters": backbone_parameters if feature_only else 0,
                    "membership_sha256": membership_digest,
                    "torch_version": torch.__version__, "torchvision_version": torchvision_version,
                    "elapsed_seconds": seconds, "validation": score, "history": history,
                }
                with TemporaryDirectory(dir=args.output) as temporary:
                    directory = Path(temporary)
                    checkpoint = directory / checkpoint_path.name
                    report = directory / report_path.name
                    torch.save(state, checkpoint)
                    report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    checkpoint.replace(checkpoint_path)
                    report.replace(report_path)


if __name__ == "__main__":
    main()
