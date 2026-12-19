"""Compare directed validation errors for the nine least frequent training labels."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def errors(labels, matrix, index):
    row, col = matrix[index].copy(), matrix[:, index].copy()
    tp = int(row[index])
    row[index] = col[index] = 0
    fn, fp = int(row.sum()), int(col.sum())
    result = dict(support=tp + fn, tp=tp, fn=fn, fp=fp,
                  precision=tp / max(tp + fp, 1), recall=tp / (tp + fn),
                  f1=2 * tp / (2 * tp + fn + fp))
    for key, counts in (("missed_as", row), ("false_alarm_from", col)):
        result[key] = labels[counts.argmax()] if counts.any() else ""
        result[key + "_count"] = int(counts.max())
    return result


def generate(source, out):
    support = sorted(read_csv(source / "per_class_full.csv"), key=lambda item: item["label"])
    labels = [row["label"] for row in support]
    minority = sorted((row for row in support if row["minority"] == "True"),
                      key=lambda row: int(row["training"]))
    data = read_csv(source / "validation_predictions.csv")
    if len(set(r["path"] for r in data)) != 2690 or len(data) != 2690 or len(minority) != 9:
        raise ValueError("Unexpected validation inventory or minority cohort.")
    matrices = {}
    names = ("lr", "svm", "xgb")
    for name in names:
        for model in (name, name + "-morph"):
            counts = np.zeros((len(labels), len(labels)), dtype=int)
            for row in data:
                counts[labels.index(row["label"]), labels.index(row[f"{model}-100-464"])] += 1
            matrices[model] = counts
    cnn = json.loads((source / "cnn/metrics.json").read_text())
    if cnn["labels"] != labels or cnn["partition"] != "validation":
        raise ValueError("Expected a validation CNN with matching labels.")
    matrices["efficientnet-b0"] = np.array(cnn["views"]["single"]["confusion_counts"])
    rows = []
    for model, matrix in matrices.items():
        if not np.array_equal(matrix.sum(1), [int(r["validation"]) for r in support]):
            raise ValueError("Class supports do not match.")
        for record in minority:
            label = record["label"]
            scores = errors(labels, matrix, labels.index(label))
            if model in record and not np.isclose(scores["f1"], float(record[model])):
                raise ValueError(f"F1 mismatch for {model} on {label}.")
            rows.append(dict(model=model, label=label, training=record["training"], **scores))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "minority_errors.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 5.1))
    y = np.arange(len(minority))
    for name, title, ax in zip(names, ("Logistic regression", "RBF-SVM", "XGBoost"), axes):
        base, extended = [[r["f1"] for r in rows if r["model"] == model]
                          for model in (name, name + "-morph")]
        ax.hlines(y, base, extended, color="#9eabb0", lw=2)
        ax.scatter(base, y, label="104 features", s=44, color="#c65a21")
        ax.scatter(extended, y, label="135 features with morphology", s=40,
                   color="#006572", marker="D")
        ax.set(title=title, xticks=np.linspace(0, 1, 5), xlim=(-.05, 1.05), xlabel="Validation F1")
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [f"{r['label']} ({r['validation']})" for r in minority])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Morphology on the nine rarest training classes · validation counts in parentheses")
    fig.tight_layout(rect=(0, .07, 1, .96))
    fig.savefig(out / "morphology.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/deniz-common"))
    parser.add_argument("--out", type=Path, default=Path("results/completion"))
    args = parser.parse_args()
    generate(args.source, args.out)
