# CS 464 · Sample-Efficient and Rotation-Robust Plankton Classification on ZooLake

Bilkent University · CS 464 Machine Learning · Kerem Emre Bayrak, Deniz Can Yoldaş, Mehmet Mert Suci, Osman Kaan Kasap

The TA asked us to continue with ZooLake instead of the Galaxy10 DECaLS dataset in our proposal.

## Current results

[Holdout comparison](zoolake-grouped/results/completion/README.md#frozen-evaluations) · [Learning curves](zoolake-grouped/results/completion/learning_curves.png) · [Validation scores](zoolake-grouped/results/completion/validation.csv) · [Per-class metrics](zoolake-grouped/results/completion/per_class.csv) · [Minority errors](zoolake-grouped/results/completion/minority_errors.csv)

The grouped study uses 12,556 training, 2,690 validation and 2,691 holdout images. The original EfficientNet-B0 evaluation reached 0.7800 test macro-F1. The follow-up evaluated the frozen classical, scratch v2 and DeepNet checkpoints on the same holdout. See the [selection records](zoolake-grouped/results/completion/selections/) and [reproduction commands](zoolake-grouped/results/completion/README.md#commands).

## Earlier work

[Deniz's shared-fold results](zoolake-grouped/results/deniz-common/README.md) compare morphology features in LR, SVM and XGBoost and show Grad-CAM examples for a separate EfficientNet-B0 validation run. The [TA's written feedback](zoolake-grouped/references/TA_DATASET_FEEDBACK.md) explains the change of dataset.

- [Updated progress report](zoolake-grouped/deliverable/progress_report.pdf) and [LaTeX source](zoolake-grouped/report/progress_report.tex)
- [Scratch CNN v2](zoolake-grouped/artifacts/scratch-v2-final/README.md) and its 24 validation runs
- [DeepNet and EfficientNetV2-S](zoolake-grouped/results/imbalance/README.md) with class-weighting results, checkpoints and reproduction commands

| Folder | Contents |
| --- | --- |
| [`zoolake-grouped/`](zoolake-grouped/README.md) | **Main project.** Grouped split, classical models, CNNs, rotation experiments, morphology features, progress report |
| [`legacy-provider-split/`](legacy-provider-split/README.md) | First baseline on the provider split. Reference only |

## Reproduction

Use `main` as the canonical checkout. The merged team commits remain in the history of `main`. Use the [completion protocol](zoolake-grouped/results/completion/README.md) for the additional experiments, [historical holdout](zoolake-grouped/results/final-study/README.md) for the original frozen B0 score and [shared split](folds.csv) for every grouped run.

From `zoolake-grouped`, restore the published folds with `python -m zoolake split --fold-map ../folds.csv` after the data audit. Re-solving the assignment can change the folds across machines. Run `python -m unittest discover -s tests -v` for the local checks.
