# ZooLake completion experiments

Run from `zoolake-grouped` using Python 3.12 and the packages in [requirements-cnn.txt](../../requirements-cnn.txt). Extract the [verified archive](../../ZOOLAKE_DATASET_NOTES.md) under `../data/zoolake` so it contains `data/`. The large provider pickle can be skipped. Use a fresh local output directory when reproducing a published run.

## Frozen evaluations

[Selections published before scoring](https://github.com/denizcanyoldas/CS464Project/commit/8bd5f34) · [Holdout table and model digests](holdout.csv)

| Model | View | Macro-F1 | Minority F1 | Weighted F1 | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| [LR with morphology](test/classical/) | Single | 0.6336 | 0.2481 | 0.8320 | 82.16% |
| [Scratch CNN v2](test/scratch/) | Single | 0.6361 | 0.3832 | 0.7944 | 78.78% |
| [DeepNet](test/deepnet/) | Single | 0.6245 | 0.3357 | 0.8075 | 80.86% |
| [EfficientNet-B0, historical](../final-study/test/) | D4 TTA | 0.7800 | 0.5779 | 0.9037 | 90.00% |

All four rows use the same 2,691 images. The B0 row reuses the original evaluation. The other three checkpoints are included in [runs](runs/) for local inference. For example, from `zoolake-grouped`, run `python -m zoolake.predict --run results/completion/runs/deepnet-64-12 --image /path/to/roi.jpeg`. Only load joblib models from a trusted checkout.

## Files

[Run scores](validation.csv) · [Precision, recall, F1 and support by class](per_class.csv) · [Settings, epoch histories and confusion matrices](runs/) · [Split identity](split_identity.json)

The validation tables cover 29 new fits and 12 archived B0 fits, for 73 scores across the available inference views. Weighted F1 uses the class support in the evaluated fold. The [96 px Grad-CAM examples](gradcam96/gradcam.png) explain four distinct minority-class errors for the 10% plain B0 run (seed 464). Each column of overlays uses its own normalization. The [case records](gradcam96/gradcam_cases.json) include the checkpoint hash, confidence and original feature grid. Source images by Kyathanahally et al. (2021), Eawag, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), resized with overlays.

The [128 px Grad-CAM examples](gradcam/gradcam.png) follow the same rule on the larger B0 canvas. Its [activation grids](gradcam/gradcam_cases.json) are 4 × 4, compared with 3 × 3 at 96 px. Cases are selected separately for each model by error count and filename.

### EfficientNet-B0 learning curves

The [four-budget comparison](b0_summary.csv) includes 24 fits and 48 validation scores. Each marker averages the same three seeds. Error bars indicate sample standard deviation on the fixed split. The 10% and 50% runs used a CPU, while the archived 25% and 100% runs used Metal.

![B0 learning curves for single and D4 inference](learning_curves.png)

### Matched validation runs

All rows use seed 464 and one inference view. The two transfer networks use 10% of the training set and no augmentation. DeepNet uses the full fold and D4. The 64 px control is a new six-epoch fit with the same PyTorch version as the longer run.

| Model | Side | Epochs | Loss weights | Macro-F1 | Minority F1 | Weighted F1 | Accuracy |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| B0 | 96 | 6 | Inverse | 0.3619 | 0.0778 | 0.4784 | 0.4807 |
| B0 | 96 | 6 | Average | 0.4479 | 0.0993 | 0.7071 | 0.7119 |
| V2-S | 96 | 6 | Inverse | 0.4323 | 0.0469 | 0.5874 | 0.5944 |
| V2-S | 96 | 6 | Average | 0.5408 | 0.1048 | 0.7792 | 0.7799 |
| B0 | 128 | 6 | Inverse | 0.4073 | 0.1054 | 0.5803 | 0.5651 |
| DeepNet | 64 | 6 | Average | 0.4144 | 0.1226 | 0.6372 | 0.6409 |
| DeepNet | 64 | 12 | Average | 0.5881 | 0.2752 | 0.7920 | 0.7892 |
| DeepNet | 96 | 12 | Average | 0.5878 | 0.2411 | 0.7965 | 0.7967 |

### Extended schedules

The [eight paired Scratch CNN v2 comparisons](scratch_comparison.csv) show both caps, selected epochs and scores. Six of eight single-view macro-F1 scores rose. The archived 50-epoch fits used CUDA and the fresh 60-epoch fits used CPU. The pairs were selected because the first fits exhausted their schedules.

At 10% with D4 training and seed 464, B0 scored 0.4283 after six epochs and 0.4605 with the twelve-epoch schedule (best epoch 10). Minority macro-F1 went from 0.1868 to 0.1313. These are single-view validation results.

## Validation protocol

Use the shared three-minute folds. The portable SHA-256 for labels, decoded images, split membership and all nested subsets is `686731c225aaa96ee13bcbeaf29035a3eee08541a2d15e59ee450d840e0e83fc`. The nine minority labels come from the full training fold. Each checkpoint is selected by single-view validation macro-F1. All new comparisons below use 2,690 validation images.

| Experiment | Controls and changes |
| --- | --- |
| B0 replication | Complete the [25% and 100% grid](../efficientnet-replication/README.md) with 10% and 50%, seeds 464–466, plain and D4 training, single and D4 inference. Keep 96 px, six epochs, batch 64, AdamW at 0.001 and inverse weights. The new runs use CPU and the archived ones use Metal. |
| Matched transfer | Fine-tune **all layers** of both ImageNet B0 and V2-S on the same 1,256 rows, seed 464, 96 px, no augmentation. Compare inverse weights to the average of uniform and inverse, holding optimizer, epochs, batches and single-view inference fixed. Use the replication B0 control once. The older [V2-S pilot](../imbalance/README.md) used a frozen backbone. |
| Longer D4 training | Compare 6 vs 12 B0 epochs with D4 augmentation at 10%, seed 464 and single-view validation. |
| B0 resolution | Repeat the single-view 10% B0 control at 128 px, keeping the other training settings fixed. |
| Scratch v2 | Refit the eight [capped runs](../../artifacts/scratch-v2-final/experiment_summary.csv) with a 60-epoch cosine schedule, patience six and minimum gain 0.0001. The archived weights and optimizer states are unavailable. These are fresh fits, so the cosine trajectory changes from the start. |
| DeepNet | Full training fold, seed 464, D4, averaged loss, single view. Compare 6 vs 12 epochs at 64 px, then 64 vs 96 px at 12 epochs. Refit the six-epoch control in the same environment. |

The matched transfer, resolution and DeepNet follow-ups are single-seed diagnostics. They cannot establish a consistent effect across initializations.

## Holdout protocol

Use the original full-budget, seed-464 eligibility rule. Freeze all new selections before evaluating the 2,691 test images. Keep one model and one inference view per row below. Within a row use the highest validation macro-F1, breaking ties by single view and then run name. Keep the full set of candidates and their hashes in each selection file.

| Family | Eligible runs |
| --- | --- |
| Classical | Refit LR with morphology, the winner of the [six full-fold validation fits](../deniz-common/scores.csv), at 128 px with single-view inference. |
| Scratch v2 | The two full-training seed-464 refits above, with and without D4 training, each scored with both inference views. |
| DeepNet | The three matched DeepNet runs above. |
| Transfer | Reuse the [existing frozen B0 evaluation](../final-study/selection.json). The 10% matched transfer and resolution runs are validation-only. |

The test fold was already scored for B0. The additional scores are a follow-up on that same holdout. Do not use them for configuration changes or claim an independent second test set.

## Commands

```bash
python -m zoolake audit
python -m zoolake split --fold-map ../folds.csv
python -m zoolake train --model lr-morph --threads 1 --out artifacts/completion/lr-morph
python scripts/run_final_study.py transfer average inverse resolution long \
  --study configs/completion.toml --out artifacts/completion
python scripts/extend_scratch.py
python scripts/extend_deepnet.py
python scripts/collect_completion.py
python scripts/compare_scratch.py
python scripts/minority_errors.py
python report/validation_gradcam.py --minority-only \
  --run artifacts/completion/transfer-efficientnet-b0-f10-none-s464 \
  --split artifacts/splits/splits.json --data-root ../data/zoolake \
  --out results/completion/gradcam96
python report/validation_gradcam.py --minority-only \
  --run artifacts/completion/resolution-efficientnet-b0-f10-none-s464 \
  --split artifacts/splits/splits.json --data-root ../data/zoolake \
  --out results/completion/gradcam
python -m unittest discover -s tests -v
python scripts/freeze_families.py freeze
python scripts/freeze_families.py evaluate
python scripts/collect_holdout.py
```

[Minority errors](minority_errors.csv) count missed examples by true label and false positives by predicted label, with ties in the most frequent confusion resolved alphabetically. They use the [archived full-budget validation predictions](../deniz-common/README.md), including the separate single-view B0 model. The morphology plot uses those same classical runs. Numbers in parentheses are validation support.

![Minority F1 before and after adding morphology](morphology.png)
