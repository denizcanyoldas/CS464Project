# ZooLake completion experiments

Run from `zoolake-grouped` using Python 3.12 and the packages in [requirements-cnn.txt](../../requirements-cnn.txt). Extract the [verified archive](../../ZOOLAKE_DATASET_NOTES.md) under `../data/zoolake` so it contains `data/`. The large provider pickle can be skipped. Use a fresh local output directory when reproducing a published run.

## Files

[Run scores](validation.csv) · [Precision, recall, F1 and support by class](per_class.csv) · [Settings, epoch histories and confusion matrices](runs/) · [Split identity](split_identity.json)

The validation tables include the archived 25% and 100% B0 replication and completed local runs. A missing row indicates an unavailable measurement. Weighted F1 uses the class support in the evaluated fold. The [96 px Grad-CAM examples](gradcam96/gradcam.png) explain four distinct minority-class errors for the 10% plain B0 run (seed 464). Each column of overlays uses its own normalization. The [case records](gradcam96/gradcam_cases.json) include the checkpoint hash, confidence and original feature grid. Source images by Kyathanahally et al. (2021), Eawag, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), resized with overlays.

## Validation protocol

Use the shared three-minute folds. The portable SHA-256 for labels, decoded images, split membership and all nested subsets is `686731c225aaa96ee13bcbeaf29035a3eee08541a2d15e59ee450d840e0e83fc`. The nine minority labels come from the full training fold. Each checkpoint is selected by single-view validation macro-F1. All new comparisons below use 2,690 validation images.

| Experiment | Controls and changes |
| --- | --- |
| B0 replication | Complete the [25% and 100% grid](../efficientnet-replication/README.md) with 10% and 50%, seeds 464–466, plain and D4 training, single and D4 inference. Keep 96 px, six epochs, batch 64, AdamW at 0.001 and inverse weights. The new runs use CPU and the archived ones use Metal. |
| Matched transfer | Fine-tune **all layers** of both ImageNet B0 and V2-S on the same 1,256 rows, seed 464, 96 px, no augmentation. Compare inverse weights to the average of uniform and inverse, holding optimizer, epochs, batches and single-view inference fixed. Use the replication B0 control once. The older [V2-S pilot](../imbalance/README.md) used a frozen backbone. |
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
python scripts/run_final_study.py transfer average inverse resolution \
  --study configs/completion.toml --out artifacts/completion
python scripts/extend_scratch.py
python scripts/extend_deepnet.py
python scripts/collect_completion.py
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
```

[Minority errors](minority_errors.csv) count missed examples by true label and false positives by predicted label, with ties in the most frequent confusion resolved alphabetically. They use the [archived full-budget validation predictions](../deniz-common/README.md), including the separate single-view B0 model. The morphology plot uses those same classical runs. Numbers in parentheses are validation support.

![Minority F1 before and after adding morphology](morphology.png)
