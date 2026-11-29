# ZooLake class-weighting validation experiments

The 27 runs use the shared capture-grouped fold map and seeds 464–466. DeepNet compares three loss weights with and without D4 augmentation on the full training fold. EfficientNetV2-S fits a linear head on frozen ImageNet features at the 25% training budget. All comparisons use the same 2,690 single-view validation images.

| Model and training setting | Macro-F1 | Minority macro-F1 |
| --- | ---: | ---: |
| DeepNet, averaged weights and D4 | 0.422 ± 0.018 | 0.122 ± 0.039 |
| DeepNet, inverse-frequency weights, without D4 | 0.382 ± 0.077 | 0.143 ± 0.015 |
| EfficientNetV2-S, uniform weights | 0.612 ± 0.010 | 0.156 ± 0.039 |
| EfficientNetV2-S, averaged weights | 0.666 ± 0.007 | 0.329 ± 0.039 |

The [grouped results](summary_grouped.csv) report mean and sample standard deviation. The [per-seed results](summary_by_seed.csv) and [paired deltas](paired_deltas.json) give the individual measurements. The [class support table](class_support.csv) identifies the nine minority classes and the counts in each fold. Each model directory contains the per-class scores, best validation epoch, epoch history and selected weights from every run.

The [progress report](../../deliverable/progress_report.pdf) describes the training protocol, results and limitations. The historical locked test remains documented with the [original grouped study](../final-study/README.md).

## Reproduce

Run from the `zoolake-grouped` directory. The recorded CPU runs used Python 3.12.14, PyTorch 2.15.0+cpu and torchvision 0.29.2+cpu. Install the [base dependencies](../../requirements.txt) and the corresponding [PyTorch CPU wheels](https://download.pytorch.org/whl/cpu/).

Use the [original Eawag archive](../../ZOOLAKE_DATASET_NOTES.md). Set `DATA_ROOT` to the extraction directory that contains `data/`. The manifest check covers all labels, image memberships and nested training subsets.

```bash
python -m zoolake audit --data-root "$DATA_ROOT" --out artifacts/imbalance/audit
python -m zoolake split --audit artifacts/imbalance/audit/audit.json \
  --fold-map ../folds.csv --out artifacts/imbalance/split
python scripts/run_imbalance.py --model deepnet --data-root "$DATA_ROOT" \
  --split artifacts/imbalance/split/splits.json --output artifacts/imbalance/deepnet
python scripts/run_imbalance.py --model efficientnet-v2-s --data-root "$DATA_ROOT" \
  --split artifacts/imbalance/split/splits.json --output artifacts/imbalance/efficientnet-v2-s
python scripts/summarize_imbalance.py --results-dir artifacts/imbalance \
  --figure artifacts/imbalance/class-weight-experiments.png
```

The EfficientNetV2-S checkpoints contain the trained head tensors. The runner obtains the frozen feature weights from `torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1`, whose download SHA-256 is `dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74`.
