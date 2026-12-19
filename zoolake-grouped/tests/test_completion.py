"""Completion protocol checks that require neither a download nor holdout data."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np

from zoolake.metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


class CompletionTests(unittest.TestCase):
    def test_weighted_f1_gives_each_example_equal_support(self):
        probabilities = np.array([[1, 0]] * 4)
        score = summarize(["a", "b"], list("aaab"), {"single": probabilities}, ["b"])["single"]
        self.assertAlmostEqual(score["weighted_f1"], (6 / 7) * .75)
        self.assertAlmostEqual(score["macro_f1"], 3 / 7)
        self.assertEqual(score["minority_macro_f1"], 0)

    def test_misses_and_false_alarms_have_opposite_directions(self):
        from minority_errors import errors
        counts = np.array([[1, 0, 2], [3, 7, 1], [0, 1, 3]])
        record = errors(["a", "b", "c"], counts, 0)
        self.assertEqual((record["missed_as"], record["false_alarm_from"]), ("c", "b"))
        self.assertEqual((record["support"], record["fp"], record["fn"]), (3, 3, 2))
        self.assertAlmostEqual(record["f1"], 2 / 7)

    def test_transfer_grid(self):
        from run_final_study import stage_runs, read_toml
        plan = read_toml(ROOT / "configs/completion.toml")
        defaults = read_toml(ROOT / "configs/default.toml")["training"]
        runs = [config for name, stage in plan.items()
                for _, config in stage_runs(name, stage, defaults, None)]
        grid = [(r["seed"], r["fraction"], r["augment"]) for r in runs if r["tta"]]
        self.assertCountEqual(grid, [(s, f, a) for s in (464, 465, 466)
                                    for f in (10, 50) for a in ("none", "d4")])
        matched = [r for r in runs if r["seed"] == 464 and r["fraction"] == 10
                   and r["augment"] == "none" and r["image_side"] == 96]
        self.assertCountEqual([(r["model"], r["class_weight"]) for r in matched],
                              [(m, w) for m in ("efficientnet-b0", "efficientnet-v2-s")
                               for w in ("balanced", "average")])
        for run in matched:
            self.assertEqual({k: v for k, v in run.items() if k not in ("class_weight", "model", "tta")},
                             {k: v for k, v in matched[0].items() if k not in ("class_weight", "model", "tta")})

    def test_d4_schedule_changes_only_the_cap_before_single_view_scoring(self):
        from run_final_study import read_toml, stage_runs
        plan = read_toml(ROOT / "configs/completion.toml")
        regular = next(cfg for _, cfg in stage_runs("transfer", plan["transfer"], {}, None)
                       if cfg["fraction"] == 10 and cfg["seed"] == 464 and cfg["augment"] == "d4")
        [(name, long)] = stage_runs("long", plan["long"], {}, None)
        self.assertEqual(long, dict(regular, epochs=12, tta=False))

    def test_holdout_exports_match_frozen_runs(self):
        import csv
        from collect_completion import read_json, scores, sha256
        results = ROOT / "results/completion"
        with (results / "holdout.csv").open() as source:
            summary = {row["family"]: row for row in csv.DictReader(source)}
        self.assertEqual(set(summary), {"classical", "scratch", "deepnet", "transfer"})
        for family, row in summary.items():
            if family == "transfer":
                test = ROOT / "results/final-study/test"
                lock = read_json(test.parent / "selection.json")
            else:
                test = results / "test" / family
                lock = read_json(results / "selections" / (family + ".json"))
                chosen = lock["chosen"]
                folder = results / "runs" / Path(chosen["run"]).name
                self.assertEqual(sha256(folder / chosen["model_file"]), chosen["model_sha256"])
                self.assertEqual(sha256(folder / "metrics.json"), chosen["metrics_sha256"])
            self.assertEqual(lock["chosen"]["model_sha256"], row["model_sha256"])
            metrics = read_json(test / "test_metrics.json")
            self.assertEqual(metrics["partition"], "test")
            self.assertEqual(metrics["n_eval"], 2691)
            self.assertEqual(set(metrics["views"]), {row["view"]})
            for metric, value in scores(metrics, row["view"]).items():
                self.assertAlmostEqual(value, float(row[metric]), places=10)

    @unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
    def test_capped_scratch_conditions(self):
        from extend_scratch import capped_runs
        selected = capped_runs(ROOT / "artifacts/scratch-v2-final/experiment_summary.csv", 50)
        self.assertEqual(len(selected), 8)
        self.assertCountEqual([r for r in selected if r[2] == "d4"],
                              [(464, 100, "d4"), (465, 100, "d4")])

    @unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
    def test_loss_weights_and_deepnet(self):
        import torch
        from zoolake.cnn import build_model, loss_weights
        labels = ["a", "b"]
        rows = [{"label": c} for c in "aaab"]
        actual = loss_weights(rows, labels, "cpu", "average")
        torch.testing.assert_close(actual, torch.tensor([5 / 6, 1.5]))
        self.assertIsNone(loss_weights(rows, labels, "cpu", "none"))
        self.assertEqual(sum(p.numel() for p in build_model("deepnet", 35).parameters()), 64259)

    @unittest.skipUnless(find_spec("torchvision"), "torchvision is optional")
    def test_v2_fine_tunes_the_backbone(self):
        from zoolake.cnn import build_model
        net = build_model("efficientnet-v2-s", 35)
        self.assertEqual(net.classifier[1].out_features, 35)
        self.assertTrue(all(p.requires_grad for p in net.features.parameters()))
