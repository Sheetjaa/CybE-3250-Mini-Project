"""Verify independent targets, metrics and plots without model training."""

import importlib
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import torch
from torch import nn
from torch.utils.data import DataLoader

from cnn_training import fit_then_validate, run_epoch
from multimodal import collate_world_batch, demo_metadata
from process_recordings import LABEL_NAMES, get_dataloaders, label_for_keys
from training_plots import TrainingPlots


class FixedClassifier(nn.Module):
    def forward(self, images, metadata):
        return images


class TrainingTests(unittest.TestCase):
    def test_five_training_epochs_then_one_validation_without_training_a_model(self):
        import json
        events = []
        matrix = [[[1, 0], [0, 1]] for _ in LABEL_NAMES]
        metrics = dict(loss=0.5, accuracy=0.75, exact_match_accuracy=0.5, confusion_matrix=matrix)
        optimizer = object()
        plots = Mock()

        def fake_epoch(model, loader, device, opt=None, **kwargs):
            phase = "train" if opt is optimizer else "val"
            events.append(phase)
            if phase == "train":
                kwargs["progress"](1.0, metrics["loss"], metrics["accuracy"])
            return dict(metrics)

        def checkpoint(entry):
            events.append("save-before-val" if entry["val"] is None else "save-with-val")

        with tempfile.TemporaryDirectory() as directory, patch("cnn_training.run_epoch", side_effect=fake_epoch):
            output = Path(directory)
            history = fit_then_validate(object(), {"train": "training", "val": "validation"},
                                        "cpu", optimizer, 5, output, plots, checkpoint=checkpoint)
            self.assertEqual(events, ["train"] * 5 + ["save-before-val", "val", "save-with-val"])
            self.assertTrue(all(item["val"] is None for item in history[:4]))
            self.assertEqual(history[4]["val"]["loss"], 0.5)
            self.assertEqual(len(json.loads((output / "history.json").read_text())), 5)
            plots.confusion.assert_called_once_with(matrix, matrix, 5)
            validation_points = [call for call in plots.update.call_args_list if call.args[0] == "val"]
            self.assertEqual(len(validation_points), 1)
            self.assertEqual(validation_points[0].args[1], 5)

    def test_trained_checkpoint_is_saved_before_a_failing_validation(self):
        metrics = dict(loss=0.5, accuracy=0.75, confusion_matrix=[[[1, 0], [0, 1]]] * 4)
        optimizer = object()
        checkpoint = Mock()

        def fake_epoch(model, loader, device, opt=None, **kwargs):
            if opt is optimizer:
                return dict(metrics)
            raise OSError("validation input is missing")

        with tempfile.TemporaryDirectory() as directory, patch("cnn_training.run_epoch", side_effect=fake_epoch):
            with self.assertRaisesRegex(OSError, "validation input"):
                fit_then_validate(object(), {"train": None, "val": None}, "cpu", optimizer,
                                  5, Path(directory), Mock(), checkpoint=checkpoint)
        checkpoint.assert_called_once()
        self.assertEqual(checkpoint.call_args.args[0]["epoch"], 5)
        self.assertIsNone(checkpoint.call_args.args[0]["val"])

    def test_independent_keys_and_aliases(self):
        cases = [(["w"], [0, 0, 1, 0]), (["up"], [0, 0, 1, 0]),
                 (["w", "up"], [0, 0, 1, 0]), (["a", "w"], [1, 0, 1, 0]),
                 (["left", "up"], [1, 0, 1, 0]), (["right", "up"], [0, 1, 1, 0]),
                 (["left", "down"], [1, 0, 0, 1]), ([], [0, 0, 0, 0])]
        for keys, expected in cases:
            with self.subTest(keys=keys):
                self.assertEqual(label_for_keys(keys), expected)
        self.assertIsNone(label_for_keys(["space"]))

    def test_multilabel_metrics_are_sample_weighted(self):
        model = FixedClassifier()
        logits = torch.tensor([[2., -2., 2., -2.], [-2., 2., 2., -2.], [-2., -2., -2., 2.]])
        targets = torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 0.], [1., 0., 0., 1.]])
        loader = DataLoader([(image, {}, target) for image, target in zip(logits, targets)], batch_size=2)
        progress = []
        metrics = run_epoch(model, loader, torch.device("cpu"),
                            progress=lambda *values: progress.append(values), log_every=1)
        expected = nn.functional.binary_cross_entropy_with_logits(logits, targets).item()
        self.assertAlmostEqual(metrics["loss"], expected, places=6)
        self.assertEqual(metrics["accuracy"], 10 / 12)
        self.assertEqual(metrics["exact_match_accuracy"], 1 / 3)
        self.assertEqual(metrics["samples"], 3)
        self.assertEqual(metrics["confusion_matrix"][0], [[1, 0], [1, 1]])
        self.assertEqual(metrics["confusion_matrix"][2], [[1, 1], [0, 1]])
        self.assertEqual(metrics["per_class"]["accelerate"]["recall"], 1)
        self.assertEqual([values[0] for values in progress], [0.5, 1.0])

    def test_all_four_models_have_four_independent_logits(self):
        torch.set_num_threads(2)
        schema, observation = demo_metadata()
        image = torch.zeros(3, 224, 224)
        images, metadata, targets = collate_world_batch([
            (image, schema.encode(observation), [1, 0, 1, 0]),
            (image, schema.encode(observation), [0, 1, 0, 1])])
        self.assertEqual(targets.shape, (2, 4))
        self.assertEqual(targets.dtype, torch.float32)
        for name in ("efficientnet_b0", "resnet18", "mobilenetv3", "convnext_tiny"):
            with self.subTest(model=name):
                model = importlib.import_module(name).build_model(pretrained=False, metadata_schema=schema)
                model.eval()
                with torch.inference_mode():
                    logits = model(images, metadata)
                self.assertEqual(logits.shape, (2, 4))
                self.assertTrue(torch.isfinite(logits).all())
                del model

    def test_old_combined_export_is_rejected(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "summary.json").write_text(json.dumps({"dataset_version": 2}))
            with self.assertRaisesRegex(ValueError, "old combined classes"):
                get_dataloaders(root)

    def test_plots_have_one_binary_matrix_per_action_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plots = TrainingPlots(root, LABEL_NAMES, "test", live=False)
            try:
                plots.update("train", 0.5, 1.5, 0.25)
                plots.update("train", 1, 1.0, 0.5)
                plots.update("val", 1, 1.2, 0.4)
                matrix = torch.zeros(4, 2, 2, dtype=torch.long)
                matrix[:, 0, 1] = 3
                plots.confusion(matrix.tolist(), matrix.tolist(), 1)
                plots.save_best_confusion()
                self.assertEqual(plots.matrix_axes.shape, (2, 4))
                self.assertEqual(list(plots.lines["train", "loss"].get_ydata()), [1.5, 1.0])
                for index, name in enumerate(LABEL_NAMES):
                    self.assertIn(name, plots.matrix_axes[1, index].get_title())
                self.assertEqual([t.get_text() for t in plots.matrix_axes[1, 2].get_xticklabels()],
                                 ["Not pressed", "Pressed"])
                self.assertIn("0\nn/a", [text.get_text() for text in plots.matrix_axes[1, 2].texts])
                for name in ("training_curves.png", "confusion_matrix.png", "best_confusion_matrix.png"):
                    self.assertGreater((root / name).stat().st_size, 1000)
            finally:
                plots.finish()


if __name__ == "__main__":
    unittest.main()
