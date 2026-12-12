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

from cnn_training import fit_then_validate, run_epoch, training_device
from multimodal import collate_world_batch, demo_metadata
from process_recordings import LABEL_NAMES, get_dataloaders, label_for_keys
from training_plots import TrainingPlots
from driving_calibration import positive_weights, calibrate_thresholds
from world_metadata import WorldSchema


class FixedClassifier(nn.Module):
    def forward(self, images, metadata):
        return images


class TrainingTests(unittest.TestCase):
    def test_training_device_prefers_cuda_and_honors_explicit_choices(self):
        with patch("cnn_training.torch.cuda.is_available", return_value=True):
            self.assertEqual(training_device().type, "cuda")
            self.assertEqual(training_device("cuda").type, "cuda")
            self.assertEqual(training_device("cpu").type, "cpu")
        with patch("cnn_training.torch.cuda.is_available", return_value=False):
            self.assertEqual(training_device().type, "cpu")
            self.assertEqual(training_device("cpu").type, "cpu")
            with self.assertRaisesRegex(ValueError, "CUDA was requested"):
                training_device("cuda")

    def test_rare_positive_actions_receive_larger_gradients(self):
        labels = torch.tensor([[1, 0, 1, 1]] + [[0, 1, 0, 0]] * 9)
        weights = positive_weights(labels)
        self.assertEqual(weights.tolist(), [9., 1., 9., 9.])
        logits = torch.zeros(1, 4, requires_grad=True)
        nn.functional.binary_cross_entropy_with_logits(logits, labels[:1].float(),
                                                       pos_weight=weights).backward()
        self.assertAlmostEqual(abs(logits.grad[0, 3].item()), 9 * abs(logits.grad[0, 1].item()))
        with self.assertRaisesRegex(ValueError, 'every action'):
            positive_weights([[0, 0, 0, 0]])

    def test_calibration_selects_distinct_thresholds_and_keeps_raw_metrics(self):
        probabilities = torch.tensor([[.4, .8, .4, .8], [.2, .6, .2, .6]])
        targets = torch.tensor([[1., 1., 1., 1.], [0., 0., 0., 0.]])
        thresholds = calibrate_thresholds(probabilities, targets)
        self.assertLess(thresholds[0], .5)
        self.assertGreater(thresholds[1], .5)
        loader = DataLoader([(p.logit(), {}, t) for p, t in zip(probabilities, targets)], batch_size=2)
        result = run_epoch(FixedClassifier(), loader, 'cpu', calibrate=True)
        self.assertEqual(result['calibrated']['exact_match_accuracy'], 1.)
        self.assertLess(result['exact_match_accuracy'], 1.)
        self.assertEqual(list(result['prediction_thresholds']), LABEL_NAMES)

    def test_filtered_schema_roundtrip_ignores_shortcuts_and_keeps_driving_state(self):
        import copy
        _, observation = demo_metadata()
        observation.update(frame=1, simulation_time_s=1., segment=0, rng_state=12,
                           collisions=0, settings={'seed': 42})
        observation['car']['steer'] = .8
        observation['world']['city']['seed'] = 42
        original = WorldSchema.fit([observation])
        filtered = WorldSchema.from_dict(original.driving_schema().to_dict())
        changed = copy.deepcopy(observation)
        changed.update(frame=10000, simulation_time_s=900., segment=10, rng_state=999,
                       collisions=200, settings={'seed': 888})
        changed['car']['steer'] = -.8
        changed['world']['city']['seed'] = 888
        self.assertEqual(filtered.encode(observation), filtered.encode(changed))
        changed['car']['vx'] = 500.
        self.assertNotEqual(filtered.encode(observation), filtered.encode(changed))
        self.assertIn('/car/steer', original.fields['context'])
        self.assertNotIn('/car/steer', filtered.fields['context'])
        legacy = original.to_dict()
        legacy.pop('excluded_paths')
        self.assertEqual(WorldSchema.from_dict(legacy).encode(observation), original.encode(observation))

    def test_checkpoint_runtime_matches_training_preprocessing_and_thresholds(self):
        import sys
        from PIL import Image
        from multimodal import move_metadata
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Freeway-Drift'))
        from efficientnet_bot import EfficientNetBot, decode_actions
        module = importlib.import_module('efficientnet_b0')
        schema, observation = demo_metadata()
        schema = schema.driving_schema()
        torch.set_num_threads(2)
        model = module.build_model(pretrained=False, metadata_schema=schema).eval()
        thresholds = dict(zip(LABEL_NAMES, [.2, .8, .3, .9]))
        image = Image.new('RGB', (320, 240), (80, 120, 60))
        images, metadata, _ = collate_world_batch([
            (module.get_transform()(image), schema.encode(observation), [0] * 4)])
        with torch.inference_mode():
            expected = model(images, move_metadata(metadata, 'cpu')).sigmoid()[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'final.pt'
            torch.save(dict(model_name='efficientnet_b0', target_type='multilabel',
                            model_state=model.state_dict(), metadata_schema=schema.to_dict(),
                            label_names=LABEL_NAMES, prediction_thresholds=thresholds), path)
            bot = EfficientNetBot(path, device='cpu', threads=2)
            action = bot.predict_image(observation, image)
            torch.testing.assert_close(torch.tensor(list(bot.probabilities.values())), expected)
            effective_thresholds = dict(thresholds, left=.35, right=.95, brake=.90)
            self.assertEqual(bot.threshold, effective_thresholds)
            self.assertEqual(action, decode_actions(expected.tolist(), LABEL_NAMES, effective_thresholds))
            override = EfficientNetBot(path, device='cpu', threads=2, threshold=.6)
            self.assertEqual(override.threshold, .6)

    def test_validation_follows_each_epoch_without_training_a_model(self):
        import json
        events = []
        calibration_flags = []
        matrix = [[[1, 0], [0, 1]] for _ in LABEL_NAMES]
        metrics = dict(loss=0.5, accuracy=0.75, exact_match_accuracy=0.5, confusion_matrix=matrix)
        optimizer = object()
        plots = Mock()

        def fake_epoch(model, loader, device, opt=None, **kwargs):
            phase = "train" if opt is optimizer else "val"
            events.append(phase)
            if phase == "train":
                kwargs["progress"](1.0, metrics["loss"], metrics["accuracy"])
            result = dict(metrics)
            if phase == "val":
                calibration_flags.append(kwargs["calibrate"])
                if kwargs["calibrate"]:
                    result.update(prediction_thresholds=dict.fromkeys(LABEL_NAMES, .4),
                                  calibrated={"per_class": {}}, calibration_note="Final calibration")
            return result

        def checkpoint(entry):
            events.append("save-before-val" if entry["val"] is None else "save-with-val")

        with tempfile.TemporaryDirectory() as directory, patch("cnn_training.run_epoch", side_effect=fake_epoch):
            output = Path(directory)
            history = fit_then_validate(object(), {"train": "training", "val": "validation"},
                                        "cpu", optimizer, 5, output, plots, checkpoint=checkpoint, calibrate=True)
            self.assertEqual(calibration_flags, [False, False, False, False, True])
            self.assertTrue((output / "thresholds.json").is_file())
            self.assertEqual(events, ["train", "save-before-val", "val", "save-with-val"] * 5)
            self.assertTrue(all(item["val"] is not None for item in history))
            self.assertEqual(history[4]["val"]["loss"], 0.5)
            self.assertEqual(len(json.loads((output / "history.json").read_text())), 5)
            self.assertEqual(plots.confusion.call_count, 5)
            plots.confusion.assert_called_with(matrix, matrix, 5)
            validation_points = [call for call in plots.update.call_args_list if call.args[0] == "val"]
            self.assertEqual([call.args[1] for call in validation_points], [1, 2, 3, 4, 5])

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
        self.assertEqual(checkpoint.call_args.args[0]["epoch"], 1)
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
        self.assertEqual([values[0] for values in progress], [1.0])
        self.assertAlmostEqual(progress[0][1], expected, places=6)
        self.assertEqual(progress[0][2], 10 / 12)

    def test_training_plot_uses_recent_windows_independent_of_logging(self):
        class TrainableClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(4))

            def forward(self, images, metadata):
                return images + self.bias

        model = TrainableClassifier()
        # An uneven last batch also checks that window metrics weight samples.
        logits = torch.tensor([[4.] * 4] * 4 + [[-4.] * 4] * 3)
        targets = torch.ones_like(logits)
        loader = DataLoader([(x, {}, y) for x, y in zip(logits, targets)], batch_size=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.)
        progress = []
        metrics = run_epoch(model, loader, 'cpu', optimizer, log_every=100,
                            progress=lambda *values: progress.append(values))
        self.assertEqual([point[0] for point in progress], [0.375, 0.875])
        self.assertEqual([point[2] for point in progress], [1., 0.])
        for point, start, end in zip(progress, (0, 4), (4, 7)):
            expected = nn.functional.binary_cross_entropy_with_logits(logits[start:end], targets[start:end])
            self.assertAlmostEqual(point[1], expected.item(), places=6)
        self.assertAlmostEqual(metrics['accuracy'], 4 / 7)

    def test_efficientnet_has_four_independent_logits(self):
        torch.set_num_threads(2)
        schema, observation = demo_metadata()
        image = torch.zeros(3, 224, 224)
        images, metadata, targets = collate_world_batch([
            (image, schema.encode(observation), [1, 0, 1, 0]),
            (image, schema.encode(observation), [0, 1, 0, 1])])
        self.assertEqual(targets.shape, (2, 4))
        self.assertEqual(targets.dtype, torch.float32)
        model = importlib.import_module("efficientnet_b0").build_model(pretrained=False, metadata_schema=schema)
        model.eval()
        with torch.inference_mode():
            logits = model(images, metadata)
        self.assertEqual(logits.shape, (2, 4))
        self.assertTrue(torch.isfinite(logits).all())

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
