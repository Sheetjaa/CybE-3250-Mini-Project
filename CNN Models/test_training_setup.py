"""Verify full-run setup and session isolation without training any model."""

import importlib
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from training_setup import discover_sessions, ensure_full_dataset, load_settings, new_run_path


class FullRunSetupTests(unittest.TestCase):
    def make_recordings(self, root, count=6):
        for index in range(count):
            session = root / f"session-{index}"
            session.mkdir(parents=True)
            (session / "session.json").write_text(json.dumps({"completed": True}))
            Image.new("RGB", (4, 4), "red").save(session / "frame.png")
            with gzip.open(session / "frames.jsonl.gz", "wt") as stream:
                stream.write(json.dumps({"image": "frame.png", "keys_held": [["a", "w"], ["right", "up"], ["left", "down"], [], ["w", "up"], ["s"]][index % 6],
                                         "world": {"objects": [], "city": {}},
                                         "car": {"vx": index}, "scene_id": f"session-{index}"}) + "\n")

    def test_full_export_and_cache_keep_whole_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_recordings(root / "recordings")
            settings = dict(recordings=str(root / "recordings"), data=str(root / "data"),
                            validation_fraction=1 / 3, seed=42)
            output = ensure_full_dataset(settings)
            summary = json.loads((output / "summary.json").read_text())
            train = summary["splits"]["train"]
            val = summary["splits"]["val"]
            self.assertEqual(len(train["sessions"]), 4)
            self.assertEqual(len(val["sessions"]), 2)
            self.assertEqual(train["samples"] + val["samples"], 6)
            self.assertTrue(set(train["sessions"]).isdisjoint(val["sessions"]))
            self.assertIsNone(summary["max_samples_per_session"])
            self.assertEqual(summary["label_names"], ["left", "right", "accelerate", "brake"])
            self.assertEqual(summary["dataset_version"], 3)
            self.assertEqual(train["positive_counts"]["accelerate"] + val["positive_counts"]["accelerate"], 3)
            self.assertEqual(train["positive_counts"]["brake"] + val["positive_counts"]["brake"], 2)
            from process_recordings import get_dataloaders
            for loader in get_dataloaders(output, batch_size=2).values():
                for images, metadata, targets in loader:
                    self.assertEqual(targets.shape[1], 4)
                    self.assertEqual(str(targets.dtype), "torch.float32")
            manifest = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
            for sample in manifest:
                self.assertIn(sample["session"], summary["splits"][sample["split"]]["sessions"])
            with patch("training_setup.prepare", side_effect=AssertionError("cache exported again")), \
                    patch("training_setup.discover_sessions", side_effect=AssertionError("cache rescanned originals")):
                self.assertEqual(ensure_full_dataset(settings), output)
            settings["seed"] = 7
            with self.assertRaisesRegex(ValueError, "does not match"):
                ensure_full_dataset(settings)

    def test_corrupt_and_incomplete_sessions_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_recordings(root, 4)
            (root / "session-0" / "frames.jsonl.gz").write_bytes(b"not gzip")
            (root / "session-1" / "session.json").write_text('{"completed": false}')
            sessions, excluded, sources = discover_sessions(root)
            self.assertEqual(sessions, ["session-2", "session-3"])
            self.assertIn("invalid gzip", excluded["session-0"])
            self.assertIn("unfinished", excluded["session-1"])
            self.assertEqual(set(sources), set(sessions))

    def test_defaults_and_every_model_entry_point_without_training(self):
        settings = load_settings()
        self.assertEqual(settings["epochs"], 5)
        self.assertEqual(settings["validation_fraction"], 1 / 3)
        self.assertEqual(settings["data"], "processed_full_actions_recovered")
        first = new_run_path(settings, "efficientnet_b0")
        second = new_run_path(settings, "efficientnet_b0")
        self.assertNotEqual(first, second)
        self.assertEqual(first.parent.name, "efficientnet_b0")
        for name in ("efficientnet_b0", "resnet18", "mobilenetv3", "convnext_tiny"):
            with self.subTest(model=name), patch("cnn_training.main") as main:
                importlib.import_module(name).main()
                main.assert_called_once_with(name)

    def test_explicit_verification_detects_changed_sources(self):
        import os
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_recordings(root / "recordings")
            settings = dict(recordings=str(root / "recordings"), data=str(root / "data"),
                            validation_fraction=1 / 3, seed=42)
            output = ensure_full_dataset(settings)
            path = root / "recordings/session-0/frames.jsonl.gz"
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
            # Normal startup uses the saved export; verification opts into a rescan.
            with patch("training_setup.discover_sessions", side_effect=AssertionError("source rescan")):
                self.assertEqual(ensure_full_dataset(settings), output)
            settings["verify_data"] = True
            with self.assertRaisesRegex(ValueError, "does not match"):
                ensure_full_dataset(settings)

    def test_saved_index_is_read_once_without_decoding_images_or_worlds(self):
        import process_recordings
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_recordings(root / "recordings")
            settings = dict(recordings=str(root / "recordings"), data=str(root / "data"),
                            validation_fraction=1 / 3, seed=42)
            output = ensure_full_dataset(settings)
            with patch("process_recordings.load_manifest", wraps=process_recordings.load_manifest) as index, \
                    patch("process_recordings.Image.open", side_effect=AssertionError("decoded an image")), \
                    patch("world_metadata.WorldSchema.encode", side_effect=AssertionError("decoded world data")):
                loaders = process_recordings.get_dataloaders(output)
            self.assertEqual(index.call_count, 1)
            self.assertEqual(sum(len(loader.dataset) for loader in loaders.values()), 6)

    def test_main_only_loads_prepared_data_without_processing_or_preflight(self):
        import cnn_training
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_recordings(root / "recordings")
            settings = dict(recordings=str(root / "recordings"), data=str(root / "data"),
                            validation_fraction=1 / 3, seed=42)
            output = ensure_full_dataset(settings)
            arguments = ["--data", str(output), "--output", str(root / "run")]
            with patch("training_setup.ensure_full_dataset", side_effect=AssertionError("automatic processing")), \
                    patch("training_setup.discover_sessions", side_effect=AssertionError("source scanning")), \
                    patch("cnn_training.validate_loaders", side_effect=AssertionError("preflight")), \
                    patch("efficientnet_b0.build_model", side_effect=RuntimeError("stop before model creation")):
                with self.assertRaisesRegex(RuntimeError, "stop before model creation"):
                    cnn_training.main("efficientnet_b0", arguments)


if __name__ == "__main__":
    unittest.main()
