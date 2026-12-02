"""Run: python -m unittest discover -s 'CNN Models' -p 'test_process_recordings.py'."""

import argparse
from contextlib import redirect_stdout
import gzip
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import process_recordings as processing
from world_metadata import WorldSchema


class ProcessingTests(unittest.TestCase):
    def test_labels_preserve_checkpoint_order_and_reject_unsupported_controls(self):
        for index, keys in enumerate([
            ["a"], ["d"], ["w"], ["s"], ["w", "a"], ["w", "d"],
        ]):
            self.assertEqual(processing.label_for_keys(keys), index)
        self.assertEqual(processing.label_for_keys(["up", "left"]), 4)
        for keys in [[], ["space"], ["a", "s"], ["w", "s"], ["a", "d"]]:
            self.assertIsNone(processing.label_for_keys(keys))

    def test_export_alignment_splits_and_all_model_transforms(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "recordings"
            for session in ("drive-one", "drive-two"):
                frames = root / session / "frames"
                frames.mkdir(parents=True)
                Image.new("RGBA", (32, 18), (255, 0, 0, 255)).save(frames / "a.png")
                Image.new("RGB", (32, 18), (0, 0, 255)).save(frames / "b.png")
                rows = [dict(image=None, keys_held=["s"]),
                        dict(image="frames/a.png", keys_held=["a", "w"], record_frame=11),
                        dict(image="frames/b.png", keys_held=["d"], record_frame=12),
                        dict(image="frames/missing.png", keys_held=["w"])]
                for row in rows:
                    row.update(car=dict(vx=float(row.get("record_frame", 0))),
                               world=dict(objects=[dict(type="traffic", x=100)],
                                          city=dict(roads=[], blocks=[], districts=[])))
                with gzip.open(root / session / "frames.jsonl.gz", "wt") as stream:
                    for row in rows:
                        stream.write(json.dumps(row) + "\n")
            args = argparse.Namespace(recordings=root, output=base / "dataset", seed=42,
                                      val_fraction=0.2, test_fraction=0,
                                      allow_incomplete=False, dry_run=False)
            with redirect_stdout(io.StringIO()):
                summary = processing.prepare(args)
            self.assertEqual(summary["skipped"]["rows_without_image"], 2)
            self.assertEqual(summary["skipped"]["missing_images"], 2)
            self.assertFalse(set(summary["splits"]["train"]["sessions"]) &
                             set(summary["splits"]["val"]["sessions"]))
            rows = [json.loads(line) for line in (args.output / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual(row["label"], 4 if row["record_frame"] == 11 else 1)
                with Image.open(args.output / row["image"]) as image:
                    self.assertEqual(image.size, (224, 224))
                    self.assertEqual(image.mode, "RGB")
                    self.assertEqual(image.getpixel((0, 0)),
                                     (255, 0, 0) if row["label"] == 4 else (0, 0, 255))
                with gzip.open(args.output / row["metadata"], "rt") as stream:
                    metadata = json.load(stream)
                self.assertEqual(metadata["car"]["vx"], row["record_frame"])
                self.assertNotIn("keys_held", metadata)
                self.assertNotIn("image", metadata)
                self.assertEqual(metadata["world"]["objects"][0]["x"], 100)
            schema = WorldSchema.load(args.output / "metadata_schema.json")
            for module_name in ("resnet18", "efficientnet_b0", "mobilenetv3", "convnext_tiny"):
                model_module = importlib.import_module(module_name)
                loaders = processing.get_dataloaders(args.output, batch_size=2,
                                                     transform=model_module.get_transform())
                images, metadata, labels = next(iter(loaders["train"]))
                self.assertEqual(tuple(images.shape), (2, 3, 224, 224))
                self.assertEqual(sorted(labels.tolist()), [1, 4])
                self.assertEqual(str(labels.dtype), "torch.int64")
                self.assertEqual(metadata["objects"]["mask"].sum().item(), 2)
                self.assertEqual(loaders["train"].dataset.schema.to_dict(), schema.to_dict())
            with self.assertRaisesRegex(ValueError, "already exists"):
                processing.prepare(args)

    def test_truncated_gzip_requires_explicit_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frames.jsonl.gz"
            payload = b'{"image": "one.png"}\n{"image": "two.png"}\n'
            path.write_bytes(gzip.compress(payload)[:-8])
            with self.assertRaisesRegex(ValueError, "Truncated gzip"):
                list(processing.read_rows(path))
            self.assertEqual(len(list(processing.read_rows(path, allow_incomplete=True))), 2)

    def test_insufficient_sessions_and_deterministic_splits(self):
        with self.assertRaisesRegex(ValueError, "need more recordings"):
            processing.split_sessions([("one", [])], 0.2, 0, 42)
        sessions = [(str(i), []) for i in range(10)]
        a = processing.split_sessions(sessions, 0.2, 0.1, 42)
        self.assertEqual(a, processing.split_sessions(sessions, 0.2, 0.1, 42))
        self.assertEqual([len(a[key]) for key in ("train", "val", "test")], [7, 2, 1])


if __name__ == "__main__":
    unittest.main()
