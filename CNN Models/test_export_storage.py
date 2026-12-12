"""Check quota-saving links, reuse across session splits, and failed exports."""

from contextlib import redirect_stdout
import errno
import io
import json
import os
from pathlib import Path
import tempfile
from argparse import Namespace
import unittest
from unittest.mock import patch

from PIL import Image

from process_recordings import get_dataloaders, link_or_reference, prepare
import test_training_setup as fixtures
from training_setup import ensure_full_dataset


class ExportStorageTests(unittest.TestCase):
    def test_reuses_metadata_and_links_images_across_new_session_split(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            fixtures.FullRunSetupTests().make_recordings(root / "recordings")
            settings = dict(recordings=str(root / "recordings"), data=str(root / "old"),
                            validation_fraction=1 / 3, seed=42, storage_mode="copy")
            old = ensure_full_dataset(settings)
            old_rows = [json.loads(line) for line in (old / "manifest.jsonl").read_text().splitlines()]
            by_source = {row["source"]: row for row in old_rows}
            old_schema = json.loads((old / "metadata_schema.json").read_text())
            settings.update(data=str(root / "new"), seed=7, storage_mode="linked", reuse_metadata_from=str(old))
            new = ensure_full_dataset(settings)
            summary = json.loads((new / "summary.json").read_text())
            self.assertEqual(summary["metadata_reused"], 6)
            self.assertEqual(summary["metadata_created"], 0)
            new_rows = [json.loads(line) for line in (new / "manifest.jsonl").read_text().splitlines()]
            for row in new_rows:
                original = Path(row["source"])
                self.assertTrue(os.path.samefile(new / row["image"], original))
                self.assertTrue(os.path.samefile(new / row["metadata"], old / by_source[row["source"]]["metadata"]))
            for loader in get_dataloaders(new, batch_size=2).values():
                for images, metadata, targets in loader:
                    self.assertEqual(tuple(images.shape[1:]), (3, 224, 224))
                    self.assertEqual(targets.shape[1], 4)
            # The old export and schema remain intact despite different training sessions.
            self.assertEqual(json.loads((old / "metadata_schema.json").read_text()), old_schema)
            self.assertTrue(all((old / row["metadata"]).is_file() for row in old_rows))
            new_schema = json.loads((new / "metadata_schema.json").read_text())
            self.assertEqual(set(new_schema["sections"]["context"]["/scene_id"]["categories"]),
                             set(summary["splits"]["train"]["sessions"]))

    def test_direct_export_can_reuse_metadata_and_preserves_image_resolution(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            recordings = root / "recordings"
            fixtures.FullRunSetupTests().make_recordings(recordings)
            original = root / "original"
            args = Namespace(recordings=recordings, output=original, allow_incomplete=False,
                             val_fraction=1 / 3, test_fraction=0, seed=42, dry_run=False,
                             storage_mode="copy")
            prepare(args)
            row = json.loads((original / "manifest.jsonl").read_text().splitlines()[0])
            with Image.open(original / row["image"]) as image:
                self.assertEqual(image.size, (4, 4))
            args.output = root / "reused"
            args.storage_mode = "linked"
            args.reuse_metadata_from = original
            summary = prepare(args)
            self.assertEqual(summary["metadata_reused"], 6)
            self.assertEqual(summary["metadata_created"], 0)

    def test_changed_recording_does_not_reuse_its_metadata(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            fixtures.FullRunSetupTests().make_recordings(root / "recordings")
            settings = dict(recordings=str(root / "recordings"), data=str(root / "old"),
                            validation_fraction=1 / 3, seed=42)
            old = ensure_full_dataset(settings)
            recording = root / "recordings/session-0/frames.jsonl.gz"
            stat = recording.stat()
            os.utime(recording, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
            settings.update(data=str(root / "new"), reuse_metadata_from=str(old))
            new = ensure_full_dataset(settings)
            summary = json.loads((new / "summary.json").read_text())
            self.assertEqual(summary["metadata_reused"], 5)
            self.assertEqual(summary["metadata_created"], 1)

    def test_quota_failure_removes_only_partial_export(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            fixtures.FullRunSetupTests().make_recordings(root / "recordings")
            settings = dict(recordings=str(root / "recordings"), data=str(root / "failed"),
                            validation_fraction=1 / 3, seed=42)
            source = root / "recordings/session-0/frames.jsonl.gz"
            before = source.read_bytes()
            with patch("process_recordings.os.link", side_effect=OSError(errno.EDQUOT, "Disk quota exceeded")):
                with self.assertRaises(OSError) as failure:
                    ensure_full_dataset(settings)
            self.assertEqual(failure.exception.errno, errno.EDQUOT)
            self.assertFalse((root / "failed").exists())
            self.assertFalse(list(root.glob(".failed-*")))
            self.assertFalse((root / ".failed.prepare.lock").exists())
            self.assertEqual(source.read_bytes(), before)

    def test_cross_filesystem_falls_back_to_reference_without_copying(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source.write_bytes(b"existing data")
            target = Path(directory) / "target"
            with patch("process_recordings.os.link", side_effect=OSError(errno.EXDEV, "Cross-device link")):
                reference = link_or_reference(source, target, Path("target"))
            self.assertEqual(reference, str(source.resolve()))
            self.assertFalse(target.exists())

    def test_missing_prepared_data_reports_error_without_processing(self):
        from contextlib import redirect_stderr
        from cnn_training import main
        with tempfile.TemporaryDirectory() as directory:
            error = io.StringIO()
            with patch("training_setup.prepare", side_effect=AssertionError("processing attempted")), \
                    redirect_stdout(io.StringIO()), redirect_stderr(error):
                with self.assertRaises(SystemExit) as stopped:
                    main(["--data", str(Path(directory) / "missing"),
                          "--output", str(Path(directory) / "run")])
            self.assertEqual(stopped.exception.code, 1)
            self.assertIn("CNN scripts do not prepare data", error.getvalue())
            self.assertNotIn("usage:", error.getvalue())

    def test_quota_at_final_signature_write_does_not_publish_a_broken_export(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            fixtures.FullRunSetupTests().make_recordings(root / "recordings")
            settings = dict(recordings=str(root / "recordings"), data=str(root / "failed"),
                            validation_fraction=1 / 3, seed=42)
            write_text = Path.write_text

            def write_or_fail(path, *args, **kwargs):
                if path.name == "full_run_sources.json":
                    raise OSError(errno.EDQUOT, "Disk quota exceeded")
                return write_text(path, *args, **kwargs)

            with patch.object(Path, "write_text", write_or_fail), self.assertRaises(OSError):
                ensure_full_dataset(settings)
            self.assertFalse((root / "failed").exists())
            self.assertFalse(list(root.glob(".failed-*")))
            self.assertFalse((root / ".failed.prepare.lock").exists())


if __name__ == "__main__":
    unittest.main()
