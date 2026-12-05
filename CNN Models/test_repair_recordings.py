"""Recovery and startup progress checks; no model training."""

from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from PIL import Image

from repair_recordings import recover_session
from process_recordings import read_rows, recording_paths, session_is_usable
from training_progress import Progress, stage


class RecoveryTests(unittest.TestCase):
    def make_recording(self, session, count=3):
        (session / "frames").mkdir(parents=True)
        rows = []
        for index in range(count):
            name = f"frames/{index:08d}.png"
            Image.new("RGB", (4, 4), "red").save(session / name)
            rows.append(dict(image=name, record_frame=index, world={"objects": []}, keys_held=["w"]))
        source = session / "frames.jsonl.gz"
        source.write_bytes(gzip.compress("".join(json.dumps(row) + "\n" for row in rows).encode()))
        return source

    def test_recover_truncated_prefix_preserves_original_and_marks_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "drive-test"
            source = self.make_recording(session)
            # The complete JSON payload survives, but the gzip footer is missing.
            source.write_bytes(source.read_bytes()[:-8])
            before = source.read_bytes()
            report = recover_session(session)
            self.assertEqual(report["verified_rows"], 3)
            self.assertFalse(report["source_stream_complete"])
            self.assertEqual(source.read_bytes(), before)
            metadata = json.loads((session / "session.recovered.json").read_text())
            self.assertFalse(metadata["completed"])
            self.assertTrue(session_is_usable(metadata))
            paths = recording_paths(Path(directory))
            self.assertEqual(paths, [session / "frames.recovered.jsonl.gz"])
            self.assertEqual(len(list(read_rows(paths[0]))), 3)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                recover_session(session)

    def test_invalid_header_is_not_fabricated_or_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            source = session / "frames.jsonl.gz"
            source.write_bytes(b"corrupted source")
            report = recover_session(session)
            self.assertEqual(report["status"], "unrecoverable")
            self.assertEqual(source.read_bytes(), b"corrupted source")
            self.assertFalse((session / "session.json").exists())

    def test_saved_snapshot_requires_exact_frame_and_time_match(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            self.make_recording(session, 2)
            source = session / "frames.jsonl.gz"
            source.write_bytes(b"bad gzip header")
            world = {"objects": [{"bbox_normalized": {"x_min": 0.5, "y_min": 0.25}}]}
            observation = dict(frame=10, segment=2, simulation_time_s=1.5, world=world)
            metadata = {"completed": True, "frame_count": 2, "initial_state": observation}
            original_metadata = json.dumps(metadata)
            (session / "session.json").write_text(original_metadata)
            samples = [dict(type="sample", frame=10, segment=2, simulation_time_s=t,
                            image=f"frames/{index:08d}.png", record_frame=index, keys_held=["w", "a"])
                       for index, t in enumerate((1.5, 1.50001))]
            (session / "inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in samples))
            report = recover_session(session)
            self.assertEqual(report["status"], "verified_snapshots")
            self.assertEqual(report["verified_rows"], 1)
            self.assertEqual(report["unpaired_images"], 1)
            self.assertEqual(source.read_bytes(), b"bad gzip header")
            self.assertEqual((session / "session.json").read_text(), original_metadata)
            rows = list(read_rows(session / "frames.recovered.jsonl.gz"))
            self.assertEqual(rows[0][1]["keys_held"], ["w", "a"])
            self.assertEqual(rows[0][1]["world"]["objects"][0]["bbox_pixels"], {"x_min": 2.0, "y_min": 1.0})

    def test_progress_prints_start_intermediate_end_and_failure(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            reporter = Progress("Checking train pairs", total=3, every=1, unit="frames")
            for count in range(1, 4):
                reporter.update(count)
            reporter.finish()
            with self.assertRaisesRegex(ValueError, "bad frame"):
                with stage("Loading data"):
                    raise ValueError("bad frame")
        output = buffer.getvalue()
        for expected in ("0/3", "1/3", "2/3", "3/3", "complete", "ETA", "Loading data: stopped"):
            self.assertIn(expected, output)

    def test_cached_pair_checks_print_progress_and_identify_a_failed_frame(self):
        from cnn_training import validate_loaders
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            validate_loaders({"train": SimpleNamespace(dataset=[0, 1, 2]),
                              "val": SimpleNamespace(dataset=[0])})
        for expected in ("Checking train", "0/3", "3/3", "Checking val", "1/1", "complete"):
            self.assertIn(expected, buffer.getvalue())

        class Broken:
            def __len__(self):
                return 2

            def __getitem__(self, index):
                if index == 1:
                    raise OSError("missing world file")
                return 0

        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "train frame 2/2.*missing world file"):
            validate_loaders({"train": SimpleNamespace(dataset=Broken())})


if __name__ == "__main__":
    unittest.main()
