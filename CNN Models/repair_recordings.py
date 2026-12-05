"""Recover verified image/world/key rows without modifying original recordings."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

from PIL import Image

from training_progress import Progress


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recover_snapshots(session, report):
    """Recover only snapshots whose frame, segment, and timestamp match a sample.

    This never simulates missing states or pairs observations by nearest time.
    Pixel boxes use the same deterministic conversion as DrivingRecorder.
    """
    metadata_path, inputs = session / "session.json", session / "inputs.jsonl"
    if not metadata_path.is_file() or not inputs.is_file():
        return {**report, "status": "unrecoverable", "reason": "Invalid gzip header and no paired saved observations"}
    original = json.loads(metadata_path.read_text())
    snapshots = [original[key] for key in ("initial_state", "final_state")
                 if isinstance(original.get(key), dict) and isinstance(original[key].get("world"), dict)]
    rows, seen = [], set()
    reporter = Progress(f"Checking saved snapshots for {session.name}", unit="samples")
    with inputs.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            sample = json.loads(line)
            reporter.update(index)
            if sample.get("type") != "sample" or not isinstance(sample.get("image"), str):
                continue
            for observation in snapshots:
                keys = ("frame", "segment", "simulation_time_s")
                if not all(key in sample and key in observation and sample[key] == observation[key] for key in keys):
                    continue
                image = (session / sample["image"]).resolve()
                if not image.is_relative_to(session) or image in seen:
                    raise ValueError("Unsafe or duplicate snapshot image")
                with Image.open(image) as picture:
                    width, height = picture.size
                    picture.verify()
                if not isinstance(sample.get("keys_held"), list) or not all(
                        isinstance(key, str) for key in sample["keys_held"]):
                    raise ValueError("Snapshot sample lacks held-key targets")
                row = {**observation, **{key: value for key, value in sample.items() if key != "type"},
                       "width": width, "height": height}
                world = dict(observation["world"])
                objects = []
                for obj in world.get("objects", []):
                    box = obj.get("bbox_normalized")
                    pixel_box = ({key: value * (width if key.startswith("x") else height)
                                  for key, value in box.items()} if box else None)
                    objects.append(dict(obj, bbox_pixels=pixel_box))
                world["objects"] = objects
                row["world"] = world
                rows.append(row)
                seen.add(image)
    reporter.finish()
    if not rows:
        return {**report, "status": "unrecoverable", "reason": "No saved world snapshot exactly matches an input/image sample"}
    rows.sort(key=lambda row: row["record_frame"])
    target, sidecar = session / "frames.recovered.jsonl.gz", session / "session.recovered.json"
    fd, temporary_name = tempfile.mkstemp(prefix=".recovery-", suffix=".gz", dir=session)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as stream:
            for row in rows:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        with gzip.open(temporary, "rt", encoding="utf-8") as stream:
            if len([json.loads(line) for line in stream]) != len(rows):
                raise ValueError("Snapshot gzip verification failed")
        recovery = {"status": "verified_snapshots", "training_ready": True,
                    "frames_file": target.name, "original_frames_file": "frames.jsonl.gz",
                    "source_error": "Invalid gzip header; recovered exact matching saved snapshots only",
                    "source_stream_complete": False, "verified_rows": len(rows), "verified_images": len(rows),
                    "unpaired_images": len(list((session / "frames").glob("*.png"))) - len(rows),
                    "source_sha256": file_hash(session / "frames.jsonl.gz"),
                    "recovered_sha256": file_hash(temporary),
                    "original_metadata_sha256": file_hash(metadata_path),
                    "original_input_log_sha256": file_hash(inputs),
                    "original_frame_count": original.get("frame_count"),
                    "recovered_record_frames": [row["record_frame"] for row in rows]}
        metadata = {"schema_version": 3, "implementation": "python-snapshot-recovery", "completed": False,
                    "frame_count": len(rows), "image_count": len(rows), "recovery": recovery}
        temporary.replace(target)
        sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return {**report, **recovery}
    finally:
        temporary.unlink(missing_ok=True)


def recover_session(session):
    """Publish a separate verified prefix plus provenance for missing metadata.

    A truncated original remains truncated and untouched. Recovered prefixes
    are explicitly marked incomplete, but their surviving rows are trainable.
    Invalid compression headers cannot reconstruct the missing world states.
    """
    session = Path(session).resolve()
    source = session / "frames.jsonl.gz"
    report = {"session": session.name, "source": str(source), "original_preserved": True}
    target = session / "frames.recovered.jsonl.gz"
    metadata_path = session / "session.recovered.json"
    if metadata_path.exists() or target.exists():
        raise ValueError(f"Recovery would overwrite an existing artifact in {session}")
    with source.open("rb") as stream:
        if stream.read(3) != b"\x1f\x8b\x08":
            return recover_snapshots(session, report)
    reporter = Progress(f"Recovering {session.name}", unit="verified frames")
    seen = set()
    first = last = None
    source_error = None
    count = 0
    fd, temporary_name = tempfile.mkstemp(prefix=".recovery-", suffix=".gz", dir=session)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as output:
            try:
                with gzip.open(source, "rt", encoding="utf-8") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            if not line.endswith("\n"):
                                source_error = "Incomplete final JSON row"
                                break
                            raise
                        if not isinstance(row.get("world"), dict):
                            raise ValueError("A row lacks full world metadata")
                        if not isinstance(row.get("keys_held"), list) or not all(
                                isinstance(key, str) for key in row["keys_held"]):
                            raise ValueError("A row lacks valid held-key targets")
                        if not isinstance(row.get("image"), str):
                            raise ValueError("A row lacks its screenshot path")
                        image = (session / row["image"]).resolve()
                        if not image.is_relative_to(session) or image in seen:
                            raise ValueError("Unsafe or duplicate screenshot reference")
                        with Image.open(image) as picture:
                            picture.verify()
                        output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                        seen.add(image)
                        stamp = {key: row.get(key) for key in (
                            "record_frame", "simulation_time_s", "epoch_ms", "elapsed_ms", "image")}
                        if first is None:
                            first = stamp
                        last = stamp
                        count += 1
                        reporter.update(count)
            except EOFError as exc:
                source_error = f"EOFError: {exc}"
        if not count:
            raise ValueError("No complete paired frames could be recovered")
        # Read the newly closed gzip to its footer before publishing it.
        verified = 0
        check = Progress(f"Verifying recovered gzip {session.name}", count, unit="rows")
        with gzip.open(temporary, "rt", encoding="utf-8") as stream:
            for line in stream:
                json.loads(line)
                verified += 1
                check.update(verified)
        check.finish()
        if verified != count:
            raise ValueError("Recovered gzip row-count verification failed")
        recovery = {"status": "verified_prefix", "training_ready": True,
                    "frames_file": target.name, "original_frames_file": source.name,
                    "source_stream_complete": source_error is None, "source_error": source_error,
                    "original_completion_unknown": True, "verified_rows": count, "verified_images": count,
                    "unpaired_images": len(list((session / "frames").glob("*.png"))) - count,
                    "source_sha256": file_hash(source), "recovered_sha256": file_hash(temporary),
                    "first": first, "last": last}
        metadata = {"schema_version": 3, "implementation": "python-recovery", "completed": False,
                    "frame_count": count, "image_count": count, "stop_reason": "recovered_prefix",
                    "recovery": recovery}
        temporary.replace(target)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        reporter.finish()
        return {**report, "status": "recovered_prefix", **recovery}
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    reports = json.loads(args.report.read_text()) if args.report.is_file() else []
    for session in args.sessions:
        report = recover_session(session)
        reports = [previous for previous in reports if previous["session"] != report["session"]]
        reports.append(report)
        print(json.dumps(report, indent=2), flush=True)
        args.report.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
