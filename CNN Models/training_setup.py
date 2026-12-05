"""Prepare and reuse the same full session split for every CNN, on first Run."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path

from process_recordings import DATASET_VERSION, LABEL_NAMES, PROJECT_ROOT, prepare, recording_paths, session_is_usable, session_metadata_path, split_sessions
from training_progress import Progress


CONFIG_PATH = Path(__file__).with_name("training_config.json")


def load_settings():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def project_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def prepared_dataset(settings, data=None):
    """Resolve an existing export for training; never inspect/process sources."""
    output = Path(data) if data is not None else project_path(settings["data"])
    for filename in ("summary.json", "metadata_schema.json", "manifest.jsonl"):
        if not (output / filename).is_file():
            raise ValueError(f"Prepared dataset missing {filename}: {output}. "
                             "Choose an existing export with --data PATH. CNN scripts do not prepare data.")
    summary = json.loads((output / "summary.json").read_text())
    if (summary.get("dataset_version") != DATASET_VERSION or
            summary.get("target_type") != "multilabel" or summary.get("label_names") != LABEL_NAMES):
        raise ValueError(f"Prepared dataset does not have four independent action targets: {output}")
    print(f"Using prepared dataset: {output}", flush=True)
    return output


def discover_sessions(root):
    """Inspect session status and gzip headers without starting model training."""
    sessions, excluded, sources = [], {}, {}
    paths = recording_paths(root)
    reporter = Progress("Inspecting recording sessions", len(paths), every=1, unit="sessions")
    for index, frames in enumerate(paths, 1):
        reporter.update(index)
        name = frames.parent.relative_to(root).as_posix()
        metadata_path = session_metadata_path(frames.parent)
        if not metadata_path.is_file():
            excluded[name] = "missing session.json; completion cannot be verified"
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not session_is_usable(metadata):
            excluded[name] = "unfinished recording"
            continue
        if frames.suffix == ".gz":
            with frames.open("rb") as stream:
                if stream.read(2) != b"\x1f\x8b":
                    excluded[name] = "invalid gzip header; recording needs repair or replacement"
                    continue
        sessions.append(name)
        stat = frames.stat()
        sources[name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if metadata.get("recovery", {}).get("status") in {"verified_prefix", "verified_snapshots"}:
            sources[name]["frames_file"] = frames.name
            print(f"Using verified recovered rows: {name} "
                  f"({metadata['recovery']['verified_rows']} frames; original data loss remains)", flush=True)
    reporter.finish()
    if len(sessions) < 2:
        raise ValueError(f"Need at least two complete usable recordings under {root}")
    return sessions, excluded, sources


def cached_dataset(output, settings):
    """Check only saved index headers/settings; do not inspect source recordings."""
    required = ("summary.json", "full_run_sources.json", "metadata_schema.json", "manifest.jsonl")
    if any(not (output / name).is_file() for name in required):
        raise ValueError(f"Incomplete cached dataset: {output}; choose a new data path to prepare it again")
    summary = json.loads((output / "summary.json").read_text())
    signature = json.loads((output / "full_run_sources.json").read_text())
    if (summary.get("dataset_version") != DATASET_VERSION or summary.get("label_names") != LABEL_NAMES
            or summary.get("target_type") != "multilabel" or summary.get("max_samples_per_session") is not None):
        raise ValueError(f"Cached dataset uses incompatible targets/settings: {output}")
    if (signature.get("seed") != settings["seed"] or
            signature.get("validation_fraction") != settings["validation_fraction"] or
            signature.get("recordings_root") != str(project_path(settings["recordings"]).resolve())):
        raise ValueError(f"{output} does not match the requested recordings/split settings; choose a new data path")
    saved = signature.get("sessions", {})
    for split in ("train", "val", "test"):
        if split not in saved or summary["splits"][split]["sessions"] != saved[split]:
            raise ValueError(f"Cached dataset split is inconsistent: {output}")
    if not saved["train"] or not saved["val"] or set(saved["train"]) & set(saved["val"]):
        raise ValueError(f"Cached dataset needs separate nonempty train/validation sessions: {output}")
    print(f"Reusing prepared dataset without rescanning recordings: {output}", flush=True)
    print(f"Saved split: {len(summary['splits']['train']['sessions'])} training sessions / "
          f"{len(summary['splits']['val']['sessions'])} validation sessions", flush=True)
    return output


def ensure_full_dataset(settings):
    root, output = project_path(settings["recordings"]), project_path(settings["data"])
    if output.exists() and not settings.get("verify_data", False):
        return cached_dataset(output, settings)
    if not output.exists():
        print("No prepared dataset yet; the first export must scan recordings once.", flush=True)
    sessions, excluded, sources = discover_sessions(root)
    for name, reason in excluded.items():
        print(f"Excluded {name}: {reason}", flush=True)
    groups = split_sessions([(name, []) for name in sessions],
                            settings["validation_fraction"], 0, settings["seed"])
    expected = {split: [name for name, _ in values] for split, values in groups.items()}
    signature = {"dataset_version": DATASET_VERSION, "target_type": "multilabel", "label_names": LABEL_NAMES,
                 "recordings_root": str(root.resolve()), "sources": sources,
                 "excluded_sessions": excluded, "sessions": expected, "seed": settings["seed"],
                 "validation_fraction": settings["validation_fraction"]}
    print(f"Full data: {len(expected['train'])} training sessions / "
          f"{len(expected['val'])} validation sessions; no frame sampling.", flush=True)
    signature_path = output / "full_run_sources.json"
    if output.exists():
        print(f"Checking cached dataset signature and saved session split: {output}", flush=True)
        if not signature_path.is_file() or json.loads(signature_path.read_text()) != signature:
            raise ValueError(f"{output} does not match the current full-run recordings/settings. "
                             "Choose a new data path in training_config.json to build a fresh export.")
        summary = json.loads((output / "summary.json").read_text())
        if (summary.get("dataset_version") != DATASET_VERSION or
                summary.get("label_names") != LABEL_NAMES or summary.get("target_type") != "multilabel" or
                summary.get("max_samples_per_session") is not None or
                any(summary["splits"][split]["sessions"] != names for split, names in expected.items())):
            raise ValueError(f"Cached dataset split is inconsistent: {output}")
        print(f"Reusing full dataset: {output}", flush=True)
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.prepare.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError(f"Dataset preparation is already in progress ({lock}). "
                         "Wait for it to finish before starting another model. "
                         "If preparation was interrupted, remove this lock before retrying.") from None
    os.close(fd)
    try:
        print("Preparing the shared full dataset before training. This first export can take a while.", flush=True)
        summary = prepare(argparse.Namespace(
            recordings=root, output=output, allow_incomplete=False, sessions=sessions,
            max_samples_per_session=None, val_fraction=settings["validation_fraction"],
            test_fraction=0, seed=settings["seed"], dry_run=False,
            storage_mode=settings.get("storage_mode", "linked"),
            reuse_metadata_from=project_path(settings["reuse_metadata_from"])
            if settings.get("reuse_metadata_from") else None,
            source_signature=signature, expected_sessions=expected))
    finally:
        lock.unlink()
    return output


def new_run_path(settings, model_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return project_path(settings["runs"]) / model_name / timestamp
