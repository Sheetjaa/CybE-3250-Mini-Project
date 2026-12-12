"""Prepare Freeway-Drift screenshots with independent action targets.

Run from any directory: python process_recordings.py --help
Only Pillow is needed for preprocessing; PyTorch is needed by get_dataloaders().
"""

import argparse
from collections import Counter
import errno
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile

from PIL import Image

from world_metadata import WorldSchema, observation_metadata
from training_progress import Progress, stage


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_VERSION = 3
LABEL_NAMES = ["left", "right", "accelerate", "brake"]
ACTION_KEYS = ["a", "d", "w", "s"]
ALIASES = {"up": "w", "down": "s", "left": "a", "right": "d"}


def label_for_keys(keys):
    """Return four independent 0/1 targets, or None for unrepresented keys.

    Simultaneous actions set multiple targets. Idle sets all four to zero.
    Handbrake/unknown keys are excluded because the model cannot predict them.
    """
    canonical = {ALIASES.get(key, key) for key in keys}
    if not canonical.issubset(ACTION_KEYS):
        return None
    return [int(key in canonical) for key in ACTION_KEYS]


def read_rows(path, allow_incomplete=False):
    """Stream JSONL, optionally recovering complete rows from an interrupted gzip."""
    opener = gzip.open if path.suffix == ".gz" else open
    line_number = 0
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if allow_incomplete and not line.endswith("\n"):
                        print(f"Warning: ignored partial final row in {path}", file=sys.stderr)
                        return
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from None
                if not isinstance(row, dict):
                    raise ValueError(f"Expected an object in {path}:{line_number}")
                yield line_number, row
    except EOFError:
        if not allow_incomplete:
            raise ValueError(f"Truncated gzip: {path}; use --allow-incomplete to recover rows") from None
        print(f"Warning: recovered {line_number} complete rows from truncated {path}", file=sys.stderr)


def session_is_usable(metadata):
    recovery = metadata.get("recovery", {})
    return metadata.get("completed") is True or (
        recovery.get("status") in {"verified_prefix", "verified_snapshots"}
        and recovery.get("training_ready") is True)


def session_metadata_path(session):
    recovered = session / "session.recovered.json"
    return recovered if recovered.is_file() else session / "session.json"


def recording_paths(root):
    """Prefer an explicitly verified recovery artifact; leave originals intact."""
    paths = sorted(root.rglob("frames.jsonl.gz"))
    paths += sorted(p for p in root.rglob("frames.jsonl") if not p.with_suffix(".jsonl.gz").exists())
    selected = []
    for path in paths:
        metadata_path = session_metadata_path(path.parent)
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("recovery", {}).get("status") in {"verified_prefix", "verified_snapshots"}:
                filename = metadata["recovery"].get("frames_file")
                if filename != "frames.recovered.jsonl.gz":
                    raise ValueError(f"Invalid recovery artifact in {metadata_path}")
                path = path.parent / filename
                if not path.is_file():
                    raise ValueError(f"Missing verified recovery artifact: {path}")
        selected.append(path)
    return selected


def recording_signature(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "frames_file": path.name}


def collect_samples(root, allow_incomplete, session_names=None):
    sessions = []
    skipped = Counter()
    sources = {}
    paths = recording_paths(root)
    if session_names is not None:
        requested = set(session_names)
        paths = [p for p in paths if p.parent.relative_to(root).as_posix() in requested]
        missing = requested - {p.parent.relative_to(root).as_posix() for p in paths}
        if missing:
            raise ValueError(f"Recordings not found: {', '.join(sorted(missing))}")
    if not paths:
        raise ValueError(f"No frames.jsonl[.gz] recordings found under {root}")
    for path in paths:
        session = path.parent
        metadata = {}
        metadata_path = session_metadata_path(session)
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("completed") is False and not session_is_usable(metadata) and not allow_incomplete:
                skipped["incomplete_sessions"] += 1
                print(f"Warning: skipping unfinished recording {session.name}", file=sys.stderr)
                continue
        signature = recording_signature(path)
        samples = []
        seen = set()
        reporter = Progress(f"Scanning recording {session.name}", metadata.get("frame_count"), unit="rows")
        for line_number, row in read_rows(path, allow_incomplete):
            reporter.update(line_number)
            image = row.get("image")
            if not image:
                skipped["rows_without_image"] += 1
                continue
            if not isinstance(image, str):
                raise ValueError(f"Invalid image path in {path}:{line_number}")
            source = (session / image).resolve()
            if not source.is_relative_to(session.resolve()):
                raise ValueError(f"Image path escapes recording: {source}")
            if source in seen:
                skipped["duplicate_images"] += 1
                continue
            seen.add(source)
            if not source.is_file():
                skipped["missing_images"] += 1
                continue
            keys = row.get("keys_held")
            if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
                raise ValueError(f"Missing/invalid keys_held in {path}:{line_number}")
            label = label_for_keys(keys)
            if label is None:
                skipped["unsupported_keys:" + "+".join(sorted(set(keys))) ] += 1
                continue
            observation_metadata(row)  # Fail clearly on image-only/old recordings.
            samples.append(dict(source=str(source), labels=label, keys_held=keys,
                                recording=str(path), row_number=line_number,
                                record_frame=row.get("record_frame"),
                                simulation_time_s=row.get("simulation_time_s")))
        if samples:
            name = session.relative_to(root).as_posix()
            sessions.append((name, samples))
            sources[name] = signature
        reporter.finish()
        print(f"Found {len(samples)} usable labeled frames in {session.name}", flush=True)
    if not sessions:
        raise ValueError("No labeled screenshots found. Check recordings and keys_held.")
    return sessions, skipped, sources


def split_sessions(sessions, val_fraction, test_fraction, seed):
    """Keep entire recordings together so neighboring frames cannot leak."""
    sessions = list(sessions)
    random.Random(seed).shuffle(sessions)
    n = len(sessions)
    n_val = max(1, round(n * val_fraction)) if val_fraction else 0
    n_test = max(1, round(n * test_fraction)) if test_fraction else 0
    if n_val + n_test >= n:
        raise ValueError(
            f"Found {n} usable recording(s); need more recordings for these splits. "
            "Use --allow-incomplete to include interrupted sessions, or set "
            "--val-fraction 0 / --test-fraction 0 for splits you do not need.")
    return {"val": sessions[:n_val], "test": sessions[n_val:n_val+n_test],
            "train": sessions[n_val+n_test:]}


def reusable_metadata(export, recordings_root):
    """Find metadata whose original recording still matches its saved signature."""
    if export is None:
        return {}
    export = Path(export).resolve()
    if not export.is_dir():
        print(f"No previous export at {export}; metadata will be created as needed.", flush=True)
        return {}
    signature_path = export / "full_run_sources.json"
    if not signature_path.is_file():
        print(f"No source signatures in {export}; metadata will be created from the recordings.", flush=True)
        return {}
    with stage(f"Finding reusable metadata in {export}"):
        summary = json.loads((export / "summary.json").read_text())
        signature = json.loads(signature_path.read_text())
        if (summary.get("dataset_version") != DATASET_VERSION or
                summary.get("target_type") != "multilabel" or summary.get("label_names") != LABEL_NAMES or
                signature.get("recordings_root") != str(recordings_root.resolve())):
            raise ValueError(f"Cannot reuse incompatible metadata from {export}")
        valid_recordings = set()
        for recording in recording_paths(recordings_root):
            name = recording.parent.relative_to(recordings_root).as_posix()
            saved = signature.get("sources", {}).get(name, {})
            current = recording_signature(recording)
            if current == {"frames_file": "frames.jsonl.gz", **saved}:
                valid_recordings.add(str(recording.resolve()))
        total = sum(info["samples"] for info in summary["splits"].values())
        reporter = Progress("Indexing reusable metadata", total, every=5000, unit="frames")
        result = {}
        with (export / "manifest.jsonl").open(encoding="utf-8") as stream:
            for index, line in enumerate(stream, 1):
                sample = json.loads(line)
                reporter.update(index)
                if sample["recording"] not in valid_recordings:
                    continue
                metadata = export / sample["metadata"]
                if not metadata.is_file():
                    raise ValueError(f"Missing reusable metadata file: {metadata}")
                key = (sample["recording"], sample["row_number"], sample["source"], tuple(sample["keys_held"]))
                result[key] = metadata.resolve()
        reporter.finish()
        print(f"Reusable metadata: {len(result)} unchanged frames", flush=True)
        return result


def link_or_reference(source, target, relative):
    """Use an existing file's blocks/inode; never silently copy on link failure."""
    try:
        os.link(source, target)
        return relative.as_posix()
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        # A reference also avoids duplication when storage cannot support links.
        return str(Path(source).resolve())


def prepare(args):
    root = args.recordings.resolve()
    output = args.output.resolve()
    if output == root or root.is_relative_to(output) or output.is_relative_to(root):
        raise ValueError("Output must be separate from the recordings directory")
    if output.exists():
        raise ValueError(f"Output already exists: {output}; choose a new --output directory")
    sessions, skipped, sources = collect_samples(root, args.allow_incomplete, getattr(args, "sessions", None))
    limit = getattr(args, "max_samples_per_session", None)
    if limit is not None:
        if limit < 1:
            raise ValueError("max_samples_per_session must be positive")
        rng = random.Random(args.seed)
        sessions = [(name, sorted(rng.sample(samples, min(limit, len(samples))),
                                  key=lambda sample: sample["row_number"]))
                    for name, samples in sessions]
    splits = split_sessions(sessions, args.val_fraction, args.test_fraction, args.seed)
    summary = dict(label_names=LABEL_NAMES,
                   dataset_version=DATASET_VERSION, target_type="multilabel", metadata_schema="metadata_schema.json",
                   label_to_idx={name: i for i, name in enumerate(LABEL_NAMES)},
                   image_size=[224, 224], normalization_mean=[0.485, 0.456, 0.406],
                   normalization_std=[0.229, 0.224, 0.225], seed=args.seed,
                   recordings_root=str(root), skipped=dict(skipped), splits={})
    summary["max_samples_per_session"] = limit
    for split, groups in splits.items():
        count = sum(len(samples) for _, samples in groups)
        counts = [sum(sample["labels"][i] for _, samples in groups for sample in samples)
                  for i in range(len(LABEL_NAMES))]
        summary["splits"][split] = dict(
            sessions=[name for name, _ in groups], samples=count,
            positive_counts=dict(zip(LABEL_NAMES, counts)),
            negative_counts={name: count - counts[i] for i, name in enumerate(LABEL_NAMES)})
    print(json.dumps(summary, indent=2))
    for split, info in summary["splits"].items():
        if info["samples"]:
            absent = [name for name, count in info["positive_counts"].items() if not count]
            if absent:
                print(f"Warning: {split} has no examples for {', '.join(absent)}", file=sys.stderr)
    expected = getattr(args, "expected_sessions", None)
    if expected is not None and any(summary["splits"][split]["sessions"] != names for split, names in expected.items()):
        raise ValueError("Some selected sessions have no usable labeled frames; review the split before exporting")
    if args.dry_run:
        return summary

    storage = getattr(args, "storage_mode", "linked")
    reusable = reusable_metadata(getattr(args, "reuse_metadata_from", None), root) if storage == "linked" else {}
    summary["storage_mode"] = storage
    summary["metadata_reused"] = 0
    summary["metadata_created"] = 0
    print(f"Export storage: {storage}; existing files will "
          f"{'be linked without copying their data' if storage == 'linked' else 'be copied'}.", flush=True)

    # Publish only a complete export; failures leave the source and output intact.
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    schema = WorldSchema()
    try:
        with (staging / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for split, groups in splits.items():
                (staging / split).mkdir(parents=True)
                index = 0
                for session, samples in groups:
                    reporter = Progress(f"Reading {session} for {split} export", unit="rows")
                    selected = {sample["row_number"]: sample for sample in samples}
                    for line_number, row in read_rows(Path(samples[0]["recording"]), args.allow_incomplete):
                        reporter.update(line_number)
                        if line_number not in selected:
                            continue
                        sample = selected.pop(line_number)
                        if (row.get("keys_held") != sample["keys_held"] or
                                (Path(sample["recording"]).parent / row.get("image", "")).resolve()
                                != Path(sample["source"])):
                            raise ValueError("Recording changed during export; finish recording and retry")
                        metadata = observation_metadata(row)
                        if split == "train":
                            schema.observe(metadata)
                        relative = Path(split) / f"{index:08d}.png"
                        metadata_path = relative.with_suffix(".json.gz")
                        image_reference = relative.as_posix()
                        metadata_reference = metadata_path.as_posix()
                        try:
                            with Image.open(sample["source"]) as image:
                                if storage == "linked":
                                    image.verify()
                                else:
                                    image.convert("RGB").save(staging / relative, compress_level=1)
                        except (OSError, ValueError) as exc:
                            if isinstance(exc, OSError) and exc.errno in (errno.EDQUOT, errno.ENOSPC):
                                raise
                            raise ValueError(f"Cannot process {sample['source']}: {exc}") from exc
                        if storage == "linked":
                            image_reference = link_or_reference(sample["source"], staging / relative, relative)
                        key = (sample["recording"], sample["row_number"], sample["source"], tuple(sample["keys_held"]))
                        if key in reusable:
                            metadata_reference = link_or_reference(reusable[key], staging / metadata_path, metadata_path)
                            summary["metadata_reused"] += 1
                        else:
                            with gzip.open(staging / metadata_path, "wt", encoding="utf-8") as stream:
                                json.dump(metadata, stream, separators=(",", ":"), allow_nan=False)
                            summary["metadata_created"] += 1
                        manifest.write(json.dumps(dict(sample, session=session, split=split,
                                                       image=image_reference,
                                                       metadata=metadata_reference)) + "\n")
                        index += 1
                    if selected:
                        raise ValueError("Recording lost rows during export; finish recording and retry")
                    reporter.finish()
                    print(f"Processed {session} -> {split} ({len(samples)} images)", flush=True)
                    print(f"Metadata so far: {summary['metadata_reused']} reused, "
                          f"{summary['metadata_created']} newly written", flush=True)
        with stage("Saving training metadata schema and dataset summary"):
            (staging / "metadata_schema.json").write_text(
                json.dumps(schema.to_dict(), indent=2) + "\n", encoding="utf-8")
            (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            for name, source in sources.items():
                if recording_signature(root / name / source["frames_file"]) != source:
                    raise ValueError(f"Recording {name} changed during export; retry with a stable source")
            signature = getattr(args, "source_signature", None)
            if signature is None:
                signature = {"recordings_root": str(root), "sources": sources}
            (staging / "full_run_sources.json").write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")
            staging.rename(output)
    except BaseException:
        with stage(f"Removing incomplete temporary export {staging.name}"):
            shutil.rmtree(staging)
        raise
    print(f"Dataset saved to {output}")
    return summary


def load_manifest(root):
    """Read the saved lightweight index once; do not open images or world files."""
    groups = {split: [] for split in ("train", "val", "test")}
    reporter = Progress("Loading saved dataset index", every=5000, unit="rows")
    with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            reporter.update(index)
            sample = json.loads(line)
            if sample.get("split") not in groups:
                raise ValueError(f"Invalid split in manifest row {index}")
            if not isinstance(sample.get("metadata"), str) or not isinstance(sample.get("image"), str):
                raise ValueError(f"Missing image/world references in manifest row {index}")
            labels = sample.get("labels")
            if (not isinstance(labels, list) or len(labels) != len(LABEL_NAMES)
                    or any(value not in (0, 1) for value in labels)):
                raise ValueError("Export has no valid four-action targets; re-export the recordings")
            groups[sample["split"]].append(sample)
    reporter.finish()
    return groups


class WorldRecordingDataset:
    """Load image/world data lazily from the saved index when a batch needs it."""

    def __init__(self, root, split, schema, transform, samples=None):
        self.root, self.schema, self.transform = root, schema, transform
        self.samples = samples if samples is not None else load_manifest(root)[split]
        print(f"Loaded {split} index: {len(self.samples)} frames", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(self.root / sample["image"]) as image:
            image = self.transform(image.convert("RGB"))
        with gzip.open(self.root / sample["metadata"], "rt", encoding="utf-8") as stream:
            metadata = self.schema.encode(json.load(stream))
        return image, metadata, sample["labels"]


def get_dataloaders(data_dir=None, batch_size=32, num_workers=0, transform=None, schema=None):
    """Load a multilabel export with the models' normalization.

    Returns train and any nonempty val/test loaders yielding images, metadata, labels.
    Pass transform=model_module.get_transform() to reuse a model's transform.
    """
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from multimodal import collate_world_batch

    root = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "processed_full_actions_recovered"
    if not (root / "summary.json").is_file():
        raise ValueError(f"No dataset summary in {root}; export the recordings first")
    summary = json.loads((root / "summary.json").read_text())
    if (summary.get("dataset_version") != DATASET_VERSION or
            summary.get("target_type") != "multilabel" or summary.get("label_names") != LABEL_NAMES):
        raise ValueError("This export uses the old combined classes. Re-export with independent action targets.")
    if not (root / "metadata_schema.json").is_file():
        raise ValueError(f"No metadata schema in {root}; rerun process_recordings.py into a new output")
    if schema is None:
        schema = WorldSchema.load(root / "metadata_schema.json")
    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    loaders = {}
    indexed = load_manifest(root)
    for split in ("train", "val", "test"):
        if len(indexed[split]) != summary["splits"][split]["samples"]:
            raise ValueError(f"Saved {split} index does not match its summary; the export may be incomplete")
        dataset = WorldRecordingDataset(root, split, schema, transform, samples=indexed[split])
        if not len(dataset):
            continue
        loaders[split] = DataLoader(dataset, batch_size=batch_size,
                                   shuffle=split == "train", num_workers=num_workers,
                                   collate_fn=collate_world_batch)
    if "train" not in loaders:
        raise ValueError(f"No training images found in {root}")
    return loaders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path,
                        default=PROJECT_ROOT / "Freeway-Drift" / "recordings")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "processed_full_actions_recovered")
    parser.add_argument("--val-fraction", type=float, default=1 / 3,
                        help="Fraction of recording sessions for validation (default: 1/3).")
    parser.add_argument("--test-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sessions", nargs="+", help="Only include these recording directory names.")
    parser.add_argument("--max-samples-per-session", type=int,
                        help="Randomly sample at most this many labeled frames per recording.")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Include unfinished sessions and recover complete rows from truncated gzip.")
    parser.add_argument("--dry-run", action="store_true", help="Report counts without writing images.")
    parser.add_argument("--storage-mode", choices=("linked", "copy"), default="linked",
                        help="Link original images instead of duplicating them (default: linked).")
    parser.add_argument("--reuse-metadata-from", type=Path,
                        help="Reuse metadata from an unchanged version 3 export using hard links.")
    args = parser.parse_args()
    if not (0 <= args.val_fraction < 1 and 0 <= args.test_fraction < 1
            and args.val_fraction + args.test_fraction < 1):
        parser.error("Split fractions must be nonnegative and sum to less than 1")
    try:
        prepare(args)
    except OSError as exc:
        if exc.errno in (errno.EDQUOT, errno.ENOSPC):
            parser.exit(1, "Export stopped: storage quota/space exhausted. The incomplete export was removed; "
                        "originals are unchanged. Use --storage-mode linked --reuse-metadata-from PATH "
                        "or free account quota.\n")
        parser.exit(1, f"Error: {exc}\n")
    except ValueError as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
