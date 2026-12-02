"""Prepare Freeway-Drift screenshots for the six-class CNN models.

Run from any directory: python process_recordings.py --help
Only Pillow is needed for preprocessing; PyTorch is needed by get_dataloaders().
"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile

from PIL import Image

from world_metadata import WorldSchema, observation_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Preserve label_names from best_keypress_model.pt. Folder prefixes ensure that
# torchvision ImageFolder uses this same order, even when a class has no images.
LABEL_NAMES = ["left", "right", "accelerate", "brake",
               "left+accelerate", "right+accelerate"]
CLASS_FOLDERS = [f"{i}_{name}" for i, name in enumerate(LABEL_NAMES)]
KEY_CLASSES = {frozenset(keys): i for i, keys in enumerate(
    [("a",), ("d",), ("w",), ("s",), ("a", "w"), ("d", "w")])}
ALIASES = {"up": "w", "down": "s", "left": "a", "right": "d"}


def label_for_keys(keys):
    """Return an exact six-class match, or None for unsupported combinations."""
    return KEY_CLASSES.get(frozenset(ALIASES.get(key, key) for key in keys))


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


def collect_samples(root, allow_incomplete):
    sessions = []
    skipped = Counter()
    paths = sorted(root.rglob("frames.jsonl.gz"))
    paths += sorted(p for p in root.rglob("frames.jsonl")
                    if not p.with_suffix(".jsonl.gz").exists())
    if not paths:
        raise ValueError(f"No frames.jsonl[.gz] recordings found under {root}")
    for path in paths:
        session = path.parent
        metadata_path = session / "session.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("completed") is False and not allow_incomplete:
                skipped["incomplete_sessions"] += 1
                print(f"Warning: skipping unfinished recording {session.name}", file=sys.stderr)
                continue
        samples = []
        seen = set()
        for line_number, row in read_rows(path, allow_incomplete):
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
            samples.append(dict(source=str(source), label=label, keys_held=keys,
                                recording=str(path), row_number=line_number,
                                record_frame=row.get("record_frame"),
                                simulation_time_s=row.get("simulation_time_s")))
        if samples:
            sessions.append((session.relative_to(root).as_posix(), samples))
    if not sessions:
        raise ValueError("No labeled screenshots found. Check recordings and keys_held.")
    return sessions, skipped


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


def prepare(args):
    root = args.recordings.resolve()
    output = args.output.resolve()
    if output == root or root.is_relative_to(output) or output.is_relative_to(root):
        raise ValueError("Output must be separate from the recordings directory")
    if output.exists():
        raise ValueError(f"Output already exists: {output}; choose a new --output directory")
    sessions, skipped = collect_samples(root, args.allow_incomplete)
    splits = split_sessions(sessions, args.val_fraction, args.test_fraction, args.seed)
    summary = dict(label_names=LABEL_NAMES,
                   dataset_version=2, metadata_schema="metadata_schema.json",
                   class_to_idx=dict(zip(CLASS_FOLDERS, range(len(LABEL_NAMES)))),
                   image_size=[224, 224], normalization_mean=[0.485, 0.456, 0.406],
                   normalization_std=[0.229, 0.224, 0.225], seed=args.seed,
                   recordings_root=str(root), skipped=dict(skipped), splits={})
    for split, groups in splits.items():
        counts = Counter(sample["label"] for _, samples in groups for sample in samples)
        summary["splits"][split] = dict(
            sessions=[name for name, _ in groups], samples=sum(counts.values()),
            class_counts={name: counts[i] for i, name in enumerate(LABEL_NAMES)})
    print(json.dumps(summary, indent=2))
    for split, info in summary["splits"].items():
        if info["samples"]:
            absent = [name for name, count in info["class_counts"].items() if not count]
            if absent:
                print(f"Warning: {split} has no examples for {', '.join(absent)}", file=sys.stderr)
    if args.dry_run:
        return summary

    # Publish only a complete export; failures leave the source and output intact.
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    schema = WorldSchema()
    try:
        with (staging / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for split, groups in splits.items():
                for folder in CLASS_FOLDERS:
                    (staging / split / folder).mkdir(parents=True)
                index = 0
                for session, samples in groups:
                    selected = {sample["row_number"]: sample for sample in samples}
                    for line_number, row in read_rows(Path(samples[0]["recording"]), args.allow_incomplete):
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
                        relative = Path(split) / CLASS_FOLDERS[sample["label"]] / f"{index:08d}.png"
                        metadata_path = relative.with_suffix(".json.gz")
                        try:
                            with Image.open(sample["source"]) as image:
                                image.convert("RGB").resize(
                                    (224, 224), Image.Resampling.BILINEAR
                                ).save(staging / relative)
                        except (OSError, ValueError) as exc:
                            raise ValueError(f"Cannot process {sample['source']}: {exc}") from exc
                        with gzip.open(staging / metadata_path, "wt", encoding="utf-8") as stream:
                            json.dump(metadata, stream, separators=(",", ":"), allow_nan=False)
                        manifest.write(json.dumps(dict(sample, session=session, split=split,
                                                       image=relative.as_posix(),
                                                       metadata=metadata_path.as_posix())) + "\n")
                        index += 1
                    if selected:
                        raise ValueError("Recording lost rows during export; finish recording and retry")
                    print(f"Processed {session} -> {split} ({len(samples)} images)", flush=True)
        (staging / "metadata_schema.json").write_text(
            json.dumps(schema.to_dict(), indent=2) + "\n", encoding="utf-8")
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    print(f"Dataset saved to {output}")
    return summary


class WorldRecordingDataset:
    """Read an image and its matching complete metadata from a version 2 export."""

    def __init__(self, root, split, schema, transform):
        self.root, self.schema, self.transform = root, schema, transform
        self.samples = []
        with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                sample = json.loads(line)
                if sample["split"] == split:
                    if "metadata" not in sample:
                        raise ValueError("Export has no world metadata; rerun process_recordings.py")
                    self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(self.root / sample["image"]) as image:
            image = self.transform(image.convert("RGB"))
        with gzip.open(self.root / sample["metadata"], "rt", encoding="utf-8") as stream:
            metadata = self.schema.encode(json.load(stream))
        return image, metadata, sample["label"]


def get_dataloaders(data_dir=None, batch_size=32, num_workers=0, transform=None):
    """Load an export with fixed class indices and the models' normalization.

    Returns train and any nonempty val/test loaders yielding images, metadata, labels.
    Pass transform=model_module.get_transform() to reuse a model's transform.
    """
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from multimodal import collate_world_batch

    root = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "processed_recordings"
    if not (root / "metadata_schema.json").is_file():
        raise ValueError(f"No metadata schema in {root}; rerun process_recordings.py into a new output")
    schema = WorldSchema.load(root / "metadata_schema.json")
    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    loaders = {}
    for split in ("train", "val", "test"):
        dataset = WorldRecordingDataset(root, split, schema, transform)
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
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "processed_recordings")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="Fraction of recording sessions for validation (default: 0.2).")
    parser.add_argument("--test-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Include unfinished sessions and recover complete rows from truncated gzip.")
    parser.add_argument("--dry-run", action="store_true", help="Report counts without writing images.")
    args = parser.parse_args()
    if not (0 <= args.val_fraction < 1 and 0 <= args.test_fraction < 1
            and args.val_fraction + args.test_fraction < 1):
        parser.error("Split fractions must be nonnegative and sum to less than 1")
    try:
        prepare(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
