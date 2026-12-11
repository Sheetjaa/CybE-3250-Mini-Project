"""Shared training loop for the four image + world metadata CNNs."""

import argparse
import importlib
import json
import random
import time
from pathlib import Path

import torch
from torch import nn

from training_plots import TrainingPlots
from training_progress import Progress, stage
from training_setup import load_settings, new_run_path, prepared_dataset
from multimodal import move_metadata
from process_recordings import LABEL_NAMES, get_dataloaders
from world_metadata import WorldSchema
from driving_calibration import calibrate_thresholds, positive_weights, prediction_counts


def action_metrics(confusion, exact_matches, samples):
    """Summarize per-action 2x2 matrices: actual rows, predicted columns."""
    per_class = {}
    for index, name in enumerate(LABEL_NAMES):
        tn, fp, fn, tp = confusion[index].flatten().tolist()
        per_class[name] = {"positive_samples": tp + fn, "negative_samples": tn + fp,
                           "accuracy": (tp + tn) / samples,
                           "precision": tp / (tp + fp) if tp + fp else None,
                           "recall": tp / (tp + fn) if tp + fn else None,
                           "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}
    return {"accuracy": float(confusion[:, 0, 0].sum() + confusion[:, 1, 1].sum()) / (samples * len(LABEL_NAMES)),
            "exact_match_accuracy": exact_matches / samples, "samples": samples,
            "per_class": per_class, "confusion_matrix": confusion.tolist()}


def run_epoch(model, loader, device, optimizer=None, *, progress=None, log_every=8,
              pos_weight=None, calibrate=False):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    confusion = torch.zeros(len(LABEL_NAMES), 2, 2, dtype=torch.long)
    samples = exact_matches = 0
    saved_probabilities, saved_targets = [], []
    # Like the labs' ProgressBoard: average recent batches, not the epoch so far.
    plot_boundaries = {max(1, len(loader) // 2), len(loader)} if training else {len(loader)}
    window_loss = window_samples = window_correct = window_steps = 0
    window_x = 0.0
    if pos_weight is not None:
        pos_weight = pos_weight.to(device)
    started = time.monotonic()
    last_log = started
    phase = "train" if training else "val"
    print(f"  {phase}: starting {len(loader)} batches ({len(loader.dataset)} frames)", flush=True)
    with torch.set_grad_enabled(training):
        for step, (images, metadata, labels) in enumerate(loader, 1):
            images, labels = images.to(device), labels.to(device)
            metadata = move_metadata(metadata, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images, metadata)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss; stopping before saving invalid weights")
            if training:
                loss.backward()
                optimizer.step()
            batch_loss = loss.item() * len(labels)
            total_loss += batch_loss
            targets = labels.bool().cpu()
            predictions = (logits.detach().sigmoid() >= 0.5).cpu()
            if calibrate:
                saved_probabilities.append(logits.detach().sigmoid().cpu())
                saved_targets.append(targets)
            window_loss += batch_loss
            window_samples += len(labels)
            window_correct += int((targets == predictions).sum())
            window_steps += 1
            window_x += step / len(loader)
            if progress is not None and step in plot_boundaries:
                fraction = window_x / window_steps if training else 1.0
                progress(fraction, window_loss / window_samples,
                         window_correct / (window_samples * len(LABEL_NAMES)))
                window_loss = window_samples = window_correct = window_steps = 0
                window_x = 0.0
            exact_matches += int((targets == predictions).all(dim=1).sum())
            samples += len(labels)
            offsets = 4 * torch.arange(len(LABEL_NAMES))
            indices = 2 * targets.long() + predictions.long() + offsets
            confusion += torch.bincount(indices.flatten(), minlength=len(LABEL_NAMES) * 4).reshape_as(confusion)
            if step == 1 or step % log_every == 0 or step == len(loader) or time.monotonic()-last_log >= 5:
                count = samples
                accuracy = action_metrics(confusion, exact_matches, samples)["accuracy"]
                last_log = time.monotonic()
                elapsed = last_log - started
                eta = elapsed / step * (len(loader) - step)
                print(f"  {phase} {step}/{len(loader)} ({step/len(loader):.1%}; {samples} frames) "
                      f"loss={total_loss/count:.4f} per-action accuracy={accuracy:.2%} "
                      f"elapsed={elapsed:.1f}s ETA={eta:.0f}s", flush=True)
    if not samples:
        raise ValueError("Cannot evaluate an empty data loader")
    result = {"loss": total_loss / samples, **action_metrics(confusion, exact_matches, samples),
              "seconds": time.monotonic() - started}
    if calibrate:
        probabilities, targets = torch.cat(saved_probabilities), torch.cat(saved_targets)
        thresholds = calibrate_thresholds(probabilities, targets)
        matrix, matches = prediction_counts(probabilities, targets, thresholds)
        result['prediction_thresholds'] = dict(zip(LABEL_NAMES, thresholds))
        result['calibrated'] = action_metrics(matrix, matches, samples)
        result['calibration_note'] = 'Thresholds tuned on validation; calibrated metrics are not independent test metrics'
    return result


def validate_loaders(loaders):
    """Check every pair with visible counts, including when using a cached export."""
    for split, loader in loaders.items():
        reporter = Progress(f"Checking {split} image/world/target pairs", len(loader.dataset), unit="frames")
        for index in range(len(loader.dataset)):
            try:
                loader.dataset[index]
            except Exception as exc:
                raise ValueError(f"Failed checking {split} frame {index+1}/{len(loader.dataset)}: {exc}") from exc
            reporter.update(index + 1)
        reporter.finish()


def fit_then_validate(model, loaders, device, optimizer, epochs, output, plots, *, log_every=8, checkpoint=None,
                      pos_weight=None, calibrate=False):
    """Plot batch-window training means and validate after each epoch, like the labs."""
    history = []
    for epoch in range(1, epochs + 1):
        print(f"Training epoch {epoch}/{epochs}", flush=True)
        train = run_epoch(model, loaders["train"], device, optimizer,
                          progress=lambda fraction, loss, accuracy: plots.update(
                              "train", epoch - 1 + fraction, loss, accuracy), log_every=log_every,
                          pos_weight=pos_weight)
        history.append({"epoch": epoch, "train": train, "val": None})
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        # Retain the current trained weights even if validation fails.
        if checkpoint is not None:
            checkpoint(history[-1])
        print(f"Validation epoch {epoch}/{epochs}", flush=True)
        val = run_epoch(model, loaders["val"], device, log_every=log_every,
                        pos_weight=pos_weight, calibrate=calibrate and epoch == epochs)
        history[-1]["val"] = val
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        plots.update("val", epoch, val["loss"], val["accuracy"])
        with stage("Saving training/validation confusion graphs"):
            plots.confusion(train["confusion_matrix"], val["confusion_matrix"], epoch)
        if checkpoint is not None:
            checkpoint(history[-1])
        print(f"Epoch {epoch}: train loss {train['loss']:.4f}, "
              f"per-action accuracy {train['accuracy']:.2%}; "
              f"validation loss {val['loss']:.4f}, per-action accuracy {val['accuracy']:.2%}, "
              f"exact match {val['exact_match_accuracy']:.2%}", flush=True)
    if calibrate:
        (output / 'thresholds.json').write_text(json.dumps(val['prediction_thresholds'], indent=2) + '\n')
        print(f"Calibrated action thresholds: {val['prediction_thresholds']}", flush=True)
        for name, metrics in val['calibrated']['per_class'].items():
            print(f"  {name}: {metrics}", flush=True)
        print(val['calibration_note'], flush=True)
    return history


def training_device(requested="auto"):
    """Prefer CUDA automatically; an explicit CUDA request must not fall back."""
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def main(model_name="efficientnet_b0", argv=None):
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        help="Prepared dataset to train on; no data processing is run.")
    parser.add_argument("--output", type=Path, help="Run folder; defaults to a fresh timestamped folder per model.")
    parser.add_argument("--epochs", type=int, default=settings["epochs"])
    parser.add_argument("--batch-size", type=int, default=settings["batch_size"])
    parser.add_argument("--lr", type=float, default=settings["learning_rate"])
    parser.add_argument("--seed", type=int, default=settings["seed"])
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="Training and validation device; auto prefers the NVIDIA GPU.")
    parser.add_argument("--threads", type=int, default=settings["threads"])
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=settings["pretrained"])
    parser.add_argument("--live-plots", action=argparse.BooleanOptionalAction, default=settings["live_plots"],
                        help="Display updating plots in notebooks or a graphical Python session; PNGs are always saved.")
    parser.add_argument("--log-every", type=int, default=settings["log_every"],
                        help="Print cumulative loss/accuracy every N batches; plots use two training windows per epoch.")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.threads, args.log_every) < 1 or args.lr <= 0:
        parser.error("Epochs, batch size, threads, log interval and learning rate must be positive")
    if args.output is None:
        args.output = new_run_path(settings, model_name)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}; choose a new --output")
    device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)
    print(f"Starting {model_name}: {args.epochs} epochs, batch size {args.batch_size}", flush=True)
    print(f"Results will be saved to {args.output.resolve()}", flush=True)
    try:
        args.data = prepared_dataset(settings, args.data)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot start training: {exc}\n")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    with stage(f"Loading {model_name} definition and metadata schema"):
        model_module = importlib.import_module(model_name)
        schema = WorldSchema.load(args.data / "metadata_schema.json")
        if model_name == 'efficientnet_b0':
            schema = schema.driving_schema()
    with stage(f"Loading saved dataset index from {args.data}"):
        loaders = get_dataloaders(args.data, batch_size=args.batch_size,
                                  transform=model_module.get_transform(), schema=schema)
    if "val" not in loaders:
        parser.error("A nonempty validation split is required")
    weights = "pretrained ImageNet weights (downloaded if not cached)" if args.pretrained else "random weights"
    with stage(f"Building {model_name} with {weights}"):
        model = model_module.build_model(pretrained=args.pretrained, metadata_schema=schema).to(device)
    with stage("Creating AdamW optimizer"):
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    summary = json.loads((args.data / "summary.json").read_text())
    train_info, val_info = summary["splits"]["train"], summary["splits"]["val"]
    pos_weight = None
    if model_name == 'efficientnet_b0':
        pos_weight = positive_weights([sample['labels'] for sample in loaders['train'].dataset.samples])
        print(f'Train-only positive loss weights: {dict(zip(LABEL_NAMES, pos_weight.tolist()))}', flush=True)
    majority = {name: int(train_info["positive_counts"][name] >= train_info["samples"] / 2)
                for name in LABEL_NAMES}
    baseline = sum(val_info["positive_counts"][name] if majority[name]
                   else val_info["negative_counts"][name] for name in LABEL_NAMES)
    baseline /= val_info["samples"] * len(LABEL_NAMES)
    args.output.mkdir(parents=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(model_name=model_name, device=str(device), torch_version=str(torch.__version__), dataset=summary,
                  target_type="multilabel", prediction_threshold=0.5, validation_schedule="each_epoch",
                  majority_action_targets=majority, validation_majority_baseline=baseline)
    if pos_weight is not None:
        config.update(positive_loss_weights=dict(zip(LABEL_NAMES, pos_weight.tolist())),
                      metadata_excluded_paths=schema.to_dict()['excluded_paths'],
                      threshold_calibration='per-action validation F1, grid 0.05 to 0.95')
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Device: {device}; pretrained: {args.pretrained}; "
          f"validation per-action majority baseline: {baseline:.2%}", flush=True)
    plots = TrainingPlots(args.output, LABEL_NAMES, model_name, live=args.live_plots)

    def save_final(entry):
        config['prediction_thresholds'] = (entry.get('val') or {}).get(
            'prediction_thresholds', dict.fromkeys(LABEL_NAMES, 0.5))
        (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        with stage(f"Saving trained checkpoint to {args.output / 'final.pt'}"):
            temporary = args.output / "final.tmp.pt"
            try:
                torch.save({"model_state": model.state_dict(), "metadata_schema": model.metadata_schema,
                            "label_names": LABEL_NAMES, "model_name": model_name,
                            "target_type": "multilabel", "prediction_threshold": 0.5,
                            "prediction_thresholds": config['prediction_thresholds'],
                            "epoch": entry["epoch"], "metrics": entry, "config": config,
                            "validation_schedule": "each_epoch",
                            "optimizer_state": optimizer.state_dict()}, temporary)
                temporary.replace(args.output / "final.pt")
            finally:
                temporary.unlink(missing_ok=True)

    fit_then_validate(model, loaders, device, optimizer, args.epochs, args.output,
                      plots, log_every=args.log_every, checkpoint=save_final,
                      pos_weight=pos_weight, calibrate=model_name == 'efficientnet_b0')
    print(f"Saved trained checkpoint and metrics to {args.output.resolve()}", flush=True)
    plots.finish()


if __name__ == "__main__":
    main()
