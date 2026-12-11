"""Lab-inspired exploratory plots for prepared driving data and saved CNN runs.

Run with the workspace virtual environment; no training or export is performed.
Default paths are relative to the project, regardless of the working directory.
"""

import argparse
from datetime import datetime
import gzip
import html
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image


PROJECT = Path(__file__).resolve().parents[1]
ACTIONS = ["left", "right", "accelerate", "brake"]
COLORS = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green"}


class Report:
    def __init__(self, output):
        self.output = output
        output.mkdir(parents=True, exist_ok=False)
        self.plots = []
        self.notes = []

    def save(self, fig, name, caption):
        target = self.output / f"{name}.png"
        fig.savefig(target, dpi=140, bbox_inches="tight")
        plt.close(fig)
        self.plots.append((target.name, caption))
        print(f"Saved {target.name}", flush=True)

    def note(self, message):
        self.notes.append(message)
        print(message, flush=True)

    def finish(self, summary):
        (self.output / "summary.json").write_text(
            json.dumps({**summary, "notes": self.notes, "plots": self.plots}, indent=2,
                       allow_nan=False) + "\n", encoding="utf-8")
        cards = "\n".join(
            f'<figure><a href="{name}"><img loading="lazy" src="{name}" '
            f'alt="{html.escape(caption)}"></a><figcaption>{html.escape(caption)}</figcaption></figure>'
            for name, caption in self.plots)
        notes = "".join(f"<li>{html.escape(note)}</li>" for note in self.notes)
        page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Driving data visualizations</title><style>
body{{font:16px system-ui;max-width:1250px;margin:32px auto;padding:0 20px;background:#f4f6fa;color:#182335}}
figure{{margin:24px 0;padding:18px;background:white;border-radius:10px}}
img{{width:100%;height:auto}}figcaption{{padding:12px 0;line-height:1.5}}li{{margin:8px 0}}
</style><h1>Driving data visualizations</h1>
<p>{summary['frames']:,} exported frames. Click a plot to open the full image.
PNG figures and CSV tables are saved alongside this report.</p><ul>{notes}</ul>{cards}</html>"""
        (self.output / "index.html").write_text(page, encoding="utf-8")


def read_manifest(root):
    """Read the existing export only; reject malformed multilabel targets."""
    records = []
    with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            labels = row.get("labels")
            if (not isinstance(labels, list) or len(labels) != 4
                    or any(value not in (0, 1) for value in labels)):
                raise ValueError(f"Invalid four-action target at manifest line {line_number}")
            if row.get("split") not in COLORS or not isinstance(row.get("session"), str):
                raise ValueError(f"Invalid split/session at manifest line {line_number}")
            records.append({**row, **dict(zip(ACTIONS, labels))})
    if not records:
        raise ValueError("The manifest contains no frames")
    frame = pd.DataFrame(records)
    for column in ("record_frame", "simulation_time_s"):
        if column not in frame:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["combination"] = [" + ".join(a for a in ACTIONS if row[a]) or "idle"
                            for row in records]
    frame["active_actions"] = frame[ACTIONS].sum(axis=1)
    return frame


def heatmap(report, values, name, title, caption, *, vmin=None, vmax=None, cmap="Blues", fmt=".0f"):
    fig, ax = plt.subplots(figsize=(max(7, len(values.columns) * 0.8),
                                    max(4, len(values.index) * 0.45)), layout="constrained")
    array = values.to_numpy(dtype=float)
    im = ax.imshow(np.ma.masked_invalid(array), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set(xticks=range(len(values.columns)), xticklabels=values.columns,
           yticks=range(len(values.index)), yticklabels=values.index, title=title)
    ax.tick_params(axis="x", rotation=45)
    if array.size <= 120:
        for (row, col), value in np.ndenumerate(array):
            ax.text(col, row, format(value, fmt) if np.isfinite(value) else "n/a",
                    ha="center", va="center", fontsize=8,
                    color="white" if np.isfinite(value) and im.norm(value) > 0.65 else "black")
    fig.colorbar(im, ax=ax)
    report.save(fig, name, caption)


def dataset_plots(frame, report):
    splits = [s for s in COLORS if s in frame["split"].unique()]
    counts = frame.groupby("split")[ACTIONS].sum().reindex(splits)
    rates = counts.div(frame.groupby("split").size().reindex(splits), axis=0)
    counts.to_csv(report.output / "action_counts.csv")
    rates.to_csv(report.output / "action_rates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, values, title in zip(axes, (counts.T, rates.T), ("Action counts", "Action prevalence")):
        values.plot.bar(ax=ax, color=[COLORS[s] for s in splits], rot=0)
        ax.set(title=title, xlabel="Action", ylabel="Frames" if ax is axes[0] else "Fraction of split")
        ax.grid(axis="y", alpha=0.2)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    report.save(fig, "action_balance", "Lab 03/04/05: action distribution and class imbalance. Actions are independent; a frame can count toward several bars.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    frame.groupby("split").size().reindex(splits).plot.bar(ax=axes[0], color=[COLORS[s] for s in splits], rot=0)
    frame.groupby("split")["session"].nunique().reindex(splits).plot.bar(ax=axes[1], color=[COLORS[s] for s in splits], rot=0)
    axes[0].set(title="Frames per split", ylabel="Frames")
    axes[1].set(title="Sessions per split", ylabel="Sessions")
    report.save(fig, "split_sizes", "Frame and session coverage of the saved split assignments. Empty splits have no observations.")

    sessions = frame.groupby(["session", "split"]).agg(
        frames=("session", "size"), first_time=("simulation_time_s", "min"),
        last_time=("simulation_time_s", "max"), **{a: (a, "mean") for a in ACTIONS})
    sessions["observed_span_s"] = sessions["last_time"] - sessions["first_time"]
    sessions.to_csv(report.output / "sessions.csv")
    ordered = sessions.sort_values("frames")
    fig, ax = plt.subplots(figsize=(11, max(4, len(ordered) * 0.32)), layout="constrained")
    ax.barh([f"{s} ({split})" for s, split in ordered.index], ordered["frames"],
            color=[COLORS[split] for _, split in ordered.index])
    ax.set(title="Frames contributed by each session", xlabel="Frames")
    report.save(fig, "session_sizes", "Unequal session sizes can cause a few recordings to dominate training.")
    session_rates = sessions[ACTIONS].copy()
    session_rates.index = [f"{s} ({split})" for s, split in session_rates.index]
    heatmap(report, session_rates, "session_action_rates", "Action prevalence by session",
            "Exact per-session action fractions; compare collection behavior across train and validation.", vmin=0, vmax=1, fmt=".2f")

    combinations = pd.crosstab(frame["combination"], frame["split"]).reindex(columns=splits)
    combinations = combinations.loc[combinations.sum(axis=1).sort_values().index]
    combinations.to_csv(report.output / "action_combinations.csv")
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    combinations.plot.barh(stacked=True, color=[COLORS[s] for s in splits], ax=ax)
    ax.set(title="Recorded action combinations", xlabel="Frames", ylabel="Keys represented by targets")
    report.save(fig, "action_combinations", "Includes idle, steering while accelerating, and simultaneous opposing actions when present in the recorded targets.")
    labels = frame[ACTIONS].to_numpy(dtype=np.int64)
    heatmap(report, pd.DataFrame(labels.T @ labels, index=ACTIONS, columns=ACTIONS),
            "action_cooccurrence", "Action co-occurrence (frames)",
            "Diagonal: frames containing the action. Off-diagonal: frames containing both actions.")
    heatmap(report, frame[ACTIONS].corr(), "action_correlation", "Binary action correlations",
            "Lab 04: Pearson correlation of binary action targets; constant actions have undefined correlation.",
            vmin=-1, vmax=1, cmap="coolwarm", fmt=".2f")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    pd.crosstab(frame["active_actions"], frame["split"]).reindex(
        index=range(5), columns=splits, fill_value=0).plot.bar(ax=ax, color=[COLORS[s] for s in splits], rot=0)
    ax.set(title="Simultaneous actions per frame", xlabel="Number of active actions", ylabel="Frames")
    report.save(fig, "simultaneous_actions", "Shows idle frames, single-key frames, and multi-action examples.")
    overlap = frame.groupby("session")["split"].nunique()
    report.note(f"Session overlap check: {int((overlap > 1).sum())} sessions occur in multiple splits.")


def image_grid(frame, root, report, seed):
    fig, axes = plt.subplots(2, 4, figsize=(15, 8), layout="constrained")
    selected = []
    for action in ACTIONS:
        candidates = frame[frame[action] == 1]
        if not candidates.empty:
            selected.append(candidates.sample(1, random_state=seed).index[0])
    remaining = frame.drop(index=selected)
    selected += remaining.sample(min(8 - len(selected), len(remaining)), random_state=seed).index.tolist()
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, selected):
        row = frame.loc[index]
        try:
            with Image.open(root / row["image"]) as image:
                ax.imshow(image.convert("RGB"))
            ax.set_title(f"{row['split']} | {row['combination']}\n{row['session'][-13:]} frame {row['record_frame']}", fontsize=9)
        except (OSError, KeyError) as exc:
            ax.text(0.1, 0.5, "Image unavailable", transform=ax.transAxes)
            report.note(f"Could not read example image at row {index}: {exc}")
    report.save(fig, "sample_images", "Lab 04: labeled screenshot examples. Selection includes each action when available, then random frames; this grid is not a prevalence estimate.")


def world_features(frame, root, limit, seed, report):
    """Only decompress a bounded random sample; keep whole-manifest counts exact."""
    selected = frame if limit == 0 or limit >= len(frame) else frame.sample(limit, random_state=seed)
    rows = []
    failures = 0
    for number, (index, row) in enumerate(selected.iterrows(), 1):
        try:
            path = root / row["metadata"]
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8") as stream:
                world = json.load(stream)
            car = world.get("car", {})
            features = {key: car.get(key) for key in ("x", "y", "vx", "vy", "steer")}
            features["speed"] = math.hypot(car["vx"], car["vy"]) if all(k in car for k in ("vx", "vy")) else None
            features["collisions"] = world.get("collisions")
            features["objects"] = len(world["world"]["objects"]) if isinstance(world.get("world", {}).get("objects"), list) else None
            for name in ("left", "center", "right"):
                value = world.get("scene", {}).get("labels", {}).get(f"obstacle_{name}")
                features[f"obstacle_{name}"] = int(value) if isinstance(value, bool) else None
            rows.append({"manifest_index": index, **row.to_dict(), **features})
        except (OSError, EOFError, ValueError, KeyError, TypeError):
            failures += 1
        if number % 500 == 0:
            print(f"Read world data {number}/{len(selected)}", flush=True)
    report.note(f"World plots: {len(rows):,} readable frames from {len(selected):,} selected using seed {seed}; {failures} unreadable. Action/split counts use all {len(frame):,} exported frames.")
    return pd.DataFrame(rows)


def world_plots(world, report):
    if world.empty:
        report.note("No readable world metadata: world plots skipped.")
        return
    fields = ["speed", "vx", "vy", "steer", "collisions", "objects"]
    for column in fields + ["x", "y", "obstacle_left", "obstacle_center", "obstacle_right"]:
        world[column] = pd.to_numeric(world[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    world.drop(columns=["labels", "keys_held"], errors="ignore").to_csv(report.output / "world_sample.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for ax, field in zip(axes.flat, fields):
        for split, group in world.groupby("split"):
            values = group[field].dropna()
            if not values.empty:
                ax.hist(values, bins=35, density=True, histtype="step", label=split, color=COLORS[split])
        ax.set(title=field, xlabel="Recorded value (speed: world units/s)", ylabel="Density")
        if ax.has_data():
            ax.legend()
    report.save(fig, "world_distributions", "Lab 02: metadata distributions by split. Collision values are cumulative recorded counters, not collision rates. World data uses the selected sample.")
    numeric = world[fields + ["obstacle_left", "obstacle_center", "obstacle_right"] + ACTIONS]
    heatmap(report, numeric.corr(), "world_correlations", "World features and action correlations",
            "Lab 04: sampled Pearson correlations; association does not establish causation. Blank cells indicate insufficient variation or missing data.",
            vmin=-1, vmax=1, cmap="coolwarm", fmt=".2f")
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    for ax, action in zip(axes, ACTIONS):
        values = [world.loc[world[action] == value, "speed"].dropna().to_numpy() for value in (0, 1)]
        if any(len(v) for v in values):
            ax.boxplot(values, tick_labels=["Not pressed", "Pressed"], showfliers=False)
        ax.set(title=action, ylabel="Speed (world units/s)")
    report.save(fig, "speed_by_action", "Speed by action state in sampled frames. Boxes show quartiles and median; outliers are hidden.")
    obstacles = world[["obstacle_left", "obstacle_center", "obstacle_right"]].mean().to_frame("Fraction present")
    heatmap(report, obstacles, "obstacle_coverage", "Obstacle coverage in sampled frames",
            "Fraction of available scene labels reporting an obstacle in each zone.", vmin=0, vmax=1, fmt=".2f")
    occupied = world.loc[world["x"].notna() & world["y"].notna()]
    if not occupied.empty:
        fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
        im = ax.hexbin(occupied["x"], occupied["y"], gridsize=45, mincnt=1, cmap="viridis")
        fig.colorbar(im, ax=ax, label="Sampled frames")
        ax.set(title="Recorded position coverage across sessions", xlabel="World x", ylabel="World y", aspect="equal")
        report.save(fig, "position_coverage", "Sampled position density. Sessions may use different generated cities; overlapping coordinates do not imply the same road.")
    # Separate sessions and breaks so lines never join unrelated drives or resets.
    session_names = world.groupby("session").size().nlargest(4).index
    fig, axes = plt.subplots(len(session_names), 1, figsize=(12, 3 * len(session_names)), squeeze=False, layout="constrained")
    for ax, session in zip(axes.flat, session_names):
        group = world[world["session"] == session].sort_values("record_frame")
        times = group["simulation_time_s"]
        breaks = (times.diff() <= 0) | (group["record_frame"].diff() != 1)
        speed = group["speed"].copy()
        # Scatter preserves coverage when the default sample has sparse frames.
        ax.scatter(times, speed, s=8, label="Sampled speed")
        for _, segment in group.groupby(breaks.cumsum()):
            if len(segment) > 1:
                ax.plot(segment["simulation_time_s"], segment["speed"], linewidth=0.7)
        ax.set(title=session, xlabel="Simulation time (s)", ylabel="Speed (world units/s)")
        ax.grid(alpha=0.2)
    report.save(fig, "session_speed", "Lab 01/05: speed over simulation time for the four sessions with most sampled frames. Lines connect only consecutive recorded frames.")


def run_plots(runs, report):
    rows = []
    loaded = 0
    for path in sorted(runs.rglob("history.json")):
        relative = path.parent.relative_to(runs)
        slug = "run_" + "_".join(relative.parts)
        try:
            history = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(history, list) or not history:
                raise ValueError("empty or unsupported history")
            config_path = path.parent / "config.json"
            config = json.loads(config_path.read_text()) if config_path.exists() else {}
            if any(not isinstance(item, dict) or "epoch" not in item for item in history):
                raise ValueError("unsupported epoch records")
        except (OSError, ValueError) as exc:
            report.note(f"Skipped run {relative}: {exc}")
            continue
        loaded += 1
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
        for ax, metric in zip(axes, ("loss", "accuracy", "exact_match_accuracy")):
            for split in ("train", "val"):
                points = [(item["epoch"], item[split].get(metric)) for item in history
                          if isinstance(item.get(split), dict) and item[split].get(metric) is not None]
                if points:
                    x, y = zip(*points)
                    ax.plot(x, y, marker="o", label=split, color=COLORS[split])
            ax.set(title=metric.replace("_", " "), xlabel="Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.2)
            if metric != "loss":
                ax.set_ylim(0, 1)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if ax.has_data():
                ax.legend()
        fig.suptitle(str(relative))
        report.save(fig, slug + "_learning", "Lab training curves: validation appears only at epochs actually evaluated. Training metrics were collected while weights changed. Loss weighting can differ between runs.")
        evaluated = [item for item in history if isinstance(item.get("val"), dict)]
        if not evaluated:
            report.note(f"Run {relative} has training history but no saved validation metrics.")
            continue
        final = evaluated[-1]
        variants = {"fixed_0.5": final["val"]}
        if isinstance(final["val"].get("calibrated"), dict):
            variants["calibrated"] = final["val"]["calibrated"]
        for variant, metrics in variants.items():
            per_action = pd.DataFrame(metrics.get("per_class", {})).T
            if not per_action.empty:
                heatmap(report, per_action.reindex(index=ACTIONS, columns=["precision", "recall", "f1", "accuracy"]),
                        slug + "_" + variant + "_scores", f"{relative}: validation ({variant})",
                        "Lab 05: per-action scores expose rare-action failures hidden by overall accuracy. Calibrated scores use the validation data that tuned thresholds, not an independent test.",
                        vmin=0, vmax=1, fmt=".2f")
                for action, scores in per_action.iterrows():
                    rows.append({"run": str(relative), "dataset": config.get("data", "unknown"),
                                 "epoch": final["epoch"], "variant": variant, "action": action,
                                 **scores.to_dict()})
            matrix = np.asarray(metrics.get("confusion_matrix", []))
            if matrix.shape == (4, 2, 2):
                fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
                for ax, action, cm in zip(axes, ACTIONS, matrix):
                    support = cm.sum(axis=1, keepdims=True)
                    normalized = np.divide(cm, support, out=np.zeros((2, 2)), where=support != 0)
                    ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
                    ax.set(title=action, xticks=[0, 1], yticks=[0, 1],
                           xticklabels=["Off", "On"], yticklabels=["Off", "On"], xlabel="Predicted", ylabel="Actual")
                    for (i, j), count in np.ndenumerate(cm):
                        percent = f"{normalized[i,j]:.0%}" if support[i, 0] else "n/a"
                        ax.text(j, i, f"{count:,}\n{percent}", ha="center", va="center",
                                color="white" if normalized[i, j] > 0.5 else "black")
                fig.suptitle(f"{relative}: validation {variant}, epoch {final['epoch']}")
                report.save(fig, slug + "_" + variant + "_confusion", "Lab 04/05: four independent binary confusion matrices, annotated with counts and actual-row percentages. Calibrated results are tuning scores.")
        thresholds = final["val"].get("prediction_thresholds")
        if thresholds:
            fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
            ax.bar(ACTIONS, [thresholds.get(a, np.nan) for a in ACTIONS])
            ax.axhline(0.5, linestyle="--", color="gray", label="Fixed threshold 0.5")
            ax.set(title=f"{relative}: tuned thresholds", ylabel="Probability threshold", ylim=(0, 1))
            ax.legend()
            report.save(fig, slug + "_thresholds", "Per-action thresholds tuned on validation F1. An independent test is needed to estimate generalization after tuning.")
    if rows:
        scores = pd.DataFrame(rows)
        scores.to_csv(report.output / "run_action_metrics.csv", index=False)
        fixed = scores[scores["variant"] == "fixed_0.5"].pivot(index="run", columns="action", values="f1")
        heatmap(report, fixed.reindex(columns=ACTIONS), "run_f1_comparison", "Saved validation F1 by run (fixed 0.5)",
                "Descriptive comparison of saved runs. Consult run_action_metrics.csv for dataset paths; different datasets or training settings prevent a controlled architecture comparison.", vmin=0, vmax=1, fmt=".2f")
    report.note(f"Read {loaded} saved training histories. No models were trained or checkpoints loaded.")
    return loaded


def main(argv=None):
    settings = json.loads((Path(__file__).with_name("training_config.json")).read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / settings["data"], help="Existing version 3 export")
    parser.add_argument("--runs", type=Path, default=PROJECT / settings["runs"], help="Saved CNN runs to inspect recursively")
    parser.add_argument("--output", type=Path, help="New report directory (must not already exist)")
    parser.add_argument("--metadata-samples", type=int, default=2000, help="Random world frames to read; 0 reads every exported world file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-world", action="store_true", help="Only manifest, example images, and saved training results")
    args = parser.parse_args(argv)
    if args.metadata_samples < 0:
        parser.error("--metadata-samples must be zero or positive")
    try:
        summary = json.loads((args.data / "summary.json").read_text())
        if summary.get("dataset_version") != 3 or summary.get("label_names") != ACTIONS:
            raise ValueError("Expected a version 3 export with left/right/accelerate/brake labels")
        frame = read_manifest(args.data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = args.output or PROJECT / "visualizations" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if output.exists():
        parser.error(f"Output already exists: {output}; choose a new directory")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    report = Report(output)
    report.note(f"Data: {args.data.resolve()}. Scope: existing exported frames, not excluded or unprocessed recordings.")
    report.note("Inspired by Labs 01–05: distributions, correlations, image grids, time series, learning curves, and multilabel confusion matrices.")
    dataset_plots(frame, report)
    image_grid(frame, args.data, report, args.seed)
    if not args.skip_world:
        world_plots(world_features(frame, args.data, args.metadata_samples, args.seed, report), report)
    loaded = run_plots(args.runs, report)
    report.finish({"frames": len(frame), "sessions": int(frame["session"].nunique()),
                   "splits": {str(k): int(v) for k, v in frame.groupby("split").size().items()},
                   "data": str(args.data.resolve()), "runs": str(args.runs.resolve()),
                   "metadata_samples_requested": args.metadata_samples, "seed": args.seed,
                   "saved_run_histories": loaded})
    print(f"\nCreated {len(report.plots)} graphs. Open {output.resolve() / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
