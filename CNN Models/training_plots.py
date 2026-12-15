"""Updating lab-style training curves and labeled confusion matrices."""

import shutil
import math

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


class TrainingPlots:
    def __init__(self, output, labels, model_name, live=True):
        self.output, self.labels, self.model_name = output, labels, model_name
        self.series = {split: {"epoch": [], "loss": [], "accuracy": []}
                       for split in ("train", "val")}
        self.handles = {}
        self.notebook = False
        if live:
            try:
                from IPython import get_ipython
                self.notebook = getattr(get_ipython(), "kernel", None) is not None
            except ImportError:
                pass
        backend = matplotlib.get_backend().lower()
        self.gui = live and not self.notebook and backend not in {
            "agg", "pdf", "ps", "svg", "cairo", "template"} and "inline" not in backend
        if self.gui:
            plt.ion()
        self.curves, self.axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
        self.curves.suptitle(f"{model_name}: training progress")
        self.lines = {}
        for ax, metric, title in zip(self.axes, ("loss", "accuracy"), ("Binary cross-entropy loss", "Per-action accuracy")):
            ax.set(xlabel="Epoch", ylabel=title)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25)
            for split, color in (("train", "tab:blue"), ("val", "tab:orange")):
                self.lines[split, metric], = ax.plot([], [], color=color, marker=".", label=split)
            ax.legend()
        self.axes[1].set_ylim(0, 1)
        self.axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        self.matrices = None
        print(f"Plots update in {output.resolve()}/training_curves.png; "
              "confusion_matrix.png is saved after each validation epoch.", flush=True)
        if live and not self.gui and not self.notebook:
            print("No graphical display backend: open the saved PNGs to view progress.", flush=True)

    def _display(self, figure, name):
        if self.notebook:
            from IPython.display import display
            if name not in self.handles:
                self.handles[name] = display(figure, display_id=True)
            else:
                self.handles[name].update(figure)
        elif self.gui:
            figure.show()
            figure.canvas.draw_idle()
            figure.canvas.flush_events()
            plt.pause(0.001)

    def _save(self, figure, filename):
        # Replace the completed image so a reader never opens a partial PNG.
        target = self.output / filename
        temporary = target.with_suffix(".tmp.png")
        figure.savefig(temporary, dpi=130)
        temporary.replace(target)

    def update(self, split, epoch, loss, accuracy):
        series = self.series[split]
        for key, value in (("epoch", epoch), ("loss", loss), ("accuracy", accuracy)):
            series[key].append(value)
        for metric in ("loss", "accuracy"):
            self.lines[split, metric].set_data(series["epoch"], series[metric])
        for ax in self.axes:
            ax.relim()
            ax.autoscale_view(scaley=ax is self.axes[0])
            latest = max(max(values["epoch"], default=0) for values in self.series.values())
            ax.set_xlim(0, max(1, math.ceil(latest)))
        self._save(self.curves, "training_curves.png")
        self._display(self.curves, "curves")

    def confusion(self, train, val, epoch):
        train, val = np.asarray(train), np.asarray(val)
        expected_shape = (len(self.labels), 2, 2)
        if train.shape != expected_shape or val.shape != expected_shape:
            raise ValueError("Expected one 2x2 confusion matrix per independent action")
        if self.matrices is None:
            self.matrices, self.matrix_axes = plt.subplots(
                2, len(self.labels), figsize=(15, 8), squeeze=False, layout="constrained")
        self.matrices.suptitle(f"{self.model_name}: epoch {epoch} confusion matrices\n"
                              "Each action: not pressed / pressed; cells show count and row percentage")
        for axes, matrices, split in zip(self.matrix_axes, (train, val), ("Train (during updates)", "Validation")):
            for ax, values, name in zip(axes, matrices, self.labels):
                ax.clear()
                vmax = max(1, values.max())
                ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax)
                ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Not pressed", "Pressed"],
                       yticklabels=["Not pressed", "Pressed"], xlabel="Predicted", ylabel="Actual",
                       title=f"{split}\n{name}")
                for row in range(2):
                    support = values[row].sum()
                    for column in range(2):
                        count = values[row, column]
                        percent = f"{count / support:.0%}" if support else "n/a"
                        ax.text(column, row, f"{count}\n{percent}", ha="center", va="center",
                                color="white" if count > vmax / 2 else "black", fontsize=10)
        self._save(self.matrices, "confusion_matrix.png")
        self._display(self.matrices, "confusion")

    def save_best_confusion(self):
        shutil.copyfile(self.output / "confusion_matrix.png", self.output / "best_confusion_matrix.png")

    def finish(self):
        if self.gui:
            print("Training is complete. Close the plot windows to return to the terminal.", flush=True)
            plt.ioff()
            plt.show(block=True)
        plt.close(self.curves)
        if self.matrices is not None:
            plt.close(self.matrices)


def plot_history(history, output, labels, model_name, live=False):
    """Plot a completed run without retraining or modifying its checkpoint."""
    plots = TrainingPlots(output, labels, model_name, live=live)
    evaluated = [item for item in history if item.get("val") is not None]
    best = min(evaluated, key=lambda item: item["val"]["loss"]) if evaluated else None
    for item in history:
        plots.update("train", item["epoch"], item["train"]["loss"], item["train"]["accuracy"])
        if item.get("val") is None:
            continue
        plots.update("val", item["epoch"], item["val"]["loss"], item["val"]["accuracy"])
        plots.confusion(item["train"]["confusion_matrix"], item["val"]["confusion_matrix"], item["epoch"])
        if item is best:
            plots.save_best_confusion()
    plots.finish()
