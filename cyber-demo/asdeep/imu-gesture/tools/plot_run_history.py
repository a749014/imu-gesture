"""Plot a per-epoch training history stored in an asdeep run directory.

What it does:
    Reads ``<run_dir>/metrics.json``, takes its ``history`` list (one record per
    epoch holding ``epoch``, ``train_loss``, ``train_acc`` and
    ``val_macro_f1``) and renders a two-panel figure:
    left = training loss, right = training accuracy vs validation macro-F1.
    The best epoch and the recorded test macro-F1 are drawn as reference lines
    so the overfitting onset stays visible.

Usage:
    python tools/plot_run_history.py runs/features-20261122-113627
    python tools/plot_run_history.py runs/20261120-131814 --out /tmp/m1.png

Arguments:
    run_dir : directory that contains ``metrics.json``; the figure is written
              next to it as ``training_curves.png`` unless ``--out`` is given.
    --out   : optional explicit output path for the PNG.
    --title : optional figure title (defaults to the run directory name).

Returns:
    Nothing. The PNG path is printed to stdout. The script only reads
    ``metrics.json``; it never retrains and never touches model checkpoints.

Example:
    >>> python tools/plot_run_history.py runs/features-20261122-113627
    wrote .../runs/features-20261122-113627/training_curves.png (35 epochs)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: no display needed on the training box
import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)

TRAIN_LOSS_COLOR = "#1f77b4"
TRAIN_ACC_COLOR = "#2ca02c"
VAL_F1_COLOR = "#d62728"
REF_COLOR = "#666666"


def load_metrics(run_dir: Path) -> dict:
    """Load one run's ``metrics.json``.

    Parameters:
        run_dir: directory holding the ``metrics.json`` of a single training run.

    Returns:
        The parsed metrics dictionary (contains at least ``history`` and, for
        fully written runs, ``best_epoch`` / ``test_macro_f1``).

    Example:
        >>> load_metrics(Path("runs/features-20261122-113627"))["best_epoch"]
        11
    """
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise SystemExit(f"metrics.json not found: {metrics_path}")
    with metrics_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def plot_history(metrics: dict, out_path: Path, title: str) -> int:
    """Render the two-panel history figure for one run.

    Parameters:
        metrics: parsed ``metrics.json`` dictionary. ``history`` must be a
            non-empty list; missing per-epoch keys are skipped rather than
            invented (e.g. asdeep never logs ``val_loss``).
        out_path: PNG path to write.
        title: figure title, usually the run directory name.

    Returns:
        Number of epochs that were plotted.

    Example:
        >>> plot_history(load_metrics(run), Path("out.png"), "run-1")
        35
    """
    history = metrics.get("history") or []
    if not history:
        raise SystemExit("metrics.json has no 'history' entries")

    epochs = [int(row.get("epoch", index + 1)) for index, row in enumerate(history)]
    train_loss = [row.get("train_loss") for row in history]
    train_acc = [row.get("train_acc") for row in history]
    val_f1 = [row.get("val_macro_f1") for row in history]

    best_epoch = metrics.get("best_epoch")
    test_f1 = metrics.get("test_macro_f1")

    figure, (ax_loss, ax_score) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)

    # Left panel: cross-entropy on the augmented training set.
    ax_loss.plot(epochs, train_loss, color=TRAIN_LOSS_COLOR, marker="o",
                 markersize=3, linewidth=1.6, label="train loss")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("cross-entropy loss")
    ax_loss.set_title("Training loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(loc="upper right", fontsize=8)

    # Right panel: train accuracy and val macro-F1 share the 0-1 range, but they
    # are DIFFERENT metrics -- the legend says so explicitly.
    ax_score.plot(epochs, train_acc, color=TRAIN_ACC_COLOR, marker="o",
                  markersize=3, linewidth=1.6, label="train accuracy")
    ax_score.plot(epochs, val_f1, color=VAL_F1_COLOR, marker="s", markersize=3,
                  linewidth=1.6, linestyle="--", label="val macro-F1")
    ax_score.set_xlabel("epoch")
    ax_score.set_ylabel("train accuracy / val macro-F1")
    ax_score.set_title("Accuracy and validation macro-F1")
    ax_score.grid(alpha=0.3)
    ax_score.set_ylim(0.0, 1.02)

    if test_f1 is not None:
        ax_score.axhline(test_f1, color=VAL_F1_COLOR, linestyle=":", linewidth=1.2,
                         label=f"test macro-F1 = {test_f1:.4f}")
        ax_score.legend(loc="lower right", fontsize=8)

    # Mark the early-stopping optimum on both panels.
    if best_epoch is not None:
        for axis in (ax_loss, ax_score):
            axis.axvline(best_epoch, color=REF_COLOR, linestyle="--", linewidth=1.1)
        best_text = f"best epoch = {best_epoch}"
        if history and 0 <= int(best_epoch) - 1 < len(history):
            best_value = history[int(best_epoch) - 1].get("val_macro_f1")
            if best_value is not None:
                best_text += f" (val macro-F1 {best_value:.4f})"
        ax_loss.annotate(best_text, xy=(best_epoch, train_loss[-1]),
                         xytext=(4, 10), textcoords="offset points",
                         fontsize=8, color=REF_COLOR)

    figure.suptitle(f"{title} (max {max(val_f1):.4f} val macro-F1)", fontsize=10)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path)
    plt.close(figure)
    return len(history)


def main() -> None:
    """Parse CLI arguments, plot one run and print the written path.

    Example:
        >>> main()  # with sys.argv == ["plot_run_history.py", "runs/abc"]
        wrote runs/abc/training_curves.png (35 epochs)
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="run directory holding metrics.json")
    parser.add_argument("--out", type=Path, default=None, help="output PNG path")
    parser.add_argument("--title", default=None, help="figure title")
    args = parser.parse_args()

    run_dir = args.run_dir
    metrics = load_metrics(run_dir)
    out_path = args.out or (run_dir / "training_curves.png")
    n_epochs = plot_history(metrics, out_path, args.title or run_dir.name)
    print(f"wrote {out_path} ({n_epochs} epochs)")


if __name__ == "__main__":
    main()
