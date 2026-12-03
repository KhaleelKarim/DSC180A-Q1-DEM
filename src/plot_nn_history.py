"""
plot_nn_history.py -- Training/validation loss curves for a trained network run.

    python src/plot_nn_history.py --run nn_v1          # -> results/nn/nn_v1_training_curves.png

Reads models/neural_network/<run>/history.csv (written every epoch by train_nn.py).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import nn_common as nc  # noqa: E402

# Light-mode reference palette (validated categorical slots 1-2) and recessive ink.
TRAIN, VAL = "#2a78d6", "#eb6834"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def plot_history(history, title, out):
    h = pd.read_csv(history)
    best = h.loc[h["val_mse_log"].idxmin()]

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(h["epoch"], h["train_mse_log"], color=TRAIN, lw=2, label="Training")
    ax.plot(h["epoch"], h["val_mse_log"], color=VAL, lw=2, label="Validation")

    # direct labels at the right end of each line
    last = h.iloc[-1]
    for col, name, color, dy in [("train_mse_log", "Training", TRAIN, -6), ("val_mse_log", "Validation", VAL, 6)]:
        ax.annotate(name, (last["epoch"], last[col]), xytext=(6, dy), textcoords="offset points",
                    color=INK, fontsize=10, va="center")

    # best epoch: the checkpoint that was kept (best.pt) and evaluated on the test set
    ax.axvline(best["epoch"], color=INK_2, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.scatter([best["epoch"]], [best["val_mse_log"]], s=64, color=VAL, edgecolor=SURFACE,
               linewidth=2, zorder=5)
    ax.annotate(f"Best model kept: epoch {int(best['epoch'])}\nval MSE {best['val_mse_log']:.4f}",
                (best["epoch"], best["val_mse_log"]), xytext=(-30, 60), textcoords="offset points",
                ha="right", fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_2, lw=1))
    ax.text(0.0, 1.02, f"Training stopped automatically after epoch {int(last['epoch'])} "
             f"(early stopping: validation loss did not improve for 20 epochs).",
             fontsize=10, color=INK_2, transform=ax.transAxes, va="bottom")

    ax.set_yscale("log")
    ticks = [0.03, 0.04, 0.05, 0.06, 0.08]
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:.2f}" for t in ticks]))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, last["epoch"] + 9)
    ax.set_xlabel("Epoch (one pass over 800,000 training designs)", color=INK_2, labelpad=8)
    ax.set_ylabel("MSE of log(KE ratio)  (log scale)", color=INK_2)
    ax.set_title(title, loc="left", color=INK, fontsize=14, pad=26)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.grid(True, which="minor", axis="y", color=GRID, lw=0.5, alpha=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, which="both")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {nc.rel(out)}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Plot training/validation curves for a run.")
    p.add_argument("--run", default="nn_v1")
    p.add_argument("--runs-dir", type=nc.repo_path, default=nc.NN_DIR)
    p.add_argument("--out", type=nc.repo_path, default=None,
                   help="default results/nn/<run>_training_curves.png")
    args = p.parse_args(argv)
    out = args.out or PROJECT_ROOT / "results" / "nn" / f"{args.run}_training_curves.png"
    plot_history(args.runs_dir / args.run / "history.csv",
                 "Neural network training: loss per epoch", out)


if __name__ == "__main__":
    main()
