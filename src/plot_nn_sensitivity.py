"""
plot_nn_sensitivity.py -- Which spring coefficients does the trained network rely on most?

    python src/plot_nn_sensitivity.py --run nn_v1
        -> results/nn/nn_v1_sensitivity.png   (the figure)
        -> results/nn/nn_v1_sensitivity.csv   (the numbers behind it, plus extra columns)

Method (gradient-based global sensitivity):
  1. Load the best checkpoint and the TEST designs (never seen in training).
  2. For every test design, ask PyTorch for the exact derivative of the predicted
     log(KE ratio) with respect to each of the 8 coefficients (autograd).
  3. Multiply each derivative by that coefficient's range in the design space
     (c2: 120, c3: 4000) so the 8 numbers share one scale.
  4. Average the ABSOLUTE values over all test designs (signs would cancel otherwise).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import nn_common as nc  # noqa: E402

# Paper's design space: c2 in [-120, 0], c3 in [0, 4000]
RANGES = np.array([120.0] * 4 + [4000.0] * 4)

C2_COLOR, C3_COLOR = "#2a78d6", "#eb6834"          # validated categorical slots 1-2 (light)
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def input_gradients(model, scaler, X_raw, device, batch_size=20000):
    """d log(KE ratio) / d c_j for every row (in the coefficients' own units).

    The network sees scaled inputs and gives a scaled output, so the chain rule converts back:
        d logKE / d c_j = (d out / d x_scaled_j) * y_std / x_std_j
    """
    grads = []
    model.eval()
    for i in range(0, len(X_raw), batch_size):
        x = torch.from_numpy(scaler.transform_x(X_raw[i:i + batch_size])).to(device).requires_grad_(True)
        out = model(x).sum()          # rows are independent, so the sum's gradient = each row's gradient
        (g,) = torch.autograd.grad(out, x)
        grads.append(g.cpu().numpy())
    g_scaled = np.concatenate(grads)
    return g_scaled * scaler.y_std / scaler.x_std


def compute_table(run_dir, device="auto"):
    device = nc.get_device(device)
    ckpt = nc.load_checkpoint(run_dir / "best.pt", device)
    model, scaler = nc.model_from_checkpoint(ckpt, device)
    data_csv = nc.repo_path(ckpt["data"])
    df = nc.load_data(data_csv)
    splits = nc.load_or_make_splits(df, data_csv, ckpt["split_seed"], nc.repo_path(ckpt["splits_dir"]))
    test = df.iloc[splits["test"]]
    X = test[nc.FEATURES].to_numpy()

    G = input_gradients(model, scaler, X, device)            # (n_test, 8), units: 1 / coefficient unit
    S_range = G * RANGES                                      # step 3: scale by design-space range
    S_std = G * X.std(axis=0)                                 # alternative scaling, as a robustness check
    bist = (test["Category"] == "het").to_numpy()             # at least one bistable family

    rows = []
    for j, name in enumerate(nc.FEATURES):
        rows.append({
            "coefficient": name,
            "family": name[-1],
            "kind": name[:2],
            "mean_abs_range": np.abs(S_range[:, j]).mean(),
            "mean_signed_range": S_range[:, j].mean(),
            "frac_positive": (G[:, j] > 0).mean(),
            "mean_abs_std": np.abs(S_std[:, j]).mean(),
            "mean_abs_range_bistable": np.abs(S_range[bist, j]).mean(),
            "mean_abs_range_not_bistable": np.abs(S_range[~bist, j]).mean(),
        })
    return pd.DataFrame(rows), len(test)


def plot(table, n_test, out):
    fams = list("ABCD")
    x = np.arange(len(fams))
    w = 0.36
    c2 = table[table["kind"] == "c2"].set_index("family").loc[fams, "mean_abs_range"]
    c3 = table[table["kind"] == "c3"].set_index("family").loc[fams, "mean_abs_range"]

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    # 2px surface gap between adjacent bars: edgecolor = surface
    b2 = ax.bar(x - w / 2, c2, w, color=C2_COLOR, edgecolor=SURFACE, linewidth=2,
                label="c₂  (softening, quadratic term)")
    b3 = ax.bar(x + w / 2, c3, w, color=C3_COLOR, edgecolor=SURFACE, linewidth=2,
                label="c₃  (stiffening, cubic term)")
    for bars in (b2, b3):
        for b in bars:
            ax.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, color=INK_2)

    ax.set_xticks(x, [f"Family {f}\n(springs {5 * i + 1}–{5 * i + 5})" for i, f in enumerate(fams)])
    ax.set_xlabel("Impactor side  →  wall side", color=INK_2, labelpad=8)
    ax.set_ylabel("Avg. % change in predicted KE ratio\nwhen c is nudged by 1% of its range", color=INK_2)
    ax.set_title("Which spring coefficients drive the network's predictions?",
                 loc="left", color=INK, fontsize=14, pad=26)
    ax.text(0.0, 1.02, f"Gradient-based sensitivity, averaged over {n_test:,} held-out test designs "
            "(model nn_v1, best epoch).", transform=ax.transAxes, fontsize=10, color=INK_2, va="bottom")
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)
    ax.set_ylim(0, max(c2.max(), c3.max()) * 1.15)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)

    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="Gradient sensitivity bar chart for a trained run.")
    p.add_argument("--run", default="nn_v1")
    p.add_argument("--runs-dir", type=nc.repo_path, default=nc.NN_DIR)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = p.parse_args(argv)

    out_dir = PROJECT_ROOT / "results" / "nn"
    out_dir.mkdir(parents=True, exist_ok=True)
    table, n_test = compute_table(args.runs_dir / args.run, args.device)
    table.to_csv(out_dir / f"{args.run}_sensitivity.csv", index=False)
    plot(table, n_test, out_dir / f"{args.run}_sensitivity.png")
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(table.to_string(index=False))
    print(f"Saved results/nn/{args.run}_sensitivity.png and .csv")


if __name__ == "__main__":
    main()
