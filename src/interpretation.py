"""
interpretation.py -- Model-specific interpretation (second half of the `findings` target).

    python run.py findings        # settings in config/findings.json ("interpretation" block)

Writes to results/model_interpretation/:
  Linear regression (refit with statsmodels OLS on the train split, inputs standardized)
    01_lr_coefficients_8coef.png        coefficients + 95% CIs, the 8 raw coefficients only
    02_lr_coefficients_engineered.png   coefficients + 95% CIs, de-duplicated engineered features
    03_lr_residuals.png                 test-set residuals vs fitted, both feature sets
    lr_coefficients_8coef.csv, lr_coefficients_engineered.csv (with VIF), lr_r2_summary.csv
  Random forest
    04_rf_split_value_histograms.png    where the trees put their thresholds (LightGBM-style counts)
    rf_split_counts.csv
  Neural network
    05_nn_gradient_maps.png             downhill arrows + direction-agreement map, per family
    06_nn_gradient_validation.png       network slopes vs simulator finite differences, and how both
                                        depend on the finite-difference step size
    nn_gradient_validation.csv, nn_gradient_step_sweep.csv

Why the engineered set is DE-DUPLICATED for interpretation
-----------------------------------------------------------
The Ridge model's 71 columns contain exact duplicates (c2_squared_A is also a degree-2 term) and exact
linear combinations (bistability_margin_A = c2_A^2 - 4 c3_A; c2_mean = average of the c2 columns;
n_bistable_families = sum of the indicators). With perfectly collinear columns the individual
coefficients are not unique and have no confidence intervals. The refit keeps only columns that add
new information: the 44 degree-2 terms of the 8 coefficients, the 4 bistable indicators and the
std/range of c2 and c3 across families (52 columns). Ridge alpha barely mattered (CV curve flat),
so plain OLS on this set is the same model for interpretation purposes; its test R2 is reported.
Standard errors are heteroskedasticity-robust (HC1).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.findings import (BLUE, C2_RANGE, C3_RANGE, CATEGORY_STYLE, FAMILIES, INK, MUTED, ORANGE,  # noqa: E402
                          binned_means, simulate_cached)
from src.splits import FEATURES, TARGET, load_data, load_or_make_splits  # noqa: E402
from src.splits import _rel as rel  # noqa: E402

OUT_DIR = PROJECT_ROOT / "results" / "model_interpretation"
FIGURES = ["01_lr_coefficients_8coef.png", "02_lr_coefficients_engineered.png", "03_lr_residuals.png",
           "04_rf_split_value_histograms.png", "05_nn_gradient_maps.png", "06_nn_gradient_validation.png",
           "lr_coefficients_8coef.csv", "lr_coefficients_engineered.csv", "lr_r2_summary.csv",
           "rf_split_counts.csv", "nn_gradient_validation.csv", "nn_gradient_step_sweep.csv"]
RANGES = {"c2": C2_RANGE[1] - C2_RANGE[0], "c3": C3_RANGE[1] - C3_RANGE[0]}
FAMILY_COLORS = {"A": BLUE, "B": ORANGE, "C": "#1baf7a", "D": "#6250d6"}
FAMILY_MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D"}


def pretty(name):
    return name.replace(" ", "·").replace("^2", "²")


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


# ---------------------------------------------------------------------------
# Linear regression
# ---------------------------------------------------------------------------

def engineered_design(df, poly):
    """De-duplicated engineered columns: degree-2 terms + bistable indicators + across-family spread."""
    X = pd.DataFrame(poly.transform(df[FEATURES]), columns=[pretty(n) for n in poly.get_feature_names_out(FEATURES)],
                     index=df.index)
    for f in FAMILIES:
        X[f"bistable_{f}"] = (df[f"c2_{f}"] ** 2 > 4 * df[f"c3_{f}"]).astype(float)
    for c in ("c2", "c3"):
        vals = df[[f"{c}_{f}" for f in FAMILIES]].to_numpy()
        X[f"{c}_std"] = vals.std(axis=1)
        X[f"{c}_range"] = vals.max(axis=1) - vals.min(axis=1)
    return X


def column_group(name):
    """Which block a column belongs to: 'Family A'..'Family D', 'Across families', 'Spread'."""
    if name.endswith(("_std", "_range")):
        return "Spread across families"
    fams = {part.split("_")[1][0] for part in name.replace("²", "").split("·")}
    return f"Family {fams.pop()}" if len(fams) == 1 else "Across families"


def fit_ols(Xtr, ytr, Xte):
    """Standardize with train stats, OLS with HC1 robust SEs. Returns (coef table, test predictions, result)."""
    import statsmodels.api as sm
    mu, sd = Xtr.mean(), Xtr.std()
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    res = sm.OLS(ytr, sm.add_constant(Ztr.to_numpy())).fit(cov_type="HC1")
    ci = res.conf_int(0.05)
    table = pd.DataFrame({"feature": Xtr.columns, "coef_standardized": res.params[1:],
                          "se": res.bse[1:], "ci_lo": ci[1:, 0], "ci_hi": ci[1:, 1], "p_value": res.pvalues[1:]})
    pred = res.predict(sm.add_constant(Zte.to_numpy(), has_constant="add"))
    return table, pred, Ztr, Zte


def vif(Z):
    """Variance inflation factor of each column = diagonal of the inverse correlation matrix."""
    return np.diag(np.linalg.inv(np.corrcoef(Z.to_numpy(), rowvar=False)))


def forest_plot(table, title, out, groups=None):
    import matplotlib.pyplot as plt
    n = len(table)
    fig, ax = plt.subplots(figsize=(8.5, 1.2 + 0.26 * n))
    y = np.arange(n)[::-1]
    err = np.vstack([table["coef_standardized"] - table["ci_lo"], table["ci_hi"] - table["coef_standardized"]])
    ax.errorbar(table["coef_standardized"], y, xerr=err, fmt="o", color=INK, ms=4, capsize=3, lw=1)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, table["feature"])
    if groups is not None:                       # separators + group names between blocks
        g = list(groups)
        for i in range(1, n):
            if g[i] != g[i - 1]:
                ax.axhline(y[i] + 0.5, color=MUTED, lw=0.6, ls=":")
        starts = [0] + [i for i in range(1, n) if g[i] != g[i - 1]]
        for s in starts:
            ax.text(1.01, y[s], g[s], transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                    color=MUTED, fontweight="bold")
    ax.set_xlabel("Standardized coefficient: change in log KE per 1 SD of the column, others held fixed")
    ax.set_ylim(-0.7, n - 0.3)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(test, fits, threshold, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    cat, actual = test["Category"].to_numpy(), test[TARGET].to_numpy()
    low = test["KE_ratio"].to_numpy() < threshold
    order = np.random.default_rng(0).permutation(np.flatnonzero(~low))
    colors = np.where(cat[order] == "het", CATEGORY_STYLE["het"][0], CATEGORY_STYLE["het_excl_bist"][0])
    for ax, (name, pred) in zip(axes, fits.items()):
        resid = pred - actual
        ax.scatter(np.exp(pred[order]), resid[order], s=2, alpha=0.15, c=colors, linewidths=0, rasterized=True)
        for c, (color, label) in CATEGORY_STYLE.items():
            ax.scatter([], [], s=8, color=color, label=label)
            m = (cat == c) & low
            ax.scatter(np.exp(pred[m]), resid[m], s=22, marker="^", color=color, edgecolors=INK, lw=0.5,
                       zorder=3, label=f"{label}, KE < {threshold:g}")
        ax.axhline(0, color=INK, lw=1, ls="--")
        ax.set(xscale="log", xlabel="Fitted KE ratio", title=f"{name}  (test R² log = {r2(actual, pred):.3f})")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Residual  log(predicted / actual)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Linear regression residuals on the test set (above 0 = KE over-predicted)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def interpret_linear_regression(df, splits, threshold, out_dir, ridge_r2):
    from sklearn.preprocessing import PolynomialFeatures
    train, test = df.iloc[splits["train"]], df.iloc[splits["test"]]
    ytr, yte = train[TARGET].to_numpy(), test[TARGET].to_numpy()

    print("[interpret] linear regression: OLS on the 8 coefficients", flush=True)
    t8, p8, _, _ = fit_ols(train[FEATURES], ytr, test[FEATURES])
    t8.to_csv(out_dir / "lr_coefficients_8coef.csv", index=False)

    poly = PolynomialFeatures(2, include_bias=False).fit(train[FEATURES])
    Xtr, Xte = engineered_design(train, poly), engineered_design(test, poly)
    rank = np.linalg.matrix_rank(((Xtr - Xtr.mean()) / Xtr.std()).iloc[:100_000].to_numpy())
    if rank < Xtr.shape[1]:
        raise ValueError(f"Engineered set still collinear: rank {rank} < {Xtr.shape[1]} columns")
    print(f"[interpret] linear regression: OLS on {Xtr.shape[1]} de-duplicated engineered columns "
          f"(full rank)", flush=True)
    order = sorted(Xtr.columns, key=lambda c: (["Family A", "Family B", "Family C", "Family D",
                                                 "Across families", "Spread across families"].index(column_group(c)),
                                                list(Xtr.columns).index(c)))
    Xtr, Xte = Xtr[order], Xte[order]
    te, pe, Ztr, Zte = fit_ols(Xtr, ytr, Xte)
    te["group"] = [column_group(c) for c in te["feature"]]
    te["vif"] = vif(Ztr)
    te.to_csv(out_dir / "lr_coefficients_engineered.csv", index=False)

    # R2 ladder and drop-one-group refits (test R2, log scale)
    poly_cols = [c for c in Xtr.columns if column_group(c) != "Spread across families" and not c.startswith("bistable")]
    rows = [("ladder", "8 coefficients (OLS)", len(FEATURES), r2(yte, p8))]
    rows.append(("ladder", "+ degree-2 terms (OLS)", len(poly_cols), r2(yte, lstsq_predict(Ztr[poly_cols], ytr, Zte[poly_cols]))))
    rows.append(("ladder", "+ bistable indicators & spread (OLS, de-duplicated)", Xtr.shape[1], r2(yte, pe)))
    rows.append(("ladder", "Ridge model as trained (71 columns incl. duplicates)", 71, ridge_r2))
    full = r2(yte, pe)
    groups = te["group"].to_numpy()
    for g in ["Family A", "Family B", "Family C", "Family D", "Across families", "Spread across families"]:
        keep = list(Xtr.columns[groups != g])
        rows.append(("drop_group", f"without {g}", len(keep), full - r2(yte, lstsq_predict(Ztr[keep], ytr, Zte[keep]))))
    keep = [c for c in Xtr.columns if not c.startswith("bistable")]
    rows.append(("drop_group", "without the 4 bistable indicators", len(keep),
                 full - r2(yte, lstsq_predict(Ztr[keep], ytr, Zte[keep]))))
    summary = pd.DataFrame(rows, columns=["kind", "model", "n_columns", "test_r2_log_or_drop"])
    summary.to_csv(out_dir / "lr_r2_summary.csv", index=False)

    forest_plot(t8, f"OLS on the 8 coefficients (test R² log = {r2(yte, p8):.3f})\n"
                    f"95% CIs (HC1 robust SEs, n = {len(train):,}): most are narrower than the dot",
                out_dir / FIGURES[0])
    forest_plot(te, f"OLS on {Xtr.shape[1]} de-duplicated engineered columns (test R² log = {full:.3f})\n"
                    f"95% CIs (HC1 robust); squares/products are standardized like every other column",
                out_dir / FIGURES[1], groups=te["group"])
    plot_residuals(test, {"8 coefficients": p8, "Engineered (de-duplicated)": pe}, threshold, out_dir / FIGURES[2])
    for f in FIGURES[:3]:
        print(f"[interpret] Saved {rel(out_dir / f)}")
    return summary


def lstsq_predict(Ztr, ytr, Zte):
    A = np.column_stack([np.ones(len(Ztr)), Ztr.to_numpy()])
    beta = np.linalg.lstsq(A, ytr, rcond=None)[0]
    return np.column_stack([np.ones(len(Zte)), Zte.to_numpy()]) @ beta


# ---------------------------------------------------------------------------
# Random forest: split value histograms
# ---------------------------------------------------------------------------

def split_thresholds(rf):
    """{feature name: array of every threshold the forest uses on it} (leaves have feature = -2)."""
    per = {f: [] for f in FEATURES}
    for est in rf.estimators_:
        t = est.tree_
        internal = t.feature >= 0
        feat, thr = t.feature[internal], t.threshold[internal]
        for j, f in enumerate(FEATURES):
            per[f].append(thr[feat == j])
    return {f: np.concatenate(v) for f, v in per.items()}


def interpret_random_forest(rf_path, train, out_dir, n_bins=60):
    import joblib
    import matplotlib.pyplot as plt
    print(f"[interpret] random forest: loading {rel(rf_path)}", flush=True)
    rf = joblib.load(rf_path)
    thr = split_thresholds(rf)
    total = sum(len(v) for v in thr.values())
    pd.DataFrame({"feature": FEATURES, "n_splits": [len(thr[f]) for f in FEATURES],
                  "share_of_splits": [len(thr[f]) / total for f in FEATURES],
                  "impurity_importance": rf.feature_importances_}).to_csv(out_dir / "rf_split_counts.csv", index=False)
    del rf

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharey="row")
    for r, (c, label, rng) in enumerate([("c2", "quadratic c₂", C2_RANGE), ("c3", "cubic c₃", C3_RANGE)]):
        edges = np.linspace(*rng, n_bins + 1)
        for k, f in enumerate(FAMILIES):
            ax, name = axes[r, k], f"{c}_{f}"
            counts, _ = np.histogram(thr[name], edges)
            ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=BLUE, edgecolor="white", lw=0.3)
            data, _ = np.histogram(train[name], edges)                       # where the data is, same total
            ax.step(edges, np.append(data, data[-1]) * counts.sum() / data.sum(), where="post",
                    color=INK, lw=1, ls="--", label="data distribution (rescaled to same total)")
            ax.set_title(f"Family {f}: {label}   ({len(thr[name]) / total:.1%} of splits)", fontsize=10)
            ax.set_xlim(*rng)
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 1:
                ax.set_xlabel("Split threshold value")
        axes[r, 0].set_ylabel(f"Number of splits on {c}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", frameon=False)
    fig.suptitle(f"Random forest split value histograms ({total:,} splits across all trees; each split counted once)\n"
                 "Bars above the dashed line: the forest splits there more than data density alone explains",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out_dir / FIGURES[3], dpi=200)
    plt.close(fig)
    print(f"[interpret] Saved {rel(out_dir / FIGURES[3])}")


# ---------------------------------------------------------------------------
# Neural network: gradient maps
# ---------------------------------------------------------------------------

def load_nn(ckpt_path):
    from src import nn_common as nc
    ckpt = nc.load_checkpoint(ckpt_path, "cpu")
    return nc.model_from_checkpoint(ckpt, "cpu")


def nn_value_and_grad(net, scaler, X, batch=65536):
    """log-KE prediction and its gradient w.r.t. the 8 RAW coefficients (exact, via autograd)."""
    import torch
    mean, std = torch.tensor(scaler.x_mean, dtype=torch.float32), torch.tensor(scaler.x_std, dtype=torch.float32)
    vals, grads = [], []
    for s in range(0, len(X), batch):
        x = torch.tensor(X[s:s + batch], dtype=torch.float32, requires_grad=True)
        out = net((x - mean) / std).reshape(-1) * scaler.y_std + scaler.y_mean
        out.sum().backward()
        vals.append(out.detach().numpy())
        grads.append(x.grad.numpy())
    return np.concatenate(vals).astype(float), np.concatenate(grads).astype(float)


def per_percent(grad):
    """Raw gradient -> change in log KE per 1% of each coefficient's design range."""
    scale = np.array([RANGES[f[:2]] / 100 for f in FEATURES])
    return grad * scale


def plot_gradient_maps(df, value, g, cfg, out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    n_bins, n_arrows = int(cfg.get("n_bins", 25)), int(cfg.get("arrow_bins", 12))
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.6))
    c2line = np.linspace(*C2_RANGE, 400)
    bg, arrows, agree = {}, {}, {}
    for k, f in enumerate(FAMILIES):
        c2, c3 = df[f"c2_{f}"].to_numpy(), df[f"c3_{f}"].to_numpy()
        gx, gy = g[:, k], g[:, 4 + k]
        bg[f], _, e2, e3 = binned_means(c2, c3, value[:, None], n_bins, 50)
        m, _, a2, a3 = binned_means(c2, c3, np.column_stack([gx, gy]), n_arrows, 50)
        arrows[f] = (m, a2, a3)
        m2, _, _, _ = binned_means(c2, c3, np.column_stack([gx, gy, np.hypot(gx, gy)]), n_bins, 50)
        agree[f] = np.hypot(m2[0], m2[1]) / m2[2]
    allbg = np.concatenate([b[np.isfinite(b)] for b in bg.values()])
    norm = LogNorm(np.exp(allbg.min()), np.exp(allbg.max()))
    longest = max(np.nanmax(np.hypot(a[0][0], a[0][1])) for a in arrows.values())
    root = np.sqrt(longest)          # arrow LENGTH grows with sqrt(steepness) so gentle slopes stay visible
    for k, f in enumerate(FAMILIES):
        top, bot = axes[0, k], axes[1, k]
        mesh = top.pcolormesh(e2, e3, np.exp(bg[f][0]), cmap="Blues", norm=norm, shading="flat")
        m, a2, a3 = arrows[f]
        X, Y = np.meshgrid((a2[:-1] + a2[1:]) / 2, (a3[:-1] + a3[1:]) / 2)
        mag = np.hypot(m[0], m[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            shrink = np.where(mag > 0, 1 / np.sqrt(mag), 0)
        q = top.quiver(X, Y, -m[0] * shrink, -m[1] * shrink, angles="uv", scale_units="width",
                       scale=root * n_arrows / 0.9,
                       color=ORANGE, edgecolor=INK, linewidth=0.4, width=0.012)
        amesh = bot.pcolormesh(e2, e3, agree[f], cmap="Purples", vmin=0, vmax=1, shading="flat")
        for ax in (top, bot):
            ax.plot(c2line, (2 / 9) * c2line ** 2, color=INK, lw=1.4)
            ax.plot(c2line, c2line ** 2 / 4, color=INK, lw=1.2, ls="--")
            ax.set(xlim=C2_RANGE, ylim=C3_RANGE)
            ax.set_box_aspect(1)                # equal on-screen size for 1% of each range -> true arrow angles
        top.set_title(f"Family {f}: downhill direction", fontsize=10)
        bot.set_title(f"Family {f}: direction agreement", fontsize=10)
        bot.set_xlabel(f"c₂ of family {f}")
        if k == 0:
            top.set_ylabel("c₃")
            bot.set_ylabel("c₃")
        else:
            top.set_yticklabels([])
            bot.set_yticklabels([])
        top.set_xticklabels([])
    top.quiverkey(q, 1.08, 1.13, root, f"{longest:.2f}", labelpos="E", coordinates="axes",
                  fontproperties={"size": 8})
    top.quiverkey(q, 1.08, 1.05, np.sqrt(longest / 4), f"{longest / 4:.2f}  log-KE per 1% of range\n"
                  "(length ∝ √steepness)", labelpos="E", coordinates="axes", fontproperties={"size": 8})
    fig.subplots_adjust(left=0.05, right=0.88, bottom=0.1, top=0.88, wspace=0.06, hspace=0.18)
    c1 = fig.colorbar(mesh, cax=fig.add_axes([0.9, 0.52, 0.012, 0.34]))
    c1.set_label("NN geometric-mean KE ratio", fontsize=9)
    c2b = fig.colorbar(amesh, cax=fig.add_axes([0.9, 0.12, 0.012, 0.34]))
    c2b.set_label("‖mean ∇‖ / mean ‖∇‖\n1 = all designs pushed the same way\n0 = pushes cancel (interactions)",
                  fontsize=9)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.4, label="c₃ = 2c₂²/9 (energy limit)"),
                        Line2D([], [], color=INK, lw=1.2, ls="--", label="c₃ = c₂²/4 (bistable between curves)")],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Neural network gradients of log(KE ratio) with respect to each family's (c₂, c₃)\n"
                 "Top: arrows point where KE falls fastest (length ∝ √average steepness). "
                 "Bottom: do the other families change that direction?", fontsize=12)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def validation_centers(n, max_step, seed):
    """n valid designs whose +/- max_step perturbations (fraction of range) all stay valid and in bounds."""
    from simulation.python_simulation.sampling import sample_designs
    c2, c3 = sample_designs(20 * n, seed)
    h2, h3 = max_step * RANGES["c2"], max_step * RANGES["c3"]
    ok = ((c2 - h2 >= C2_RANGE[0]) & (c2 + h2 <= C2_RANGE[1]) & (c3 - h3 >= C3_RANGE[0]) & (c3 + h3 <= C3_RANGE[1])
          & ((2 / 9) * (np.abs(c2) + h2) ** 2 < c3 - h3)).all(axis=1)
    centers = np.hstack([c2, c3])[ok][:n]
    if len(centers) < n:
        raise ValueError("Not enough valid gradient-validation designs; lower the fd steps or n_validate.")
    return centers


def perturbations(centers, step):
    """16 rows per design: +h then -h for each of the 8 coefficients (h = step * range)."""
    h = np.array([RANGES[f[:2]] * step for f in FEATURES])
    pert = np.repeat(centers, 16, axis=0)
    for j in range(8):
        pert[j * 2::16, j] += h[j]
        pert[j * 2 + 1::16, j] -= h[j]
    return pert, h


def gradcheck_name(seed, n, step):
    return f"gradcheck_python_seed{seed}_n{n}_step{step:g}.csv"


def plot_gradient_validation(table, sweep, main_step, out):
    """Left two panels: NN slope vs simulator slope at main_step. Right: agreement vs step size."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, c, label in [(axes[0], "c2", "quadratic c₂"), (axes[1], "c3", "cubic c₃")]:
        t = table[table["coef"] == c]
        for f in FAMILIES:
            s = t[t["family"] == f]
            ax.scatter(s["simulator_fd"], s["nn_grad"], s=16, alpha=0.75, color=FAMILY_COLORS[f],
                       marker=FAMILY_MARKERS[f], label=f"Family {f}", linewidths=0)
        lim = np.nanmax(np.abs(t[["simulator_fd", "nn_grad"]].to_numpy())) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color=INK, lw=1, ls="--")
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.axvline(0, color=MUTED, lw=0.5)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), title=f"Slopes w.r.t. {label}  (step {main_step:.0%} of range)",
               xlabel="Simulator slope (central finite difference)", ylabel="Neural network slope (autograd)")
        ax.set_aspect("equal")
        r = np.corrcoef(t["simulator_fd"], t["nn_grad"])[0, 1]
        sign = np.mean(np.sign(t["simulator_fd"]) == np.sign(t["nn_grad"]))
        ax.text(0.03, 0.97, f"Pearson r = {r:.3f}\nsame sign: {sign:.1%}", transform=ax.transAxes, va="top",
                fontsize=9, bbox=dict(boxstyle="round", fc="white", ec=MUTED))
        ax.grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=9)

    ax = axes[2]
    x = sweep["step"] * 100
    ax.plot(x, sweep["r_nn_vs_sim"], "-o", color=BLUE, lw=2, ms=7, label="Neural network vs simulator")
    ax.plot(x[:-1], sweep["r_sim_vs_next"][:-1], "-s", color=ORANGE, lw=2, ms=7,
            label="Simulator vs itself at the next larger step")
    nn, sim = sweep["r_nn_vs_sim"].to_numpy(), sweep["r_sim_vs_next"].to_numpy()
    for i, xi in enumerate(x):                   # higher of the two points labelled above, lower below
        for y, other in ((nn[i], sim[i]), (sim[i], nn[i])):
            if np.isnan(y):
                continue
            up = np.isnan(other) or y >= other
            ax.annotate(f"{y:.2f}", (xi, y), textcoords="offset points", xytext=(0, 8 if up else -14),
                        ha="center", fontsize=8, color=INK)
    ax.set(xscale="log", ylim=(0, 1), xlabel="Finite-difference step (% of each coefficient's range)",
           ylabel="Pearson r between slopes", title="Is there a stable slope to match?")
    ax.set_xticks(x, [f"{v:g}%" for v in x])
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.suptitle(f"Are the network's slopes right? {table['design'].nunique()} designs; units: change in log KE "
                 "per 1% of the coefficient's range.\nThe simulator's own slopes change with step size "
                 "(the KE landscape is jagged at fine scales), so the network can only match its smoothed trend.",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def interpret_neural_network(df, ckpt_path, cfg, out_dir, cache_dir, workers):
    print("[interpret] neural network: gradients of log KE for every design (autograd)", flush=True)
    net, scaler = load_nn(ckpt_path)
    t0 = time.time()
    value, grad = nn_value_and_grad(net, scaler, df[FEATURES].to_numpy())
    print(f"[interpret]     done in {time.time() - t0:.0f} s", flush=True)
    plot_gradient_maps(df, value, per_percent(grad), cfg, out_dir / FIGURES[4])
    print(f"[interpret] Saved {rel(out_dir / FIGURES[4])}")

    n, seed = int(cfg.get("n_validate", 200)), int(cfg.get("seed", 7))
    steps = sorted(float(x) for x in cfg.get("fd_steps", [0.001, 0.003, 0.01, 0.03]))
    main_step = float(cfg.get("fd_step", 0.01))
    if main_step not in steps:
        steps = sorted(steps + [main_step])
    centers = validation_centers(n, max(steps), seed)
    _, g_nn = nn_value_and_grad(net, scaler, centers)
    g_nn = per_percent(g_nn)
    fd = {}
    for step in steps:
        pert, h = perturbations(centers, step)
        ke = simulate_cached(pert[:, :4], pert[:, 4:], cache_dir / gradcheck_name(seed, n, step), workers,
                             label=f"gradient-check (step {step:g})")
        logke = np.log(ke).reshape(n, 8, 2)
        fd[step] = per_percent((logke[:, :, 0] - logke[:, :, 1]) / (2 * h))     # central difference
    corr = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]                 # noqa: E731
    sweep = pd.DataFrame({"step": steps, "r_nn_vs_sim": [corr(g_nn, fd[s]) for s in steps],
                          "r_sim_vs_next": [corr(fd[a], fd[b]) for a, b in zip(steps[:-1], steps[1:])] + [np.nan]})
    table = pd.DataFrame({"design": np.repeat(np.arange(n), 8), "feature": FEATURES * n,
                          "family": [f[-1] for f in FEATURES] * n, "coef": [f[:2] for f in FEATURES] * n,
                          "nn_grad": g_nn.ravel(), "simulator_fd": fd[main_step].ravel(),
                          **{f"simulator_fd_step{s:g}": fd[s].ravel() for s in steps}})
    table.to_csv(out_dir / "nn_gradient_validation.csv", index=False)
    sweep.to_csv(out_dir / "nn_gradient_step_sweep.csv", index=False)
    plot_gradient_validation(table, sweep, main_step, out_dir / FIGURES[5])
    print(f"[interpret] Saved {rel(out_dir / FIGURES[5])}")
    for r in sweep.itertuples():
        print(f"[interpret]     step {r.step:g}: r(NN, simulator) = {r.r_nn_vs_sim:.3f}"
              + ("" if np.isnan(r.r_sim_vs_next) else f", r(simulator, simulator at next step) = {r.r_sim_vs_next:.3f}"))


# ---------------------------------------------------------------------------
# Entry point used by run.py
# ---------------------------------------------------------------------------

def run_interpretation(csv, cfg, models_root, splits_dir, out_dir=OUT_DIR, cache_dir=None, workers=None):
    import json

    import matplotlib
    matplotlib.use("Agg")
    from src.dataset import default_workers
    from src.train_models import is_trained, model_dir

    csv, out_dir = Path(csv), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir or PROJECT_ROOT / "data" / "processed" / "findings")
    workers = workers or cfg.get("workers") or default_workers()
    icfg = cfg.get("interpretation", {})
    for m in ("linear_regression", "random_forest", "neural_network"):
        if not is_trained(m, csv, models_root):
            raise FileNotFoundError(f"{m} is not trained yet. Run `python run.py train` first.")

    df = load_data(csv)
    splits = load_or_make_splits(df, csv, int(cfg.get("split_seed", 42)), splits_dir)
    ridge = json.loads((model_dir("linear_regression", csv, models_root) / "metrics.json").read_text())
    interpret_linear_regression(df, splits, float(cfg.get("low_ke_threshold", 0.03)), out_dir,
                                ridge["log_scale"]["overall"]["r2"])
    interpret_random_forest(model_dir("random_forest", csv, models_root) / "model.joblib",
                            df.iloc[splits["train"]], out_dir)
    interpret_neural_network(df, model_dir("neural_network", csv, models_root) / "best.pt",
                             {**cfg.get("pdp", {}), **icfg}, out_dir, cache_dir, workers)
