"""
findings.py -- Analyses of the trained models against the simulator (the `findings` target).

    python run.py findings        # settings in config/findings.json

Writes to results/model_performance_plots/ (each figure is a 2x2 grid: simulator, Ridge linear
regression, random forest, neural network):
    01_predicted_vs_actual.png   test-set predictions vs simulated KE ratio (log-log axes)
    02_sobol_indices.png         grouped Sobol indices per spring family (first-order and total)
    03..06_pdp_family_<F>.png    2-D partial dependence on family F's (c2, c3)
    sobol_indices.csv            the numbers behind figure 02 (+ 95% bootstrap intervals)

Everything is analysed on log(KE_ratio), the scale the models learn.

Why the analyses are valid with constrained inputs
--------------------------------------------------
Within one family, c2 and c3 are dependent (pairs with c3 <= (2/9) c2^2 are rejected), but the four
families are sampled independently of each other. So each family's (c2, c3) PAIR is treated as one
input. Two consequences:
  * Grouped Sobol indices are well defined (they need independent inputs, which the groups are).
  * Partial dependence on family F equals the plain average of log KE over designs whose family F
    falls in a grid cell (independence makes "average over the other families" and "average over
    the designs that happen to have this family value" the same thing). So the PDPs are binned
    means over the existing dataset -- no extra simulations -- and the same binning is applied to
    each model's predictions, so the four panels differ only in the function being averaged.

Sobol estimators (pick-freeze): draw two independent design sets A and B (N each); for each family F
build AB_F = A with family F's pair taken from B. With f = log KE and V = Var(f):
    first-order  S_F  = mean(f(B) * (f(AB_F) - f(A))) / V        (Saltelli 2010)
    total-order  ST_F = mean((f(A) - f(AB_F))^2) / (2 V)          (Jansen 1999)
The simulator needs 6N runs, cached in data/processed/findings/sobol_python_seed<seed>_N<N>.csv.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.splits import FEATURES, SPLITS_DIR, TARGET, load_data, load_or_make_splits  # noqa: E402
from src.splits import _rel as rel  # noqa: E402

FAMILIES = "ABCD"
PANELS = ["simulator", "linear_regression", "random_forest", "neural_network"]
TITLES = {"simulator": "Simulator (ground truth)", "linear_regression": "Linear regression (Ridge)",
          "random_forest": "Random forest", "neural_network": "Neural network"}
C2_RANGE, C3_RANGE = (-120.0, 0.0), (0.0, 4000.0)
OUT_DIR = PROJECT_ROOT / "results" / "model_performance_plots"
FIGURES = ["01_predicted_vs_actual.png", "02_sobol_indices.png"] + [
    f"{i + 3:02d}_pdp_family_{f}.png" for i, f in enumerate(FAMILIES)] + ["sobol_indices.csv"]

# Colors (validated categorical slots 1-2 of the reference palette; ink for text/reference lines)
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
CATEGORY_STYLE = {"het": (BLUE, "hetero (>= 1 bistable family)"),
                  "het_excl_bist": (ORANGE, "hetero excl. bistable")}


# ---------------------------------------------------------------------------
# Loading the trained models: each becomes a function  designs DataFrame -> log KE prediction
# ---------------------------------------------------------------------------

def load_predictors(csv, models_root, device="cpu"):
    """{model name: function(df with the 8 coefficient columns) -> predicted log(KE_ratio)}."""
    import joblib
    from src.train_models import is_trained, model_dir

    missing = [m for m in PANELS[1:] if not is_trained(m, csv, models_root)]
    if missing:
        raise FileNotFoundError(f"Model(s) not trained yet: {missing}. Run `python run.py train` first.")

    from src.features import physics_columns, physics_features
    lr = joblib.load(model_dir("linear_regression", csv, models_root) / "model.joblib")
    lr_inputs = FEATURES + physics_columns()
    rf = joblib.load(model_dir("random_forest", csv, models_root) / "model.joblib")

    from src import nn_common as nc            # imports torch
    ckpt = nc.load_checkpoint(model_dir("neural_network", csv, models_root) / "best.pt", device)
    net, scaler = nc.model_from_checkpoint(ckpt, device)
    nn = nc.NNPredictor(net, scaler, device, log_scale=True)

    return {"linear_regression": lambda d: lr.predict(physics_features(d[FEATURES])[lr_inputs]),
            "random_forest": lambda d: rf.predict(d[FEATURES]),
            "neural_network": lambda d: nn.predict(d[FEATURES])}


def dataset_predictions(df, csv, predictors, cache_dir):
    """Log-KE predictions of every model on every row of the dataset (cached as Parquet)."""
    path = Path(cache_dir) / f"{Path(csv).stem}_predictions.parquet"
    if path.is_file() and path.stat().st_mtime >= Path(csv).stat().st_mtime:
        pred = pd.read_parquet(path)
        if len(pred) == len(df) and set(PANELS[1:]) <= set(pred.columns):
            print(f"[findings] Using cached model predictions {rel(path)}")
            return pred
    pred = pd.DataFrame(index=range(len(df)))
    for name, f in predictors.items():
        t0 = time.time()
        print(f"[findings] Predicting {len(df):,} designs with {name}...", flush=True)
        pred[name] = np.asarray(f(df), dtype=float)
        print(f"[findings]     done in {time.time() - t0:.0f} s", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(path)
    return pred


# ---------------------------------------------------------------------------
# Figure 01: predicted vs actual on the test set
# ---------------------------------------------------------------------------

def plot_predicted_vs_actual(test, pred_log, metrics, threshold, out):
    """2x2 small multiples; KE on log-log axes; color = Category; triangles = KE below threshold."""
    import matplotlib.pyplot as plt

    actual = test["KE_ratio"].to_numpy()
    preds = {"simulator": actual, **{m: np.exp(pred_log[m].to_numpy()) for m in PANELS[1:]}}
    lo = min(actual.min(), *(p.min() for p in preds.values())) / 1.2
    hi = max(actual.max(), *(p.max() for p in preds.values())) * 1.2
    low = actual < threshold
    cat = test["Category"].to_numpy()

    # Bulk points in one shuffled scatter, so neither category hides the other; rare low-KE points on top
    order = np.random.default_rng(0).permutation(np.flatnonzero(~low))
    colors = np.where(cat[order] == "het", CATEGORY_STYLE["het"][0], CATEGORY_STYLE["het_excl_bist"][0])

    fig, axes = plt.subplots(2, 2, figsize=(11, 10.5), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, PANELS):
        p = preds[name]
        ax.scatter(actual[order], p[order], s=2, alpha=0.15, c=colors, linewidths=0, rasterized=True)
        for c, (color, label) in CATEGORY_STYLE.items():     # legend entries for the bulk points
            ax.scatter([], [], s=2, color=color, label=label)
        for c, (color, label) in CATEGORY_STYLE.items():
            m = (cat == c) & low
            ax.scatter(actual[m], p[m], s=22, marker="^", color=color, edgecolors=INK, linewidths=0.5,
                       zorder=3, label=f"{label}, KE < {threshold:g} (n={m.sum():,})")
        ax.plot([lo, hi], [lo, hi], color=INK, lw=1, ls="--", zorder=2)
        ax.axvline(threshold, color=MUTED, lw=0.8, ls=":")
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), title=TITLES[name])
        ax.set_aspect("equal")
        ax.grid(alpha=0.25, which="major")
        if name == "simulator":
            note = "Reference panel: the test labels\nARE simulator outputs (R² = 1)"
        else:
            s = metrics[name]["log_scale"]["overall"]
            note = f"log scale: R² = {s['r2']:.3f}\nMALE = {s['male']:.3f} (×{s['male_factor']:.2f})"
        ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", fontsize=9, color=INK,
                bbox=dict(boxstyle="round", fc="white", ec=MUTED, alpha=0.9))
    for ax in axes[1]:
        ax.set_xlabel("Actual KE ratio (simulator)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted KE ratio")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, markerscale=1.5)
    for h in leg.legend_handles[:2]:
        h.set_alpha(1)
        h.set_sizes([25])
    fig.suptitle(f"Predicted vs actual KE ratio, test set ({len(test):,} designs). "
                 f"Dashed: perfect prediction; dotted: KE = {threshold:g}", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 02: grouped Sobol indices
# ---------------------------------------------------------------------------

def sobol_designs(n_base, seed):
    """Stack [A; B; AB_A; AB_B; AB_C; AB_D] as (6N, 4) c2 and c3 arrays."""
    from simulation.python_simulation.sampling import sample_designs
    c2, c3 = sample_designs(2 * n_base, seed)
    a2, b2, a3, b3 = c2[:n_base], c2[n_base:], c3[:n_base], c3[n_base:]
    blocks2, blocks3 = [a2, b2], [a3, b3]
    for i in range(len(FAMILIES)):
        h2, h3 = a2.copy(), a3.copy()
        h2[:, i], h3[:, i] = b2[:, i], b3[:, i]          # swap the whole (c2, c3) pair of family i
        blocks2.append(h2)
        blocks3.append(h3)
    return np.vstack(blocks2), np.vstack(blocks3)


def sobol_csv_name(seed, n_base):
    return f"sobol_python_seed{seed}_N{n_base}.csv"


def as_frame(c2, c3):
    return pd.DataFrame(np.hstack([c2, c3]), columns=FEATURES)


def simulate_cached(c2, c3, out, workers, label="Sobol", chunk=5000):
    """Run the simulator on given designs, cached in `out`. Resumable: finished chunks are kept
    in <out>.partial. Returns the KE ratios in design order."""
    from simulation.python_simulation.generate_data import generate_data
    out = Path(out)
    if out.is_file():
        done = pd.read_csv(out)
        if len(done) == len(c2) and np.allclose(done[FEATURES].to_numpy(), np.hstack([c2, c3])):
            print(f"[findings] Using cached {label} simulations {rel(out)}")
            return done["KE_ratio"].to_numpy()
        raise ValueError(f"{rel(out)} doesn't match the {label} designs in config/findings.json. "
                         f"Delete it (or `python run.py clean`) and run again.")

    partial = out.with_name(out.name + ".partial")
    start = 0
    if partial.is_file():
        done = pd.read_csv(partial)
        start = len(done) - len(done) % chunk          # drop an unfinished chunk
        if not np.allclose(done[FEATURES].to_numpy()[:start], np.hstack([c2, c3])[:start]):
            raise ValueError(f"{rel(partial)} is from different designs; delete it and run again.")
        done.iloc[:start].to_csv(partial, index=False, float_format="%.17g")
        if start:
            print(f"[findings] Resuming {label} simulations at design {start:,}")
    n = len(c2)
    print(f"[findings] Simulating {n - start:,} {label} designs on {workers} workers "
          f"(about {(n - start) * 0.03 / workers / 60:.0f} min)", flush=True)
    t0 = time.time()
    for s in range(start, n, chunk):
        e = min(s + chunk, n)
        result = generate_data(c2[s:e], c3[s:e], partial, workers=workers, verbose=False)
        if result["n_failed"]:
            raise RuntimeError(f"{result['n_failed']} {label} simulations failed (rows {s}-{e}).")
        print(f"[findings]     {e:,}/{n:,} designs  ({time.time() - t0:.0f} s)", flush=True)
    partial.rename(out)
    return pd.read_csv(out)["KE_ratio"].to_numpy()


def sobol_indices(f, n_base, n_boot, seed):
    """f = log-KE values on [A; B; AB_A..AB_D]. Returns S1, ST and 95% bootstrap intervals per family."""
    f = np.asarray(f).reshape(2 + len(FAMILIES), n_base)
    fa, fb, fab = f[0], f[1], f[2:]

    def estimate(idx):
        v = np.var(np.concatenate([fa[idx], fb[idx]]))
        s1 = np.mean(fb[idx] * (fab[:, idx] - fa[idx]), axis=1) / v
        st = 0.5 * np.mean((fa[idx] - fab[:, idx]) ** 2, axis=1) / v
        return s1, st

    s1, st = estimate(np.arange(n_base))
    rng = np.random.default_rng(seed)
    boot = [estimate(rng.integers(0, n_base, n_base)) for _ in range(n_boot)]
    b1, bt = np.array([b[0] for b in boot]), np.array([b[1] for b in boot])
    return pd.DataFrame({"family": list(FAMILIES), "S1": s1,
                         "S1_lo": np.percentile(b1, 2.5, axis=0), "S1_hi": np.percentile(b1, 97.5, axis=0),
                         "ST": st,
                         "ST_lo": np.percentile(bt, 2.5, axis=0), "ST_hi": np.percentile(bt, 97.5, axis=0)})


def plot_sobol(table, out, n_base):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharey=True)
    x = np.arange(len(FAMILIES))
    w = 0.38
    top = max(1.0, table["ST_hi"].max() * 1.08)
    for ax, name in zip(axes.flat, PANELS):
        t = table[table["model"] == name].set_index("family").loc[list(FAMILIES)]
        for off, col, color, label in [(-w / 2, "S1", BLUE, "First-order S₁ (family alone)"),
                                       (w / 2, "ST", ORANGE, "Total S_T (alone + all interactions)")]:
            err = np.vstack([t[col] - t[f"{col}_lo"], t[f"{col}_hi"] - t[col]]).clip(min=0)
            ax.bar(x + off, t[col], width=w - 0.03, color=color, label=label,
                   yerr=err, capsize=3, error_kw=dict(ecolor=INK, lw=0.8))
            for xi, v in zip(x + off, t[col]):
                ax.text(xi, max(v, 0) + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.text(0.98, 0.97, f"ΣS₁ = {t['S1'].sum():.2f}\n(1 − ΣS₁ = share from interactions)",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=MUTED)
        ax.set(xticks=x, xticklabels=[f"Family {f}\n(springs {5 * i + 1}-{5 * i + 5})"
                                      for i, f in enumerate(FAMILIES)],
               ylim=(0, top), title=TITLES[name])
        ax.axhline(0, color=INK, lw=0.8)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of Var[log KE ratio]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"Grouped Sobol indices of log(KE ratio), each family's (c2, c3) pair as one input\n"
                 f"N = {n_base:,} base designs, uniform over the valid design space; "
                 f"error bars = 95% bootstrap intervals", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figures 03-06: 2-D partial dependence per family (binned means)
# ---------------------------------------------------------------------------

def binned_means(c2, c3, values, n_bins, min_count):
    """Mean of each column of `values` in an n_bins x n_bins grid over (c2, c3). Sparse cells -> NaN.
    Returns (means [n_values, n_bins(c3), n_bins(c2)], counts, c2 edges, c3 edges)."""
    e2 = np.linspace(*C2_RANGE, n_bins + 1)
    e3 = np.linspace(*C3_RANGE, n_bins + 1)
    i2 = np.clip(np.searchsorted(e2, c2, side="right") - 1, 0, n_bins - 1)
    i3 = np.clip(np.searchsorted(e3, c3, side="right") - 1, 0, n_bins - 1)
    cell = i3 * n_bins + i2
    counts = np.bincount(cell, minlength=n_bins * n_bins)
    means = np.stack([np.bincount(cell, weights=v, minlength=n_bins * n_bins) for v in values.T])
    with np.errstate(invalid="ignore", divide="ignore"):
        means = means / counts
    means[:, counts < min_count] = np.nan
    return means.reshape(-1, n_bins, n_bins), counts.reshape(n_bins, n_bins), e2, e3


def given_data_s1(c2, c3, y, n_bins):
    """First-order index estimated from the existing dataset: Var(E[y | family cell]) / Var(y).
    Used only as a cross-check of the pick-freeze S1 of the simulator."""
    means, counts, _, _ = binned_means(c2, c3, y[:, None], n_bins, 1)
    m, w = means[0].ravel(), counts.ravel()
    ok = w > 0
    between = np.sum(w[ok] * (m[ok] - y.mean()) ** 2) / w.sum()
    return between / y.var()


def plot_pdp(family, grids, e2, e3, norm, out, n_rows):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(11, 10), sharex=True, sharey=True)
    c2 = np.linspace(*C2_RANGE, 400)
    mesh = None
    for ax, name in zip(axes.flat, PANELS):
        mesh = ax.pcolormesh(e2, e3, np.exp(grids[name]), cmap="Blues", norm=norm, shading="flat")
        ax.plot(c2, (2 / 9) * c2 ** 2, color=INK, lw=1.6)                 # energy constraint
        ax.plot(c2, c2 ** 2 / 4, color=ORANGE, lw=1.8, ls="--")             # bistability boundary
        ax.text(-112, 3350, "bistable", color=ORANGE, fontsize=9, rotation=-62, ha="center",
                va="center", fontweight="bold")
        ax.text(-100, 600, "invalid design\n(c₃ ≤ 2c₂²/9)", color=MUTED, fontsize=9, ha="center")
        ax.set(xlim=C2_RANGE, ylim=C3_RANGE, title=TITLES[name])
    for ax in axes[1]:
        ax.set_xlabel(f"c₂ of family {family}")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"c₃ of family {family}")
    fig.subplots_adjust(left=0.08, right=0.84, bottom=0.1, top=0.9, wspace=0.08, hspace=0.12)
    cbar = fig.colorbar(mesh, cax=fig.add_axes([0.87, 0.15, 0.022, 0.7]))
    cbar.set_label("Geometric-mean KE ratio  = exp(mean log KE)   (lower = better)")
    lines = [Line2D([], [], color=INK, lw=1.6, label="c₃ = 2c₂²/9  (positive-energy limit)"),
             Line2D([], [], color=ORANGE, lw=1.8, ls="--",
                    label="c₃ = c₂²/4  (bistable between the two curves)")]
    fig.legend(handles=lines, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"Partial dependence of KE ratio on family {family} "
                 f"(springs {5 * FAMILIES.index(family) + 1}-{5 * FAMILIES.index(family) + 5}), "
                 f"averaged over the other three families\n(binned means over {n_rows:,} designs; "
                 f"shared color scale across all PDP figures)", fontsize=12)
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point used by run.py
# ---------------------------------------------------------------------------

def run_findings(csv, cfg, models_root, splits_dir=SPLITS_DIR, out_dir=OUT_DIR, cache_dir=None, workers=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.colors import LogNorm

    from src.dataset import default_workers
    from src.train_models import model_dir

    csv, out_dir = Path(csv), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir or PROJECT_ROOT / "data" / "processed" / "findings")
    workers = workers or cfg.get("workers") or default_workers()
    threshold = float(cfg.get("low_ke_threshold", 0.03))
    seed = int(cfg.get("split_seed", 42))

    df = load_data(csv)
    predictors = load_predictors(csv, models_root)
    pred = dataset_predictions(df, csv, predictors, cache_dir)

    # --- 01: predicted vs actual on the test split -------------------------------------------
    splits = load_or_make_splits(df, csv, seed, splits_dir)
    test_idx = splits["test"]
    metrics = {m: json.loads((model_dir(m, csv, models_root) / "metrics.json").read_text())
               for m in PANELS[1:]}
    out = out_dir / FIGURES[0]
    plot_predicted_vs_actual(df.iloc[test_idx], pred.iloc[test_idx], metrics, threshold, out)
    print(f"[findings] Saved {rel(out)}")

    # --- 02: grouped Sobol indices ------------------------------------------------------------
    s = cfg.get("sobol", {})
    n_base, s_seed, n_boot = int(s.get("n_base", 10_000)), int(s.get("seed", 2026)), int(s.get("n_bootstrap", 500))
    c2, c3 = sobol_designs(n_base, s_seed)
    sobol_csv = cache_dir / sobol_csv_name(s_seed, n_base)
    f_sim = np.log(simulate_cached(c2, c3, sobol_csv, workers))
    designs = as_frame(c2, c3)
    outputs = {"simulator": f_sim, **{m: np.asarray(p(designs), float) for m, p in predictors.items()}}
    table = pd.concat([sobol_indices(v, n_base, n_boot, s_seed).assign(model=m)
                       for m, v in outputs.items()], ignore_index=True)

    # Cross-check: S1 of the simulator from the 1M existing designs (binned conditional means)
    y = df[TARGET].to_numpy()
    n_bins = int(cfg.get("pdp", {}).get("n_bins", 25))
    check = {f: given_data_s1(df[f"c2_{f}"].to_numpy(), df[f"c3_{f}"].to_numpy(), y, n_bins) for f in FAMILIES}
    table["S1_given_data"] = [check[f] if m == "simulator" else np.nan
                              for m, f in zip(table["model"], table["family"])]
    table = table[["model", "family", "S1", "S1_lo", "S1_hi", "ST", "ST_lo", "ST_hi", "S1_given_data"]]
    table.round(6).to_csv(out_dir / "sobol_indices.csv", index=False)   # rounding hides last-bit noise from parallel RF
    out = out_dir / FIGURES[1]
    plot_sobol(table, out, n_base)
    print(f"[findings] Saved {rel(out)}")
    sim = table[table["model"] == "simulator"]
    print("[findings] Simulator S1 check (pick-freeze vs binned 1M-design estimate): " + ", ".join(
        f"{r.family} {r.S1:.3f} vs {r.S1_given_data:.3f}" for r in sim.itertuples()))

    # --- 03-06: 2-D partial dependence per family ---------------------------------------------
    values = np.column_stack([y] + [pred[m].to_numpy() for m in PANELS[1:]])
    min_count = int(cfg.get("pdp", {}).get("min_count", 50))
    results = {}
    for fam in FAMILIES:
        means, _, e2, e3 = binned_means(df[f"c2_{fam}"].to_numpy(), df[f"c3_{fam}"].to_numpy(),
                                        values, n_bins, min_count)
        results[fam] = dict(zip(PANELS, means))
    allv = np.concatenate([g[np.isfinite(g)] for r in results.values() for g in r.values()])
    norm = LogNorm(vmin=np.exp(allv.min()), vmax=np.exp(allv.max()))
    for fam, name in zip(FAMILIES, FIGURES[2:6]):
        plot_pdp(fam, results[fam], e2, e3, norm, out_dir / name, len(df))
        print(f"[findings] Saved {rel(out_dir / name)}")
    return table
