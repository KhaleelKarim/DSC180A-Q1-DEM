"""
train_models.py -- Train the KE_ratio models on ONE shared split (the `train` target).

    python run.py train          # settings in config/train.json

Comparability protocol (see README):
    * One dataset, one saved split (src/splits.py): stratified by Category, 80% train / 10% val / 10% test.
    * Every model learns log(KE_ratio) from the SAME 80% train rows.
    * Hyperparameters are picked without the test set:
        linear_regression_coeffs  baseline: ordinary least squares on the 8 coefficients only (nothing to tune)
        linear_regression  5-fold stratified cross-validation on train, over the Ridge alpha grid
        random_forest      fixed params from config (or, with "tune": true, a 3-fold CV grid on a train subset)
        neural_network     the 10% val split (early stopping, LR schedule, best checkpoint; tuning done earlier)
      The val split is used ONLY by the neural network.
    * The test split is scored once at the end by src/helper.py, overall and per Category -> metrics.json:
        log scale  MSE, R2, MALE (mean |log(pred/true)|), exp(MALE), median symmetric accuracy
        raw scale  MSE, R2, MAPE (kept for comparison with earlier results)

Outputs: models/<model>/<data csv stem>/   (model file, metrics.json, config.json, cv_results.csv)
A model whose metrics.json already exists is skipped.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.splits import FEATURES, SPLITS_DIR, TARGET, load_data, load_or_make_splits  # noqa: E402
from src.splits import _rel as rel  # noqa: E402

MODELS = ["linear_regression_coeffs", "linear_regression", "random_forest", "neural_network"]
MODELS_DIR = PROJECT_ROOT / "models"


def model_dir(model, csv, root=MODELS_DIR):
    """models/<model>/<csv stem>/ : one folder per (model, dataset)."""
    return Path(root) / model / Path(csv).stem


def is_trained(model, csv, root=MODELS_DIR):
    return (model_dir(model, csv, root) / "metrics.json").is_file()


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------

class ExpPredictions:
    """The models predict log(KE_ratio); this wrapper exponentiates so src/helper.py can compare
    against the raw KE_ratio column (same idea as in notebooks/random_forest.ipynb)."""

    def __init__(self, model):
        self.model = model

    def predict(self, X):
        return np.exp(self.model.predict(X))


def test_metrics(model, test_df, features, name):
    """Same layout as the neural network's metrics.json (src/evaluate_nn.py)."""
    from src.helper import evalute_model
    scores = evalute_model(ExpPredictions(model), test_df, features)
    return {"model": name, "split": "test", "n_rows": len(test_df), **scores}


def stratified_folds(df, n_splits, seed):
    """CV folds that keep the het / het_excl_bist mix equal in every fold.
    GridSearchCV can't stratify a regression target itself, so we pass the folds in."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(df)), df["Category"].to_numpy()))


def cv_table(grid, param):
    """GridSearchCV results as a small table, MSE in log space (positive numbers)."""
    r = grid.cv_results_
    table = pd.DataFrame({k.replace("param_", ""): r[k] for k in r if k.startswith("param_")})
    table["cv_mse_log_mean"] = -r["mean_test_score"]
    table["cv_mse_log_std"] = r["std_test_score"]
    if "mean_train_score" in r:
        table["train_mse_log_mean"] = -r["mean_train_score"]
    return table.sort_values(param if isinstance(param, str) else list(param)).reset_index(drop=True)


class _ByteCounter:
    """A write-only 'file' that just counts bytes, to measure a model's pickled (in-memory) size
    without making a second copy of it in RAM."""

    def __init__(self):
        self.n = 0

    def write(self, b):
        self.n += memoryview(b).nbytes      # pickle may hand over raw buffers that have no len()


def size_report(model, path):
    import pickle
    counter = _ByteCounter()
    pickle.dump(model, counter, protocol=pickle.HIGHEST_PROTOCOL)
    report = {"in_memory_mb": round(counter.n / 1e6, 1),
              "file_mb": round(Path(path).stat().st_size / 1e6, 1)}
    try:                                      # peak memory of this process (Linux/macOS only)
        import resource
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["peak_process_rss_mb"] = round(peak_kb / 1e3 if sys.platform != "darwin" else peak_kb / 1e6, 1)
    except ImportError:
        report["peak_process_rss_mb"] = None
    return report


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=float) + "\n")


def print_metrics(name, metrics):
    print(f"[train] {name} test set ({metrics['n_rows']:,} rows):")
    for group, log in metrics["log_scale"].items():
        raw = metrics["raw_scale"][group]
        print(f"    {group:18s} log: R2 {log['r2']:.4f}  MALE {log['male']:.4f} "
              f"(x{log['male_factor']:.3f})  MSA {log['median_symmetric_accuracy']:.1f}%   "
              f"| raw: R2 {raw['r2']:.4f}  MAPE {100 * raw['mape']:.1f}%")


# ---------------------------------------------------------------------------
# Baseline: plain linear regression on the 8 coefficients only
# ---------------------------------------------------------------------------

def train_linear_regression_coeffs(df, splits, cfg, out_dir):
    """Ordinary least squares, log(KE_ratio) ~ c2_A..c3_D. No engineered features, no tuning:
    the simplest possible reference point for the other models."""
    import joblib
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    train, test = df.iloc[splits["train"]], df.iloc[splits["test"]]
    # Scaling doesn't change OLS predictions; it only makes the coefficients comparable in size.
    model = Pipeline([("scale", StandardScaler()), ("ols", LinearRegression())])
    print(f"[train] linear_regression_coeffs: OLS on the {len(FEATURES)} coefficients, "
          f"{len(train):,} train rows", flush=True)
    t0 = time.time()
    model.fit(train[FEATURES], train[TARGET])
    seconds = time.time() - t0

    joblib.dump(model, out_dir / "model.joblib")
    coefs = dict(zip(FEATURES, model.named_steps["ols"].coef_.tolist()))
    pd.DataFrame({"feature": FEATURES, "standardized_coef": list(coefs.values())}).to_csv(
        out_dir / "coefficients.csv", index=False)
    metrics = test_metrics(model, test, FEATURES, "linear_regression_coeffs")
    info = {"intercept": float(model.named_steps["ols"].intercept_),
            "standardized_coefs": coefs, "fit_seconds": round(seconds, 1)}
    return model, metrics, info


# ---------------------------------------------------------------------------
# Linear regression (Ridge) on the engineered features
# ---------------------------------------------------------------------------

def train_linear_regression(feats, splits, cfg, out_dir, seed, workers):
    import joblib
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    from src.features import physics_columns

    physics = physics_columns()
    inputs = FEATURES + physics
    train, test = feats.iloc[splits["train"]], feats.iloc[splits["test"]]

    # Degree-2 terms (squares + pairwise products) of the 8 coefficients only, plus the physics
    # columns as they are; then standardize everything (Ridge's penalty needs equal scales).
    pipe = Pipeline([
        ("features", ColumnTransformer([
            ("poly", PolynomialFeatures(degree=cfg.get("poly_degree", 2), include_bias=False), FEATURES),
            ("physics", "passthrough", physics),
        ])),
        ("scale", StandardScaler()),
        ("ridge", Ridge()),
    ])
    alphas = sorted(cfg["alphas"])
    grid = GridSearchCV(pipe, {"ridge__alpha": alphas}, cv=stratified_folds(train, 5, seed),
                        scoring="neg_mean_squared_error", refit=True, return_train_score=True,
                        n_jobs=min(workers, 4))
    print(f"[train] linear_regression: 5-fold CV over {len(alphas)} alphas on {len(train):,} train rows "
          f"({len(inputs)} input columns)", flush=True)
    t0 = time.time()
    grid.fit(train[inputs], train[TARGET])
    seconds = time.time() - t0

    best_alpha = grid.best_params_["ridge__alpha"]
    table = cv_table(grid, "ridge__alpha").rename(columns={"ridge__alpha": "alpha"})
    table.to_csv(out_dir / "cv_results.csv", index=False)
    print(f"[train] linear_regression: best alpha {best_alpha:g} (CV MSE log {-grid.best_score_:.5g})")
    if best_alpha in (alphas[0], alphas[-1]):
        print(f"[train] WARNING: best alpha {best_alpha:g} is at the edge of the grid; "
              f"the true best may lie outside it. Widen \"alphas\" in config/train.json.")

    model = grid.best_estimator_                       # refit on the full train split
    path = out_dir / "model.joblib"
    joblib.dump(model, path)
    metrics = test_metrics(model, test, inputs, "linear_regression")
    info = {"best_params": {"alpha": best_alpha}, "cv_mse_log": -grid.best_score_,
            "n_input_columns": len(inputs),
            "n_model_columns": int(model.named_steps["ridge"].coef_.shape[-1]),
            "fit_seconds": round(seconds, 1)}
    return model, metrics, info


# ---------------------------------------------------------------------------
# Random forest on the 8 coefficients
# ---------------------------------------------------------------------------

def train_random_forest(df, splits, cfg, out_dir, seed, workers):
    import joblib
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GridSearchCV, train_test_split

    train, test = df.iloc[splits["train"]], df.iloc[splits["test"]]
    params = {"max_features": cfg["max_features"], "min_samples_leaf": cfg["min_samples_leaf"]}
    info = {}

    if cfg.get("tune"):
        n_sub = min(int(cfg.get("tune_subset", 200_000)), len(train))
        sub = train if n_sub == len(train) else train_test_split(
            train, train_size=n_sub, stratify=train["Category"], random_state=seed)[0]
        # Parallelize inside each forest (n_jobs=workers), not across the grid (n_jobs=1),
        # so only one forest is in memory at a time.
        grid = GridSearchCV(
            RandomForestRegressor(n_estimators=cfg["n_estimators"], n_jobs=workers, random_state=seed),
            cfg["grid"], cv=stratified_folds(sub, 3, seed), scoring="neg_mean_squared_error",
            refit=False, return_train_score=True, n_jobs=1, verbose=2)
        print(f"[train] random_forest: 3-fold CV grid on {len(sub):,} of the train rows", flush=True)
        grid.fit(sub[FEATURES], sub[TARGET])
        params = grid.best_params_
        cv_table(grid, list(cfg["grid"])).to_csv(out_dir / "cv_results.csv", index=False)
        info.update(cv_mse_log=-grid.best_score_, tune_subset=len(sub))
        print(f"[train] random_forest: best params {params} (CV MSE log {-grid.best_score_:.5g})")

    rf = RandomForestRegressor(n_estimators=cfg["n_estimators"], n_jobs=workers, random_state=seed, **params)
    print(f"[train] random_forest: fitting {cfg['n_estimators']} trees {params} on {len(train):,} train rows",
          flush=True)
    t0 = time.time()
    rf.fit(train[FEATURES], train[TARGET])
    seconds = time.time() - t0

    path = out_dir / "model.joblib"
    joblib.dump(rf, path, compress=3)           # compress=3: much smaller file, slightly slower save/load
    metrics = test_metrics(rf, test, FEATURES, "random_forest")
    info.update(best_params=params, n_estimators=cfg["n_estimators"], fit_seconds=round(seconds, 1),
                nodes_per_tree=float(np.mean([e.tree_.node_count for e in rf.estimators_])),
                size=size_report(rf, path))
    print(f"[train] random_forest: {info['size']['file_mb']} MB file, "
          f"{info['size']['in_memory_mb']} MB in memory")
    return rf, metrics, info


# ---------------------------------------------------------------------------
# Neural network: delegate to src/train_nn.py (checkpoints, early stopping, resume, test eval)
# ---------------------------------------------------------------------------

def train_neural_network(csv, cfg, runs_dir, splits_dir, seed):
    from src import train_nn                 # imports torch only when the NN is actually trained
    run = Path(csv).stem
    run_dir = Path(runs_dir) / run
    argv = ["--run", run, "--runs-dir", str(runs_dir), "--data", str(csv),
            "--epochs", str(cfg.get("epochs", 200)), "--seed", str(seed), "--splits-dir", str(splits_dir)]
    if cfg.get("params"):
        argv += ["--params", str(_repo_path(cfg["params"]))]
    for key in ("patience", "lr_patience", "device"):
        if cfg.get(key) is not None:
            argv += [f"--{key.replace('_', '-')}", str(cfg[key])]
    if (run_dir / "last.pt").is_file():
        print(f"[train] neural_network: resuming {rel(run_dir)}", flush=True)
        argv.append("--resume")
    shown = [rel(a) if Path(a).is_absolute() else a for a in argv]
    print(f"[train] neural_network: python src/train_nn.py {' '.join(shown)}", flush=True)
    train_nn.main(argv)
    if not (run_dir / "metrics.json").is_file():
        print("[train] neural_network stopped before finishing; run `python run.py train` again to resume.")


def _repo_path(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


# ---------------------------------------------------------------------------
# Entry point used by run.py
# ---------------------------------------------------------------------------

def train_all(csv, cfg, features_path, models_root=MODELS_DIR, splits_dir=SPLITS_DIR, workers=None):
    """Train every model listed in cfg["models"] that isn't trained yet."""
    from src.dataset import default_workers

    csv, models_root, splits_dir = Path(csv), Path(models_root), Path(splits_dir)
    seed = int(cfg.get("split_seed", 42))
    workers = workers or cfg.get("workers") or default_workers()
    wanted = cfg.get("models", MODELS)
    unknown = set(wanted) - set(MODELS)
    if unknown:
        raise ValueError(f"Unknown model(s) in config/train.json: {sorted(unknown)}. Choose from {MODELS}.")

    todo = [m for m in wanted if not is_trained(m, csv, models_root)]
    for m in wanted:
        if m not in todo:
            print(f"[train] {m}: {rel(model_dir(m, csv, models_root))} already has metrics.json, skipping.")
    if not todo:
        return

    df = load_data(csv)
    splits = load_or_make_splits(df, csv, seed, splits_dir)
    print(f"[train] {csv.name}: {len(splits['train']):,} train / {len(splits['val']):,} val / "
          f"{len(splits['test']):,} test rows (split seed {seed})", flush=True)

    for name in todo:
        out_dir = model_dir(name, csv, models_root)
        if name == "neural_network":
            train_neural_network(csv, cfg.get(name, {}), models_root / name, splits_dir, seed)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        if name == "linear_regression":
            feats = pd.read_parquet(features_path)
            if len(feats) != len(df) or not np.array_equal(feats["KE_ratio"].to_numpy(), df["KE_ratio"].to_numpy()):
                raise ValueError(f"{features_path} was not built from {csv}. Re-run `python run.py features`.")
            _, metrics, info = train_linear_regression(feats, splits, cfg[name], out_dir, seed, workers)
            info["features_file"] = rel(features_path)
        elif name == "linear_regression_coeffs":
            _, metrics, info = train_linear_regression_coeffs(df, splits, cfg.get(name, {}), out_dir)
        else:
            _, metrics, info = train_random_forest(df, splits, cfg[name], out_dir, seed, workers)

        write_json(out_dir / "config.json", {
            "model": name, "data": rel(csv), "split_seed": seed, "settings": cfg.get(name, {}),
            "n_train": len(splits["train"]), "n_test": len(splits["test"]),
            "trained": datetime.now().isoformat(timespec="seconds"), **info})
        write_json(out_dir / "metrics.json", metrics)       # written last: marks the model as done
        print_metrics(name, metrics)
