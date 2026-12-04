"""
run.py -- Build script for the project.

    python run.py data          # simulate the dataset described in config/data.json
    python run.py viz           # draw the exploratory figures described in config/viz.json
    python run.py features      # engineered features for the linear regression (config/features.json)
    python run.py train         # train every model in config/train.json on one shared split (config/train.json)
    python run.py findings      # model-vs-simulator plots + per-model interpretation (config/findings.json)
    python run.py all           # data, viz, features, train, findings
    python run.py clean         # delete the outputs named in the configs (asks first)
    python run.py clean all     # targets run in the order given

Settings live in config/<target>.json. Paths in the configs are relative to the
repository root, so this script can be run from any directory. A path left as
null is filled in automatically:
    data "out"         -> data/raw/<lang>_seed<seed>_n<n_samples>.csv
    viz  "input"       -> whatever file the data target writes
    viz  "out_dir"     -> results/visualizations/<input file name without .csv>
    features "input"   -> whatever file the data target writes
    features "out"     -> data/processed/<input name>_lr_features.parquet
    train "data"       -> whatever file the data target writes
    train "models_dir" -> models/          (each model goes to models/<model>/<data name>/)
    train "splits_dir" -> data/processed/  (the shared train/val/test split file)
    findings "out_dir"   -> results/model_performance_plots/   (uses the train target's data/models/split)
    findings "interpretation_out_dir" -> results/model_interpretation/
    findings "cache_dir" -> data/processed/findings/   (model predictions + simulator runs it needs)
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGETS = ["data", "viz", "features", "train", "findings", "all", "clean"]
ALL_STEPS = ["data", "viz", "features", "train", "findings"]
FIGURES = sorted([             # everything the viz target writes (figure 06 needs OAT data; not built here)
    "00_preliminary_dataset_overview.png",
    "01_ke_distribution.png",
    "02_parameter_vs_ke_scatter.png",
    "03_correlation_heatmap.png",
    "04_design_space_bounds.png",
    "05_bounds_audit.png",
    "09_best_1pct_parameter_profiles.png",
    "10_performance_categories.png",
    "dataset_summary.txt",
    "top_100_low_KE_designs.csv",
])


class BuildError(Exception):
    """A problem the user can fix (shown without a traceback)."""


def load_config(config_dir, name):
    path = Path(config_dir) / f"{name}.json"
    if not path.is_file():
        raise BuildError(f"Config file not found: {path}")
    return json.loads(path.read_text())


def repo_path(p):
    """A config path, resolved relative to the repository root."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def rel(p):
    """Path for printing: relative to the repo root when possible."""
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


# ---------------------------------------------------------------------------
# Output / input paths (config value if given, otherwise the automatic name)
# ---------------------------------------------------------------------------

def data_out(data_cfg):
    """The CSV the data target writes."""
    if data_cfg.get("out"):
        return repo_path(data_cfg["out"])
    from src.dataset import default_out
    return default_out(data_cfg["lang"], data_cfg["seed"], n_samples=data_cfg["n_samples"])


def viz_input(viz_cfg, data_cfg):
    """The CSV the viz target plots."""
    return repo_path(viz_cfg["input"]) if viz_cfg.get("input") else data_out(data_cfg)


def viz_out_dir(viz_cfg, data_cfg):
    """The folder the viz target saves figures in."""
    if viz_cfg.get("out_dir"):
        return repo_path(viz_cfg["out_dir"])
    return ROOT / "results" / "visualizations" / viz_input(viz_cfg, data_cfg).stem


def features_input(feat_cfg, data_cfg):
    """The CSV the features target reads."""
    return repo_path(feat_cfg["input"]) if feat_cfg.get("input") else data_out(data_cfg)


def features_out(feat_cfg, data_cfg):
    """The Parquet file the features target writes."""
    if feat_cfg.get("out"):
        return repo_path(feat_cfg["out"])
    from src.features import default_out
    return default_out(features_input(feat_cfg, data_cfg))


def train_data(train_cfg, data_cfg):
    """The CSV every model trains on."""
    return repo_path(train_cfg["data"]) if train_cfg.get("data") else data_out(data_cfg)


def models_root(train_cfg):
    return repo_path(train_cfg["models_dir"]) if train_cfg.get("models_dir") else ROOT / "models"


def splits_dir(train_cfg):
    return repo_path(train_cfg["splits_dir"]) if train_cfg.get("splits_dir") else ROOT / "data" / "processed"


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def is_built(out, cfg):
    """True if `out` is a finished run of exactly this config (judged from its .meta.json)."""
    from src.dataset import meta_path, read_meta
    if not meta_path(out).exists():
        return False
    batches = read_meta(out)["batches"]
    return (len(batches) == 1
            and batches[0].get("finished") is not None
            and batches[0].get("lang") == cfg["lang"]
            and batches[0].get("seed") == cfg["seed"]
            and batches[0].get("n") == cfg["n_samples"]
            and batches[0].get("designs_file") is None)


def build_data(cfg):
    out = data_out(cfg)
    if out.exists():
        if is_built(out, cfg):
            print(f"[data] {rel(out)} is already built for this config, skipping.")
            return
        raise BuildError(
            f"[data] {rel(out)} exists but doesn't match config/data.json "
            f"(different n_samples/seed/lang, an interrupted run, or a file from elsewhere).\n"
            f"Run `python run.py clean` then `python run.py data`, or change \"out\" in the config.")

    from src.dataset import generate
    print(f"[data] Simulating {cfg['n_samples']:,} designs (seed {cfg['seed']}, {cfg['lang']})")
    generate(n_samples=cfg["n_samples"], seed=cfg["seed"], out=out,
             lang=cfg["lang"], workers=cfg.get("workers"))


def build_viz(cfg, data_cfg):
    csv = viz_input(cfg, data_cfg)
    if not csv.is_file():
        raise BuildError(f"[viz] Input data not found: {csv}\nRun `python run.py data` first.")
    from src.visualize_data import make_figures
    print(f"[viz] Drawing figures from {csv.name}")
    make_figures(csv, viz_out_dir(cfg, data_cfg), include_oat=False)


def build_features(cfg, data_cfg):
    csv, out = features_input(cfg, data_cfg), features_out(cfg, data_cfg)
    if not csv.is_file():
        raise BuildError(f"[features] Input data not found: {csv}\nRun `python run.py data` first.")
    if out.is_file() and out.stat().st_mtime >= csv.stat().st_mtime:
        print(f"[features] {rel(out)} is up to date, skipping.")
        return
    from src.features import build_features as make
    make(csv, out)


def build_train(cfg, data_cfg, feat_cfg):
    csv = train_data(cfg, data_cfg)
    if not csv.is_file():
        raise BuildError(f"[train] Input data not found: {csv}\nRun `python run.py data` first.")
    feats = features_out(feat_cfg, data_cfg)
    from src.train_models import MODELS, is_trained, train_all
    needs_lr = ("linear_regression" in cfg.get("models", MODELS)
                and not is_trained("linear_regression", csv, models_root(cfg)))
    if needs_lr and not feats.is_file():
        raise BuildError(f"[train] Linear-regression features not found: {feats}\n"
                         f"Run `python run.py features` first.")
    try:
        train_all(csv, cfg, feats, models_root(cfg), splits_dir(cfg))
    except ValueError as err:
        raise BuildError(f"[train] {err}")


def findings_out_dir(cfg):
    return repo_path(cfg["out_dir"]) if cfg.get("out_dir") else ROOT / "results" / "model_performance_plots"


def interpretation_out_dir(cfg):
    if cfg.get("interpretation_out_dir"):
        return repo_path(cfg["interpretation_out_dir"])
    return ROOT / "results" / "model_interpretation"


def findings_cache_dir(cfg):
    return repo_path(cfg["cache_dir"]) if cfg.get("cache_dir") else ROOT / "data" / "processed" / "findings"


def findings_caches(cfg, train_cfg, data_cfg):
    """Files the findings target caches: model predictions and the Sobol simulations."""
    from src.findings import sobol_csv_name
    s = cfg.get("sobol", {})
    stem = sobol_csv_name(s.get("seed", 2026), s.get("n_base", 10000))
    d = findings_cache_dir(cfg)
    from src.interpretation import gradcheck_name
    i = cfg.get("interpretation", {})
    steps = set(i.get("fd_steps", [0.001, 0.003, 0.01, 0.03])) | {i.get("fd_step", 0.01)}
    grads = [gradcheck_name(i.get("seed", 7), i.get("n_validate", 200), float(s)) for s in steps]
    return ([d / f"{train_data(train_cfg, data_cfg).stem}_predictions.parquet", d / stem, d / f"{stem}.partial"]
            + [d / g for g in grads] + [d / f"{g}.partial" for g in grads])


def build_findings(cfg, train_cfg, data_cfg):
    csv = train_data(train_cfg, data_cfg)
    if not csv.is_file():
        raise BuildError(f"[findings] Input data not found: {csv}\nRun `python run.py data` first.")
    from src.findings import run_findings
    print(f"[findings] Analysing models trained on {csv.name}")
    from src.interpretation import run_interpretation
    full = {**cfg, "split_seed": train_cfg.get("split_seed", 42)}
    try:
        run_findings(csv, full, models_root(train_cfg), splits_dir(train_cfg), findings_out_dir(cfg),
                     findings_cache_dir(cfg))
        run_interpretation(csv, full, models_root(train_cfg), splits_dir(train_cfg), interpretation_out_dir(cfg),
                           findings_cache_dir(cfg))
    except (FileNotFoundError, ValueError) as err:
        raise BuildError(f"[findings] {err}")


def clean(data_cfg, viz_cfg, feat_cfg, train_cfg, find_cfg, assume_yes=False):
    import shutil
    from src.dataset import meta_path
    from src.splits import splits_path
    from src.train_models import MODELS, model_dir
    out = data_out(data_cfg)
    fig_dir = viz_out_dir(viz_cfg, data_cfg)
    csv = train_data(train_cfg, data_cfg)
    files = [out, meta_path(out)] + [fig_dir / f for f in FIGURES] + [
        features_out(feat_cfg, data_cfg),
        splits_path(csv, train_cfg.get("split_seed", 42), splits_dir(train_cfg))]
    from src.findings import FIGURES as FINDINGS
    from src.interpretation import FIGURES as INTERPRETATION
    files += [findings_out_dir(find_cfg) / f for f in FINDINGS] + findings_caches(find_cfg, train_cfg, data_cfg)
    files += [interpretation_out_dir(find_cfg) / f for f in INTERPRETATION]
    files = [p for p in files if p.exists()]
    dirs = [d for d in (model_dir(m, csv, models_root(train_cfg)) for m in MODELS) if d.is_dir()]
    if not files and not dirs:
        print("[clean] Nothing to clean.")
        return

    print("[clean] This will delete:")
    for p in files:
        print(f"    {rel(p)}")
    for d in dirs:
        print(f"    {rel(d)}/  (trained model folder)")
    if not assume_yes and input("Delete these? [y/N] ").strip().lower() not in ("y", "yes"):
        print("[clean] Cancelled; nothing deleted.")
        return
    for p in files:
        p.unlink()
    for d in dirs:
        shutil.rmtree(d)
    if fig_dir.is_dir() and not any(fig_dir.iterdir()):
        fig_dir.rmdir()
    print(f"[clean] Deleted {len(files)} file(s) and {len(dirs)} model folder(s).")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Build the project's data, figures, features and models.",
        epilog="Targets: data = simulate dataset, viz = draw figures, features = linear-regression "
               "features, train = train the models (already-trained ones are skipped), findings = model-vs-simulator "
               "analysis plots, all = data viz features train findings, "
               "clean = delete those outputs.")
    p.add_argument("targets", nargs="+", choices=TARGETS, metavar="target",
                   help="one or more of: " + ", ".join(TARGETS))
    p.add_argument("-y", "--yes", action="store_true",
                   help="don't ask for confirmation before `clean` deletes files")
    p.add_argument("--config-dir", default=ROOT / "config",
                   help="folder holding data/viz/features/train/findings.json (default: config/)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    steps = []
    for t in args.targets:
        steps += ALL_STEPS if t == "all" else [t]

    def cfg(name):
        return load_config(args.config_dir, name)

    try:
        for step in steps:
            if step == "data":
                build_data(cfg("data"))
            elif step == "viz":
                build_viz(cfg("viz"), cfg("data"))
            elif step == "features":
                build_features(cfg("features"), cfg("data"))
            elif step == "train":
                build_train(cfg("train"), cfg("data"), cfg("features"))
            elif step == "findings":
                build_findings(cfg("findings"), cfg("train"), cfg("data"))
            elif step == "clean":
                clean(cfg("data"), cfg("viz"), cfg("features"), cfg("train"), cfg("findings"),
                      assume_yes=args.yes)
    except BuildError as err:
        raise SystemExit(str(err))


if __name__ == "__main__":
    main()
