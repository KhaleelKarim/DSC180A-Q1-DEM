"""run.py: the data / viz / features / train / all / clean targets, using tiny temporary configs."""

import json

import numpy as np
import pandas as pd
import pytest

import run
from src import dataset as ds
from src.features import physics_columns


@pytest.fixture
def fake_python_run(monkeypatch):
    """Replace the real simulation with an instant one (KE ratio varies with the design)."""
    def run_python(c2, c3, out_file, workers):
        from simulation.python_simulation.generate_data import generate_data
        return generate_data(c2, c3, out_file, workers=1, simulate=_fake_ke, verbose=False)
    monkeypatch.setattr(ds, "run_python", run_python)


def _fake_ke(c2, c3):
    return 0.05 + abs(float(c2[0])) / 100


@pytest.fixture
def configs(tmp_path):
    """Write all five configs into tmp_path/config (every output inside tmp_path);
    return (config_dir, csv, fig_dir). Training is off (models: []) unless a test turns it on."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    csv, fig_dir = tmp_path / "raw" / "d.csv", tmp_path / "figs"
    write_data_config(config_dir, csv, seed=1)
    (config_dir / "viz.json").write_text(json.dumps({"input": str(csv), "out_dir": str(fig_dir)}))
    (config_dir / "features.json").write_text(json.dumps(
        {"input": None, "out": str(tmp_path / "processed" / "d_lr_features.parquet")}))
    write_train_config(config_dir, tmp_path, models=[])
    (config_dir / "findings.json").write_text(json.dumps(
        {"out_dir": str(tmp_path / "findings"), "interpretation_out_dir": str(tmp_path / "interpretation"),
         "cache_dir": str(tmp_path / "findings_cache")}))
    return config_dir, csv, fig_dir


def write_train_config(config_dir, tmp_path, models):
    params = tmp_path / "nn_params.json"
    params.write_text(json.dumps({"params": {"n_layers": 1, "width": 8, "activation": "relu", "dropout": 0.0,
                                             "lr": 3e-3, "batch_size": 64, "weight_decay": 0.0}}))
    (config_dir / "train.json").write_text(json.dumps({
        "data": None, "split_seed": 42, "models": models, "workers": 1,
        "models_dir": str(tmp_path / "models"), "splits_dir": str(tmp_path / "processed"),
        "linear_regression": {"poly_degree": 2, "alphas": [0.01, 1, 100]},
        "random_forest": {"n_estimators": 5, "max_features": 0.66, "min_samples_leaf": 5,
                          "tune": False, "tune_subset": 100,
                          "grid": {"max_features": [0.5, 1.0], "min_samples_leaf": [5]}},
        "neural_network": {"epochs": 1, "params": str(params), "device": "cpu"},
    }))


def write_data_config(config_dir, csv, seed, n=5):
    (config_dir / "data.json").write_text(json.dumps(
        {"n_samples": n, "seed": seed, "lang": "python", "out": str(csv), "workers": 1}))


def build(config_dir, *targets):
    run.main([*targets, "--config-dir", str(config_dir), "--yes"])


def test_data_builds_then_skips(configs, fake_python_run, capsys):
    config_dir, csv, _ = configs
    build(config_dir, "data")
    assert len(pd.read_csv(csv)) == 5

    build(config_dir, "data")
    assert "already built" in capsys.readouterr().out
    assert len(pd.read_csv(csv)) == 5          # nothing appended


def test_data_refuses_when_config_changed(configs, fake_python_run):
    config_dir, csv, _ = configs
    build(config_dir, "data")
    write_data_config(config_dir, csv, seed=2)
    with pytest.raises(SystemExit, match="doesn't match"):
        build(config_dir, "data")


def test_viz_needs_data_first(configs):
    config_dir, _, _ = configs
    with pytest.raises(SystemExit, match="run.py data"):
        build(config_dir, "viz")


def test_all_then_clean(configs, fake_python_run, tmp_path):
    config_dir, csv, fig_dir = configs
    keep = csv.parent / "keep_me.csv"           # an unrelated file next to the data

    assert run.ALL_STEPS == ["data", "viz", "features", "train", "findings"]
    build(config_dir, *run.ALL_STEPS[:-1])     # findings needs trained models (covered by manual runs)
    keep.write_text("x\n")
    assert sorted(p.name for p in fig_dir.iterdir()) == run.FIGURES
    assert ds.meta_path(csv).exists()

    build(config_dir, "clean")
    assert not csv.exists() and not ds.meta_path(csv).exists()
    assert not fig_dir.exists()
    assert keep.exists()


def test_clean_cancelled_keeps_files(configs, fake_python_run, monkeypatch):
    config_dir, csv, _ = configs
    build(config_dir, "data")
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    run.main(["clean", "--config-dir", str(config_dir)])
    assert csv.exists()


# ---------------------------------------------------------------------------
# features + train
# ---------------------------------------------------------------------------

def test_features_need_data_first(configs):
    config_dir, _, _ = configs
    with pytest.raises(SystemExit, match="run.py data"):
        build(config_dir, "features")


def test_features_build_then_skip(configs, fake_python_run, tmp_path, capsys):
    config_dir, csv, _ = configs
    build(config_dir, "data", "features")
    out = tmp_path / "processed" / "d_lr_features.parquet"
    feats = pd.read_parquet(out)
    assert len(feats) == len(pd.read_csv(csv))
    assert list(feats.columns) == (ds_coefficients() + physics_columns()
                                   + ["KE_ratio", "log_KE_ratio", "Category"])
    build(config_dir, "features")
    assert "up to date" in capsys.readouterr().out


def test_train_needs_features_for_linear_regression(configs, fake_python_run, tmp_path):
    config_dir, csv, _ = configs
    write_train_config(config_dir, tmp_path, models=["linear_regression"])
    build(config_dir, "data")
    with pytest.raises(SystemExit, match="run.py features"):
        build(config_dir, "train")


def test_train_all_three_then_skip_then_clean(configs, fake_python_run, tmp_path, capsys):
    config_dir, csv, _ = configs
    write_data_config(config_dir, csv, seed=1, n=300)
    write_train_config(config_dir, tmp_path, models=["linear_regression", "random_forest", "neural_network"])
    build(config_dir, "data", "features", "train")

    split_file = tmp_path / "processed" / "splits_d_seed42.npz"
    assert split_file.is_file()
    for model in ("linear_regression", "random_forest", "neural_network"):
        folder = tmp_path / "models" / model / "d"
        metrics = json.loads((folder / "metrics.json").read_text())
        assert metrics["split"] == "test"
        assert set(metrics["raw_scale"]) == {"overall", "hetero", "hetero_excl_bist"}
    lr_dir = tmp_path / "models" / "linear_regression" / "d"
    assert len(pd.read_csv(lr_dir / "cv_results.csv")) == 3                      # one row per alpha
    assert json.loads((lr_dir / "config.json").read_text())["best_params"]["alpha"] in (0.01, 1, 100)

    # every model is scored on the same test rows
    n_test = len(np.load(split_file)["test"])
    for model in ("linear_regression", "random_forest", "neural_network"):
        assert json.loads((tmp_path / "models" / model / "d" / "metrics.json").read_text())["n_rows"] == n_test

    capsys.readouterr()
    build(config_dir, "train")
    assert capsys.readouterr().out.count("skipping") == 3

    build(config_dir, "clean")
    assert not (tmp_path / "models" / "random_forest" / "d").exists()
    assert not split_file.exists() and not csv.exists()


def test_random_forest_tuning_writes_cv_results(configs, fake_python_run, tmp_path):
    config_dir, csv, _ = configs
    write_data_config(config_dir, csv, seed=1, n=300)
    write_train_config(config_dir, tmp_path, models=["random_forest"])
    cfg = json.loads((config_dir / "train.json").read_text())
    cfg["random_forest"]["tune"] = True
    (config_dir / "train.json").write_text(json.dumps(cfg))
    build(config_dir, "data", "train")
    folder = tmp_path / "models" / "random_forest" / "d"
    assert len(pd.read_csv(folder / "cv_results.csv")) == 2                      # 2 grid combinations
    assert (folder / "metrics.json").is_file()


def ds_coefficients():
    return [f"c2_{f}" for f in "ABCD"] + [f"c3_{f}" for f in "ABCD"]


def test_unknown_target_rejected():
    with pytest.raises(SystemExit):
        run.parse_args(["visualizations"])


# ---------------------------------------------------------------------------
# Automatic names when a path is null / missing in the config
# ---------------------------------------------------------------------------

AUTO_DATA = {"n_samples": 2000, "seed": 35, "lang": "python", "out": None}


def test_auto_names_follow_data_config():
    csv = run.ROOT / "data" / "raw" / "python_seed35_n2000.csv"
    assert run.data_out(AUTO_DATA) == csv
    assert run.viz_input({"input": None, "out_dir": None}, AUTO_DATA) == csv
    assert run.viz_out_dir({}, AUTO_DATA) == run.ROOT / "results" / "visualizations" / "python_seed35_n2000"


def test_auto_names_change_with_n_samples():
    assert run.data_out({**AUTO_DATA, "n_samples": 500}).name == "python_seed35_n500.csv"


def test_user_names_override_auto_names():
    data_cfg = {**AUTO_DATA, "out": "data/raw/mine.csv"}
    assert run.data_out(data_cfg) == run.ROOT / "data" / "raw" / "mine.csv"
    # viz follows the user's data name unless it has its own
    assert run.viz_out_dir({"input": None, "out_dir": None}, data_cfg).name == "mine"
    viz_cfg = {"input": "data/raw/other.csv", "out_dir": "results/figs"}
    assert run.viz_input(viz_cfg, data_cfg) == run.ROOT / "data" / "raw" / "other.csv"
    assert run.viz_out_dir(viz_cfg, data_cfg) == run.ROOT / "results" / "figs"
