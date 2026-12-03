"""Code checks for the neural-network scripts (src/nn_common.py, tune_nn.py, train_nn.py, evaluate_nn.py).

These test the PLUMBING on a few thousand fake rows; they say nothing about how good a
trained model is (that is what src/evaluate_nn.py reports). Runs in a few seconds on CPU.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import nn_common as nc
from src import evaluate_nn, train_nn, tune_nn


@pytest.fixture
def fake_csv(tmp_path):
    """2,000 random designs with a smooth made-up KE_ratio, saved in the real CSV format."""
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({f"c2_{f}": rng.uniform(-120, 0, n) for f in "ABCD"})
    for f in "ABCD":
        df[f"c3_{f}"] = rng.uniform(0, 4000, n)
    df["KE_ratio"] = np.exp(0.01 * df["c2_A"] - 2e-4 * df["c3_B"] + 0.1 * rng.normal(size=n))
    path = tmp_path / "fake.csv"
    df.to_csv(path, index=False)
    return path


TINY_PARAMS = {"n_layers": 2, "width": 16, "activation": "relu", "dropout": 0.0,
               "lr": 3e-3, "batch_size": 128, "weight_decay": 1e-5}


@pytest.fixture
def params_file(tmp_path):
    path = tmp_path / "params.json"
    path.write_text(json.dumps({"params": TINY_PARAMS}))
    return path


# ---------------------------------------------------------------------------
# nn_common
# ---------------------------------------------------------------------------

def test_load_data_adds_columns(fake_csv):
    df = nc.load_data(fake_csv)
    assert set(df["Category"]) == {"het", "het_excl_bist"}
    np.testing.assert_allclose(df[nc.TARGET], np.log(df["KE_ratio"]))


def test_splits_are_deterministic_disjoint_and_complete(fake_csv, tmp_path):
    df = nc.load_data(fake_csv)
    a, b = nc.make_splits(df, seed=42), nc.make_splits(df, seed=42)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    all_rows = np.concatenate([a["train"], a["val"], a["test"]])
    assert len(all_rows) == len(np.unique(all_rows)) == len(df)
    assert len(a["test"]) == pytest.approx(0.1 * len(df), abs=2)

    # saved once, then reloaded identically
    saved = nc.load_or_make_splits(df, fake_csv, 42, tmp_path / "splits")
    again = nc.load_or_make_splits(df, fake_csv, 42, tmp_path / "splits")
    for k in saved:
        np.testing.assert_array_equal(saved[k], again[k])


def test_standardizer_round_trip():
    rng = np.random.default_rng(1)
    X, y = rng.uniform(0, 4000, (500, 8)), rng.normal(size=500)
    s = nc.Standardizer.fit(X, y)
    Xs = s.transform_x(X)
    np.testing.assert_allclose(Xs.mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(Xs.std(axis=0), 1, atol=1e-5)
    np.testing.assert_allclose(s.inverse_y(s.transform_y(y)), y, atol=1e-5)
    s2 = nc.Standardizer.from_state(json.loads(json.dumps(s.state_dict())))
    np.testing.assert_array_equal(s2.transform_x(X), Xs)


def test_build_mlp_shape():
    model = nc.build_mlp(n_layers=3, width=32, activation="silu", dropout=0.1, lr=1.0)
    assert model(torch.zeros(5, 8)).shape == (5, 1)
    assert sum(isinstance(m, torch.nn.Linear) for m in model) == 4


def test_get_device_auto():
    assert nc.get_device("auto", verbose=False).type == ("cuda" if torch.cuda.is_available() else "cpu")


def test_training_lowers_loss_and_predictor_works(fake_csv):
    df = nc.load_data(fake_csv)
    scaler = nc.Standardizer.fit(df[nc.FEATURES].to_numpy(), df[nc.TARGET].to_numpy())
    X, y = nc.to_device_tensors(df, scaler, torch.device("cpu"))
    nc.set_seed(0)
    model = nc.build_mlp(**TINY_PARAMS)
    opt = nc.build_optimizer(model, TINY_PARAMS)
    before = nc.evaluate_loss(model, X, y)
    gen = torch.Generator().manual_seed(0)
    for _ in range(3):
        nc.train_one_epoch(model, opt, X, y, 128, gen)
    assert nc.evaluate_loss(model, X, y) < before

    pred = nc.NNPredictor(model, scaler).predict(df[nc.FEATURES])
    assert pred.shape == (len(df),) and (pred > 0).all()
    log_pred = nc.NNPredictor(model, scaler, log_scale=True).predict(df[nc.FEATURES])
    np.testing.assert_allclose(np.exp(log_pred), pred, rtol=1e-6)


# ---------------------------------------------------------------------------
# train_nn + evaluate_nn
# ---------------------------------------------------------------------------

def _train(fake_csv, params_file, runs_dir, run, epochs, *extra):
    train_nn.main(["--run", run, "--epochs", str(epochs), "--data", str(fake_csv),
                   "--params", str(params_file), "--runs-dir", str(runs_dir),
                   "--splits-dir", str(runs_dir / "splits"), "--device", "cpu", *extra])


def test_train_writes_outputs_and_metrics(fake_csv, params_file, tmp_path):
    runs = tmp_path / "runs"
    _train(fake_csv, params_file, runs, "r", 3)
    run_dir = runs / "r"
    for f in ("last.pt", "best.pt", "history.csv", "config.json", "metrics.json"):
        assert (run_dir / f).is_file(), f
    hist = pd.read_csv(run_dir / "history.csv")
    assert list(hist["epoch"]) == [1, 2, 3]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["split"] == "test"
    assert set(metrics["raw_scale"]) == {"overall", "hetero", "hetero_excl_bist"}

    # evaluate_nn can also be run by hand, on another split
    evaluate_nn.main(["--run", "r", "--runs-dir", str(runs), "--split", "val", "--device", "cpu"])
    assert (run_dir / "metrics_val.json").is_file()


def test_refuses_to_overwrite_without_resume(fake_csv, params_file, tmp_path):
    runs = tmp_path / "runs"
    _train(fake_csv, params_file, runs, "r", 1, "--no-eval")
    with pytest.raises(SystemExit, match="--resume"):
        _train(fake_csv, params_file, runs, "r", 2, "--no-eval")


def test_resume_matches_uninterrupted_run(fake_csv, params_file, tmp_path):
    runs = tmp_path / "runs"
    _train(fake_csv, params_file, runs, "straight", 4, "--no-eval")
    _train(fake_csv, params_file, runs, "split", 2, "--no-eval")
    _train(fake_csv, params_file, runs, "split", 4, "--no-eval", "--resume")

    a = nc.load_checkpoint(runs / "straight" / "last.pt")
    b = nc.load_checkpoint(runs / "split" / "last.pt")
    assert a["epoch"] == b["epoch"] == 4
    assert list(pd.read_csv(runs / "split" / "history.csv")["epoch"]) == [1, 2, 3, 4]
    for k in a["model_state"]:
        torch.testing.assert_close(a["model_state"][k], b["model_state"][k])


# ---------------------------------------------------------------------------
# tune_nn
# ---------------------------------------------------------------------------

def test_tune_writes_params_and_resumes(fake_csv, tmp_path):
    optuna = pytest.importorskip("optuna")
    out = tmp_path / "best.json"
    common = ["--data", str(fake_csv), "--study", "t", "--max-epochs", "2", "--n-train", "500",
              "--n-val", "100", "--device", "cpu", "--storage-dir", str(tmp_path / "tuning"),
              "--splits-dir", str(tmp_path / "splits"), "--params-out", str(out)]
    tune_nn.main(["--trials", "2", *common])
    best = json.loads(out.read_text())
    assert set(TINY_PARAMS) <= set(best["params"])
    assert (tmp_path / "tuning" / "t_trials.csv").is_file()

    tune_nn.main(["--trials", "3", *common])          # resumes: only one more trial
    study = optuna.load_study(study_name="t", storage=f"sqlite:///{tmp_path / 'tuning' / 't.db'}")
    assert len(study.trials) == 3

    # the tuned params file is directly usable by train_nn
    train_nn.main(["--run", "from_tune", "--epochs", "1", "--data", str(fake_csv), "--params", str(out),
                   "--runs-dir", str(tmp_path / "splits"), "--splits-dir", str(tmp_path / "splits"),
                   "--device", "cpu", "--no-eval"])
