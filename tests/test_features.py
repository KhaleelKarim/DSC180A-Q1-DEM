"""src/features.py: the physics features for the linear regression."""

import numpy as np
import pandas as pd
import pytest

from src.features import build_features, physics_columns, physics_features

COEFS = [f"c2_{f}" for f in "ABCD"] + [f"c3_{f}" for f in "ABCD"]


def one_row():
    # family A bistable (c2^2 = 6400 > 4 c3 = 6000); B, C, D not
    return pd.DataFrame([[-80.0, -10.0, 0.0, -30.0, 1500.0, 100.0, 50.0, 400.0]], columns=COEFS)


def test_hand_computed_row():
    f = physics_features(one_row()).iloc[0]
    assert f["c2_squared_A"] == 6400
    assert f["c2_c3_interaction_A"] == -80 * 1500
    assert f["bistability_margin_A"] == 6400 - 4 * 1500
    assert f["positive_energy_margin_A"] == pytest.approx(1500 - (2 / 9) * 6400)
    assert f["bistable_indicator_A"] == 1
    assert f["bistable_indicator_B"] == 0
    assert f["n_bistable_families"] == 1
    assert f["c2_mean"] == pytest.approx(-30.0)
    assert f["c2_range"] == 80
    assert f["c3_std"] == pytest.approx(np.std([1500, 100, 50, 400]))


def test_no_target_leaks_into_features():
    df = one_row().assign(KE_ratio=0.5)
    out = physics_features(df)
    assert not any("KE" in c for c in out.columns)
    assert list(out.columns) == COEFS + physics_columns()


def test_build_features_writes_parquet(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.uniform(-100, 0, (20, 4)), columns=COEFS[:4])
    for c in COEFS[4:]:
        df[c] = rng.uniform(2500, 4000, 20)
    df["KE_ratio"] = rng.uniform(0.01, 2, 20)
    csv = tmp_path / "x.csv"
    df.to_csv(csv, index=False)
    out = build_features(csv, tmp_path / "x.parquet")
    back = pd.read_parquet(out)
    assert len(back) == 20
    np.testing.assert_allclose(back["log_KE_ratio"], np.log(df["KE_ratio"]))
    assert set(back["Category"]) <= {"het", "het_excl_bist"}
