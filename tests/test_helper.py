"""src/helper.py: the shared evaluation metrics."""

import numpy as np
import pandas as pd
import pytest

from src.helper import COEFFICIENTS, evalute_model, log_metrics


class FixedPredictions:
    def __init__(self, pred):
        self.pred = np.asarray(pred, dtype=float)

    def predict(self, X):
        return self.pred


def dataset(ke):
    n = len(ke)
    df = pd.DataFrame(np.zeros((n, 8)), columns=COEFFICIENTS)
    df["KE_ratio"] = ke
    df["Category"] = ["het", "het_excl_bist"] * (n // 2)
    return df


def test_male_is_symmetric_factor_error():
    true = np.array([0.1, 0.1, 1.0, 1.0])
    pred = np.array([0.3, 0.1 / 3, 3.0, 1 / 3])         # every prediction off by a factor of 3
    m = log_metrics(true, pred)
    assert m["male"] == pytest.approx(np.log(3))           # 3x high and 3x low count the same
    assert m["male_factor"] == pytest.approx(3.0)
    assert m["median_symmetric_accuracy"] == pytest.approx(200.0)


def test_report_layout_and_no_log_mape():
    true = np.array([0.05, 0.5, 1.0, 2.0])
    scores = evalute_model(FixedPredictions(true * 1.1), dataset(true))
    assert set(scores) == {"raw_scale", "log_scale"}
    for scale in scores.values():
        assert set(scale) == {"overall", "hetero", "hetero_excl_bist"}
    log = scores["log_scale"]["overall"]
    assert set(log) == {"mse", "r2", "male", "male_factor", "median_symmetric_accuracy"}
    assert log["male_factor"] == pytest.approx(1.1)
    assert log["median_symmetric_accuracy"] == pytest.approx(10.0)
    assert scores["raw_scale"]["overall"]["mape"] == pytest.approx(0.1)   # plain MAPE on KE_ratio
