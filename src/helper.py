"""
Helpers for model evaluation (shared by all three models).

Two scales are reported:

raw_scale  (KE_ratio itself)
    mse, r2   squared error and R^2 of KE_ratio
    mape      plain mean absolute percentage error, mean(|pred - true| / true).
              Kept for comparison with earlier results, but note its flaws: it is asymmetric
              (3x too high = 200%, 3x too low = 67%) and dominated by designs with tiny KE_ratio.

log_scale  (log KE_ratio, the quantity every model is trained on)
    mse, r2       squared error and R^2 of log(KE_ratio)
    male          mean absolute log error, mean(|log pred - log true|) = mean(|log(pred / true)|).
                  Measures BY WHAT FACTOR predictions are off; symmetric, and the same for
                  small and large KE_ratio.
    male_factor   exp(male): the typical multiplicative error, e.g. 1.24 = "off by a factor of ~1.24".
    median_symmetric_accuracy
                  100 * (exp(median |log(pred / true)|) - 1), in percent (Morley et al., 2018):
                  "the typical prediction is off by this many percent", without MAPE's flaws.

MAPE is deliberately NOT computed on the log values: log(KE_ratio) is 0 at KE_ratio = 1,
so dividing by it explodes for designs near KE_ratio = 1 regardless of model quality.
"""

import numpy as np
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score

COEFFICIENTS = ["c2_A", "c2_B", "c2_C", "c2_D", "c3_A", "c3_B", "c3_C", "c3_D"]
GROUPS = {
    "overall": "Model Evaluation over all Data",
    "hetero": "Model Evaluation over all Heterogeneous Rows",
    "hetero_excl_bist": "Model Evaluation over all Heterogeneous Rows Excluding Bistability",
}
RAW_KEYS = ["mse", "r2", "mape"]
LOG_KEYS = ["mse", "r2", "male", "male_factor", "median_symmetric_accuracy"]


def raw_metrics(y_true, y_pred):
    """Metrics on the KE_ratio scale. y_true, y_pred: positive KE ratios."""
    return {"mse": mean_squared_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
            "mape": mean_absolute_percentage_error(y_true, y_pred)}


def log_metrics(y_true, y_pred):
    """Metrics on the log(KE_ratio) scale. y_true, y_pred: positive KE ratios (logged here)."""
    log_true, log_pred = np.log(y_true), np.log(y_pred)
    abs_log_err = np.abs(log_pred - log_true)
    male = float(abs_log_err.mean())
    return {"mse": mean_squared_error(log_true, log_pred),
            "r2": r2_score(log_true, log_pred),
            "male": male,
            "male_factor": float(np.exp(male)),
            "median_symmetric_accuracy": float(100 * (np.exp(np.median(abs_log_err)) - 1))}


def evalute_model(model, dataset, features=None):
    """
    model: anything with a .predict() that returns KE_ratio (NOT log KE_ratio). Models trained on
           log(KE_ratio) are wrapped so their predictions are exponentiated first
           (ExpPredictions in src/train_models.py, NNPredictor in src/nn_common.py).
    dataset: DataFrame with the model's input columns, a "Category" column
             (het / het_excl_bist) and a "KE_ratio" column
    features: the columns passed to model.predict (default: the 8 coefficients).
              The linear regression passes its engineered feature columns here.
    return: {"raw_scale": {group: {mse, r2, mape}},
             "log_scale": {group: {mse, r2, male, male_factor, median_symmetric_accuracy}}}
            with group in overall / hetero / hetero_excl_bist
    """
    features = COEFFICIENTS if features is None else list(features)
    y_true_all = dataset["KE_ratio"].to_numpy(dtype=float)
    y_pred_all = np.asarray(model.predict(dataset[features]), dtype=float).ravel()
    category = dataset["Category"].to_numpy()
    masks = {
        "overall": np.ones(len(dataset), dtype=bool),       # entire dataset
        "hetero": category == "het",                        # >= 1 bistable family
        "hetero_excl_bist": category == "het_excl_bist",    # no bistable family
    }

    results = {"raw_scale": {}, "log_scale": {}}
    for name, mask in masks.items():
        if mask.sum() < 2:   # tiny test datasets can leave a group (nearly) empty
            results["raw_scale"][name] = dict.fromkeys(RAW_KEYS, float("nan"))
            results["log_scale"][name] = dict.fromkeys(LOG_KEYS, float("nan"))
            continue
        y_true, y_pred = y_true_all[mask], y_pred_all[mask]
        results["raw_scale"][name] = raw_metrics(y_true, y_pred)
        results["log_scale"][name] = log_metrics(y_true, y_pred)
    return results


def display_eval(model_eval_dict):
    """
    model_eval_dict: The output of evalute_model
    return: Nothing, just prints out the evaluation metrics
    """
    for group, title in GROUPS.items():
        raw = model_eval_dict["raw_scale"][group]
        log = model_eval_dict["log_scale"][group]
        print("======================================================")
        print(title)
        print("  Log scale (log KE_ratio):")
        print(f"    MSE:  {log['mse']:.6g}")
        print(f"    R2:   {log['r2']:.6g}")
        print(f"    MALE: {log['male']:.6g}   (exp(MALE) = {log['male_factor']:.4f}: "
              f"typical factor the prediction is off by)")
        print(f"    Median symmetric accuracy: {log['median_symmetric_accuracy']:.2f}%")
        print("  Raw scale (KE_ratio):")
        print(f"    MSE:  {raw['mse']:.6g}")
        print(f"    R2:   {raw['r2']:.6g}")
        print(f"    MAPE: {100 * raw['mape']:.2f}%")
        print("======================================================\n")
