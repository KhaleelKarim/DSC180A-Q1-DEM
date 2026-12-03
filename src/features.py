"""
features.py -- Engineered features for the LINEAR REGRESSION model (the `features` target).

    python run.py features                                  # uses config/features.json
    python src/features.py data/raw/python_seed42_n1000000.csv   # or call it directly

Only the linear regression uses this file. The random forest and the neural network read the
8 raw coefficients from the simulation CSV, because they can learn curved relationships on their
own. A linear model can only add up its inputs times weights, so we hand it physically
meaningful combinations (squares, products, bistability margins) as extra columns.

Every feature is computed from the coefficients of the SAME row only (never from KE_ratio and
never from statistics of other rows), so computing them before the train/test split leaks nothing.
Degree-2 polynomial terms of the 8 coefficients are NOT written here; the linear regression
pipeline creates them on the fly (src/train_models.py).

Output: data/processed/<csv stem>_lr_features.parquet with
    the 8 coefficients + the physics columns below + KE_ratio, log_KE_ratio, Category.
Parquet is a compressed column format: much smaller and faster to read than CSV.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.splits import FEATURES, load_data  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
C2, C3 = FEATURES[:4], FEATURES[4:]


def physics_features(x):
    """The 8 coefficients plus derived columns (ported from feature_engineering_seed35.py).

    Per family (A-D):
        c2_squared_F             c2^2
        c2_c3_interaction_F      c2 * c3
        bistability_margin_F     c2^2 - 4 c3       (> 0 means the spring is bistable: it can snap through)
        positive_energy_margin_F c3 - (2/9) c2^2   (> 0 means the strain energy stays positive)
        bistable_indicator_F     1 if bistable, else 0
    Across the 4 families:
        c2_mean, c2_std, c2_range, c3_mean, c3_std, c3_range, n_bistable_families
    """
    out = x[FEATURES].copy()
    c2 = x[C2].to_numpy(dtype=float)
    c3 = x[C3].to_numpy(dtype=float)
    bistability_margin = c2**2 - 4.0 * c3
    energy_margin = c3 - (2.0 / 9.0) * c2**2
    for i, name in enumerate("ABCD"):
        out[f"c2_squared_{name}"] = c2[:, i] ** 2
        out[f"c2_c3_interaction_{name}"] = c2[:, i] * c3[:, i]
        out[f"bistability_margin_{name}"] = bistability_margin[:, i]
        out[f"positive_energy_margin_{name}"] = energy_margin[:, i]
        out[f"bistable_indicator_{name}"] = (bistability_margin[:, i] > 0).astype(int)
    for family, values in [("c2", c2), ("c3", c3)]:
        out[f"{family}_mean"] = values.mean(axis=1)
        out[f"{family}_std"] = values.std(axis=1)
        out[f"{family}_range"] = values.max(axis=1) - values.min(axis=1)
    out["n_bistable_families"] = (bistability_margin > 0).sum(axis=1)
    return out


def physics_columns():
    """Names of the derived (non-coefficient) columns physics_features() adds."""
    dummy = pd.DataFrame(np.zeros((1, len(FEATURES))), columns=FEATURES)
    return [c for c in physics_features(dummy).columns if c not in FEATURES]


def default_out(csv):
    return PROCESSED_DIR / f"{Path(csv).stem}_lr_features.parquet"


def build_features(csv, out=None):
    """Read a simulation CSV, add the physics features, write Parquet. Returns the output path."""
    out = Path(out) if out else default_out(csv)
    df = load_data(csv)                                    # adds Category and log_KE_ratio
    feats = physics_features(df)
    for col in ("KE_ratio", "log_KE_ratio", "Category"):
        feats[col] = df[col].to_numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    print(f"[features] Wrote {len(feats):,} rows x {len(FEATURES)} coefficients + "
          f"{len(physics_columns())} physics features -> {out}", flush=True)
    return out


def read_features(path):
    return pd.read_parquet(path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python src/features.py DATA.csv [OUT.parquet]")
    build_features(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
