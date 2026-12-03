"""
splits.py -- Loading a simulation CSV and the ONE train/val/test split every model shares.

All three models (linear regression, random forest, neural network) call load_or_make_splits()
with the same CSV and seed, so they train on exactly the same rows and are scored on exactly
the same test rows. The split is saved to data/processed/splits_<csv stem>_seed<seed>.npz the
first time and reloaded afterwards.

This module has no torch dependency, so the scikit-learn models can use it without PyTorch.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FEATURES = ["c2_A", "c2_B", "c2_C", "c2_D", "c3_A", "c3_B", "c3_C", "c3_D"]
TARGET = "log_KE_ratio"          # every model learns log(KE_ratio); exp() turns predictions back

SPLITS_DIR = PROJECT_ROOT / "data" / "processed"


def add_columns(df):
    """Add Category (het / het_excl_bist) and log_KE_ratio, exactly as the RF notebook does.
    het_excl_bist = no family is bistable (c2^2 <= 4 c3 for all four); het = at least one is."""
    excl_bist = np.ones(len(df), dtype=bool)
    for fam in "ABCD":
        excl_bist &= (df[f"c2_{fam}"] ** 2 <= 4 * df[f"c3_{fam}"]).to_numpy()
    df["Category"] = np.where(excl_bist, "het_excl_bist", "het")
    df[TARGET] = np.log(df["KE_ratio"])
    return df


def load_data(csv):
    """Read a simulation CSV and add the derived columns. Rows with a failed run (NaN) are an error."""
    df = pd.read_csv(csv, engine="pyarrow")
    if df["KE_ratio"].isna().any() or (df["KE_ratio"] <= 0).any():
        raise ValueError(f"{csv} has NaN or non-positive KE_ratio values; clean them first.")
    return add_columns(df)


def make_splits(df, seed=42, val_frac=0.1, test_frac=0.1):
    """Stratified (by Category) train/val/test split. Returns row positions for each part."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(df))
    strat = df["Category"].to_numpy()
    train_val, test = train_test_split(idx, test_size=test_frac, stratify=strat, random_state=seed)
    train, val = train_test_split(train_val, test_size=val_frac / (1 - test_frac),
                                  stratify=strat[train_val], random_state=seed)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def splits_path(csv, seed=42, root=SPLITS_DIR):
    return Path(root) / f"splits_{Path(csv).stem}_seed{seed}.npz"


def load_or_make_splits(df, csv, seed=42, root=SPLITS_DIR):
    """Load the saved split for this CSV+seed, or create and save it the first time.
    Saving it guarantees every model and script agrees on which rows are test rows."""
    path = splits_path(csv, seed, root)
    if path.exists():
        z = np.load(path)
        if int(z["n_rows"]) != len(df):
            raise ValueError(f"{path} was made for {int(z['n_rows'])} rows but the CSV has {len(df)}. "
                             f"Delete the split file if the CSV really changed.")
        return {k: z[k] for k in ("train", "val", "test")}
    splits = make_splits(df, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, n_rows=len(df), **splits)
    print(f"Saved new train/val/test split to {_rel(path)}", flush=True)
    return splits


def _rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p)
