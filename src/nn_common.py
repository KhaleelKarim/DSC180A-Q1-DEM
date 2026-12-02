"""
Shared pieces for the neural-network surrogate (used by tune_nn.py, train_nn.py, evaluate_nn.py).

Everything that must be *identical* between tuning, training and evaluation lives here:
    - how the CSV is loaded (Category + log_KE_ratio columns, same rules as notebooks/random_forest.ipynb)
    - the fixed train/val/test split (saved to disk once, reused by every script)
    - feature/target scaling (Standardizer)
    - the network architecture (build_mlp)
    - device choice (GPU if available, else CPU)
    - the training loop and checkpoint format
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import default_workers  # noqa: E402

FEATURES = ["c2_A", "c2_B", "c2_C", "c2_D", "c3_A", "c3_B", "c3_C", "c3_D"]
TARGET = "log_KE_ratio"          # the network learns log(KE_ratio); exp() turns predictions back

DEFAULT_CSV = PROJECT_ROOT / "data" / "raw" / "python_seed42_n1000000.csv"
NN_DIR = PROJECT_ROOT / "models" / "nn"                   # training runs + split files
TUNING_DIR = PROJECT_ROOT / "models" / "nn_tuning"        # Optuna databases
BEST_PARAMS = PROJECT_ROOT / "config" / "nn_best_params.json"

ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU, "tanh": nn.Tanh}


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def repo_path(p):
    """A path given on the command line, resolved relative to the repo root if not absolute."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def rel(p):
    """Path for printing/storing: relative to the repo root when possible."""
    p = Path(p).resolve()
    return str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def add_columns(df):
    """Add Category (het / het_excl_bist) and log_KE_ratio, exactly as the RF notebook does."""
    excl_bist = np.ones(len(df), dtype=bool)
    for fam in "ABCD":
        excl_bist &= (df[f"c2_{fam}"] ** 2 <= 4 * df[f"c3_{fam}"]).to_numpy()
    df["Category"] = np.where(excl_bist, "het_excl_bist", "het")
    df[TARGET] = np.log(df["KE_ratio"])
    return df


def load_data(csv=DEFAULT_CSV):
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


def splits_path(csv, seed=42, root=NN_DIR):
    return Path(root) / f"splits_{Path(csv).stem}_seed{seed}.npz"


def load_or_make_splits(df, csv, seed=42, root=NN_DIR):
    """Load the saved split for this CSV+seed, or create and save it the first time.
    Saving it guarantees tuning, training and evaluation all agree on which rows are test rows."""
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
    print(f"Saved new train/val/test split to {rel(path)}", flush=True)
    return splits


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------

class Standardizer:
    """Shift/scale each feature (and the target) to mean 0, std 1, using TRAINING statistics only.
    Needed because c3 spans 0..4000 while c2 spans -120..0."""

    def __init__(self, x_mean, x_std, y_mean, y_std):
        self.x_mean = np.asarray(x_mean, dtype=np.float64)
        self.x_std = np.asarray(x_std, dtype=np.float64)
        self.y_mean = float(y_mean)
        self.y_std = float(y_std)

    @classmethod
    def fit(cls, X, y):
        return cls(X.mean(axis=0), X.std(axis=0), y.mean(), y.std())

    def transform_x(self, X):
        return ((np.asarray(X, dtype=np.float64) - self.x_mean) / self.x_std).astype(np.float32)

    def transform_y(self, y):
        return ((np.asarray(y, dtype=np.float64) - self.y_mean) / self.y_std).astype(np.float32)

    def inverse_y(self, y_scaled):
        return np.asarray(y_scaled, dtype=np.float64) * self.y_std + self.y_mean

    def state_dict(self):
        return {"x_mean": self.x_mean.tolist(), "x_std": self.x_std.tolist(),
                "y_mean": self.y_mean, "y_std": self.y_std}

    @classmethod
    def from_state(cls, s):
        return cls(s["x_mean"], s["x_std"], s["y_mean"], s["y_std"])


# ---------------------------------------------------------------------------
# Device, seeds, model
# ---------------------------------------------------------------------------

def get_device(choice="auto", verbose=True):
    """'auto' -> the GPU if PyTorch can see one, otherwise the CPU."""
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but no GPU is visible to PyTorch.")
    device = torch.device(choice)
    if device.type == "cpu":
        torch.set_num_threads(default_workers())
        msg = f"No GPU in use; running on CPU with {torch.get_num_threads()} threads"
    else:
        msg = f"Using GPU: {torch.cuda.get_device_name(device)}"
    if verbose:
        print(msg, flush=True)
    return device


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)   # also seeds every GPU


def build_mlp(n_layers, width, activation="relu", dropout=0.0, **_ignored):
    """8 inputs -> n_layers hidden layers of `width` nodes -> 1 output.
    Extra keys (lr, batch_size, ...) are ignored so a whole params dict can be passed in."""
    act = ACTIVATIONS[activation]
    layers, n_in = [], len(FEATURES)
    for _ in range(n_layers):
        layers += [nn.Linear(n_in, width), act()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        n_in = width
    layers.append(nn.Linear(n_in, 1))
    return nn.Sequential(*layers)


def build_optimizer(model, params):
    return torch.optim.AdamW(model.parameters(), lr=params["lr"],
                             weight_decay=params.get("weight_decay", 0.0))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def to_device_tensors(df_part, scaler, device):
    """Scale one split and move it to the device ONCE (the whole set is only tens of MB),
    so batches are sliced on the GPU instead of being copied over on every step."""
    X = torch.from_numpy(scaler.transform_x(df_part[FEATURES].to_numpy())).to(device)
    y = torch.from_numpy(scaler.transform_y(df_part[TARGET].to_numpy())).unsqueeze(1).to(device)
    return X, y


def train_one_epoch(model, optimizer, X, y, batch_size, generator):
    """One pass over the training data in random order. Returns the mean (scaled) MSE."""
    model.train()
    n = X.shape[0]
    perm = torch.randperm(n, generator=generator).to(X.device)
    loss_fn = nn.MSELoss()
    total = torch.zeros((), device=X.device)
    for start in range(0, n, batch_size):
        b = perm[start:start + batch_size]
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(X[b]), y[b])
        loss.backward()
        optimizer.step()
        total += loss.detach() * len(b)
    return (total / n).item()


@torch.no_grad()
def predict_scaled(model, X, batch_size=65536):
    model.eval()
    return torch.cat([model(X[i:i + batch_size]) for i in range(0, X.shape[0], batch_size)])


@torch.no_grad()
def evaluate_loss(model, X, y, batch_size=65536):
    """Mean (scaled) MSE over a whole split."""
    return torch.mean((predict_scaled(model, X, batch_size) - y) ** 2).item()


# ---------------------------------------------------------------------------
# Prediction wrapper for src/helper.py
# ---------------------------------------------------------------------------

class NNPredictor:
    """Gives a trained network the scikit-learn style .predict(DataFrame) that
    src/helper.py::evalute_model expects. Returns KE_ratio (or log KE_ratio if log_scale=True)."""

    def __init__(self, model, scaler, device=None, log_scale=False):
        self.model = model
        self.scaler = scaler
        self.device = device or next(model.parameters()).device
        self.log_scale = log_scale

    def predict(self, X_df):
        X = torch.from_numpy(self.scaler.transform_x(pd.DataFrame(X_df)[FEATURES].to_numpy()))
        out = predict_scaled(self.model, X.to(self.device)).cpu().numpy().ravel()
        log_pred = self.scaler.inverse_y(out)
        return log_pred if self.log_scale else np.exp(log_pred)


# ---------------------------------------------------------------------------
# Checkpoints and params files
# ---------------------------------------------------------------------------

def save_checkpoint(path, **state):
    """Write to a temp file then rename, so a kill mid-save never leaves a corrupt checkpoint."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu"):
    """map_location lets a GPU-trained checkpoint load on a CPU-only machine (and vice versa)."""
    return torch.load(path, map_location=device, weights_only=False)


def model_from_checkpoint(ckpt, device):
    model = build_mlp(**ckpt["params"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, Standardizer.from_state(ckpt["scaler"])


def read_params(path=BEST_PARAMS):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Params file not found: {path}\nRun src/tune_nn.py first, or pass --params FILE.")
    data = json.loads(path.read_text())
    return data.get("params", data)   # accept either the tune_nn output or a bare params dict
