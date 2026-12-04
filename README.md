# Disorder DEM: Impact Mitigation in Nonlinear Spring Chains

DSC 180A capstone (UCSD Data Science). We simulate a 1-D chain of 20 masses connected by nonlinear springs and struck
by a small, fast impactor. This replicates the *Disorder DEM* paper (`references/`). The chain's 20 springs form
4 families, and each family has two coefficients (c₂, c₃). Those **8 coefficients** are the inputs. The output is the
**KE ratio**: how much kinetic energy reaches the far end compared to an all-linear chain. Lower means better impact
mitigation. We generate datasets of (8 coefficients → KE ratio) for data-science analysis.

## 1. Install

You need **Python 3.10 or newer** (tested with 3.11) and git.

```bash
git clone https://github.com/KhaleelKarim/DSC180A-Q1-DEM.git
cd DSC180A-Q1-DEM
```

Create a virtual environment, an isolated folder holding this project's packages, and activate it:

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Windows (Git Bash)
source .venv/Scripts/activate
# macOS / Linux / DSMLP
source .venv/bin/activate
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

**MATLAB is optional.** The build uses the Python simulation. MATLAB is only needed if you call
`src/dataset.py --lang matlab` yourself (see [Advanced](#6-advanced-calling-the-scripts-directly)).

## 2. Build

Run everything from the repository root:

```bash
python run.py all
```

| Command | What it does | Output (automatic names) |
|---|---|---|
| `python run.py data` | Simulates the designs described in `config/data.json` | `data/raw/<lang>_seed<seed>_n<n_samples>.csv` (+ `.meta.json`) |
| `python run.py viz` | Draws the exploratory figures from the dataset in `config/viz.json` | `results/visualizations/<dataset name>/` |
| `python run.py features` | Builds the engineered features for the linear regression (`config/features.json`) | `data/processed/<dataset name>_lr_features.parquet` |
| `python run.py train` | Trains linear regression, random forest and neural network on one shared split (`config/train.json`) | `models/<model>/<dataset name>/` (+ split file in `data/processed/`) |
| `python run.py findings` | Model-vs-simulator analysis: predicted vs actual, grouped Sobol indices, 2-D PDPs per family; then per-model interpretation: linear regression coefficients + CIs, random-forest split-value histograms, neural-network gradient maps checked against simulator finite differences (`config/findings.json`). Runs ~73k extra simulations once (~7 min, cached) | `results/model_performance_plots/`, `results/model_interpretation/` |
| `python run.py all` | `data`, `viz`, `features`, `train`, `findings` | all of the above |
| `python run.py clean` | Lists the outputs above (including trained model folders) and asks before deleting them | — |

For example, `"seed": 50` and `"n_samples": 100` produce `data/raw/python_seed50_n100.csv` and figures in
`results/visualizations/python_seed50_n100/`.

You can chain targets; they run in the order given, e.g. `python run.py clean all`.
Add `-y` to skip `clean`'s confirmation prompt.

**How long it takes.** About 0.1 s per design on a laptop: 100 designs take a few seconds and 2,000 about a minute.
360,000 designs take roughly 20+ minutes on DSMLP's 8 CPUs. On the 1M-row dataset, `train` takes the longest for the
neural network. It runs at most 200 epochs, but early stopping usually ends it sooner (`nn_v1` stopped at epoch 66).
The seconds per epoch for a run are in the `seconds` column of its `history.csv`. Remove `"neural_network"` from `"models"` in `config/train.json`
for a quick run.

**Re-running is safe.** If the dataset already exists and matches the config, `data` skips it. Because the automatic
name includes the seed and sample count, changing either one simply builds a new file. If you give your own `out` name
and then change the config, `data` refuses to mix old and new data: run `python run.py clean` first, or pick a new name.
`features` skips when its Parquet file is newer than the dataset. `train` skips every model whose folder already has
a `metrics.json`. An interrupted neural-network run resumes from its last checkpoint.

### How the models are trained (and why they are comparable)

All models use the **same dataset** (`config/train.json` → `data`) and the **same saved split**,
`data/processed/splits_<dataset>_seed42.npz`. The split is stratified by Category, so the mix of bistable and
non-bistable designs is the same in every part.

| Model | Inputs | Trained on | How settings are chosen |
|---|---|---|---|
| Linear regression, coefficients only (baseline; `linear_regression_coeffs`) | 8 coefficients | train (80%) | Nothing to tune (ordinary least squares) |
| Linear regression (Ridge) | 8 coefficients + physics features + their degree-2 terms | train (80%) | 5-fold cross-validation on train over Ridge `alpha` |
| Random forest | 8 coefficients | train (80%) | Fixed settings in the config (`"tune": true` runs a 3-fold CV grid on a train subset) |
| Neural network | 8 coefficients | train (80%) | Validation split (10%): early stopping, learning-rate schedule, best checkpoint |

- Every model predicts log(KE_ratio).
- The **test split (10%) is used once**, at the end, to write `metrics.json`, for all designs and for the
  het / het_excl_bist groups:
  - **Log scale (the main metrics):** MSE, R², **MALE** (mean absolute log error, mean |log(pred/true)|),
    **exp(MALE)** (the typical factor a prediction is off by, e.g. 1.24) and **median symmetric accuracy**
    (100·(exp(median |log(pred/true)|) − 1), a percentage without MAPE's flaws).
  - **Raw scale:** MSE, R² and plain MAPE, kept for comparison with earlier results.
  - MAPE is never computed on log values. log(KE_ratio) is 0 at KE_ratio = 1, so dividing by it blows up near
    KE_ratio = 1 regardless of model quality.
- The validation split is only read by the neural network.

> Note: `clean` deletes figures in `results/visualizations/`, which are tracked by git. They'll show as deleted in
> `git status` until you rebuild.

## 3. Configuration

Each target reads a JSON file in `config/`. Paths are relative to the repository root.
**Leave a path as `null` to get the automatic name**, or type your own to override it.

**`config/data.json`**

| Key | Meaning | `null` means |
|---|---|---|
| `n_samples` | Number of designs to simulate | — (required) |
| `seed` | Random seed for sampling designs (seeds are language-specific) | — (required) |
| `lang` | Simulation engine: `"python"` or `"matlab"` | — (required) |
| `out` | CSV to write | `data/raw/<lang>_seed<seed>_n<n_samples>.csv` |
| `workers` | Parallel processes | all available CPUs |

**`config/viz.json`**

| Key | Meaning | `null` means |
|---|---|---|
| `input` | Dataset CSV to plot | the file the `data` target writes |
| `out_dir` | Folder for the figures | `results/visualizations/<input file name without .csv>` |

So with both files' paths left as `null`, you only ever edit `n_samples`/`seed`, and `viz` follows `data`
automatically. Set `input` yourself to plot some other dataset, e.g. `"data/raw/matlab_uniform_5000.csv"`.

**`config/features.json`**

| Key | Meaning | `null` means |
|---|---|---|
| `input` | Dataset CSV to build features from | the file the `data` target writes |
| `out` | Parquet file to write | `data/processed/<input name>_lr_features.parquet` |

**`config/train.json`**

| Key | Meaning | `null` means |
|---|---|---|
| `data` | Dataset CSV all models train on. For real results: `"data/raw/python_seed42_n1000000.csv"` | the file the `data` target writes |
| `split_seed` | Seed of the shared train/val/test split (and of the models) | — (required) |
| `models` | Which of `linear_regression`, `random_forest`, `neural_network` to train | — |
| `models_dir` | Where model folders go | `models/` |
| `splits_dir` | Where the split file goes | `data/processed/` |
| `workers` | CPU cores for scikit-learn | all available CPUs |
| `linear_regression` | `poly_degree`, and the `alphas` to try in cross-validation | — |
| `random_forest` | `n_estimators`, `max_features`, `min_samples_leaf`; `tune`, `tune_subset`, `grid` for optional tuning | — |
| `neural_network` | `epochs`, `params` (architecture file from `src/tune_nn.py`); optional `patience`, `device` | — |

When training on a different dataset than the `data` target builds, also set `features.json` → `input` to that
same CSV, so the linear-regression features match.

## 4. Tests

```bash
pytest -m "not slow"   # fast tests
pytest                 # everything, including full simulations
```

## 5. Repository layout

```
run.py                     build script (targets: data, viz, features, train, all, clean)
config/                    one JSON settings file per target (+ nn_best_params.json from tuning)
src/
  dataset.py               dataset generation (called by `run.py data`)
  visualize_data.py        exploratory figures (called by `run.py viz`)
  features.py              linear-regression features (called by `run.py features`)
  splits.py                loading a dataset + the shared train/val/test split
  train_models.py          trains the models (called by `run.py train`)
  findings.py              model-vs-simulator analysis plots (called by `run.py findings`)
  interpretation.py        per-model interpretation plots (called by `run.py findings`)
  helper.py                shared evaluation (MSE / R2 / MAPE by group)
  nn_common.py, train_nn.py, tune_nn.py, evaluate_nn.py, plot_nn_*.py   neural-network scripts
  ...                      OAT (one-at-a-time sensitivity) helper scripts
simulation/
  python_simulation/       Python port of the simulation (default engine)
  matlab_simulation/       original MATLAB simulation from the paper's authors
data/raw/                  generated datasets (not tracked by git, except matlab_uniform_5000.csv)
data/processed/            features + split files (not tracked)
data/oat/                  one-at-a-time sensitivity sweeps
models/                    trained models, one folder per model and dataset (not tracked)
  linear_regression/  random_forest/  neural_network/
results/visualizations/    figures
notebooks/                 analysis notebooks
references/                papers (PDF + markdown)
tests/                     pytest suite
```

## 6. Advanced: calling the scripts directly

`run.py` is a thin wrapper. The underlying scripts offer more options:

```bash
python src/dataset.py 1000 --seed 3                         # -> data/raw/python_seed3_n1000.csv
python src/dataset.py 100 --lang matlab --seed 2            # use the MATLAB simulation
python src/dataset.py --designs data/raw/matlab_uniform_5000.csv   # re-run specific designs
python src/visualize_data.py data/raw/python_seed3_n1000.csv # figures incl. 06 (OAT sweeps)
python src/features.py data/raw/python_seed3_n1000.csv      # -> data/processed/python_seed3_n1000_lr_features.parquet
python src/tune_nn.py --study nn_v2                         # Optuna search -> config/nn_best_params.json
python src/train_nn.py --run nn_v2 --epochs 200             # -> models/neural_network/nn_v2/
python src/evaluate_nn.py --run nn_v2 --split val           # score a trained network on another split
```

Run `python src/dataset.py --help` (or any script with `--help`) for all flags.
