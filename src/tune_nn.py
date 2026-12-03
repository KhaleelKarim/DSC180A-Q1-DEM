"""
tune_nn.py -- Hyperparameter search for the KE_ratio neural network (Optuna).

    python src/tune_nn.py                                   # defaults below
    python src/tune_nn.py --n-train 100000 --trials 60 --max-epochs 40 --study nn_v1
    nohup python src/tune_nn.py --study nn_v1 > models/neural_network/tuning/nn_v1.log 2>&1 &   # background

Each "trial" trains one candidate network (layers, width, learning rate, ...) on a random
subset of the TRAIN split and scores it on a subset of the VAL split. Test rows are never used.
Bad trials are stopped early (pruned) once they fall behind the median trial.

Progress is stored in models/neural_network/tuning/<study>.db, so re-running the same command resumes
the search; --trials is the TOTAL number of finished trials wanted, not "this many more".
After every trial the best settings so far are written to config/nn_best_params.json,
which train_nn.py reads.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import nn_common as nc  # noqa: E402


def suggest_params(trial):
    """The search space. Edit here to widen or narrow it."""
    return {
        "n_layers": trial.suggest_int("n_layers", 2, 6),
        "width": trial.suggest_categorical("width", [64, 128, 256, 512]),
        "activation": trial.suggest_categorical("activation", ["relu", "silu", "gelu"]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.2),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024, 2048]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }


def make_objective(train_t, val_t, scaler, device, max_epochs, seed):
    """Returns the function Optuna calls once per trial. Its value is the val MSE in log space."""
    import optuna
    X_tr, y_tr = train_t
    X_va, y_va = val_t
    to_log_mse = scaler.y_std ** 2      # scaled MSE -> MSE of log(KE_ratio), same units as the RF

    def objective(trial):
        params = suggest_params(trial)
        nc.set_seed(seed + trial.number)
        model = nc.build_mlp(**params).to(device)
        opt = nc.build_optimizer(model, params)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        gen = torch.Generator().manual_seed(seed + trial.number)
        best, t0 = float("inf"), time.time()
        for epoch in range(max_epochs):
            nc.train_one_epoch(model, opt, X_tr, y_tr, params["batch_size"], gen)
            sched.step()
            val = nc.evaluate_loss(model, X_va, y_va) * to_log_mse
            if not np.isfinite(val):
                raise optuna.TrialPruned("loss became NaN/inf (learning rate too high?)")
            best = min(best, val)
            trial.report(val, epoch)
            if trial.should_prune():
                trial.set_user_attr("seconds", time.time() - t0)
                raise optuna.TrialPruned()
        trial.set_user_attr("seconds", time.time() - t0)
        return best

    return objective


def write_outputs(study, args):
    """Best params -> config/nn_best_params.json; every trial -> <study>_trials.csv."""
    import optuna
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        return
    best = study.best_trial
    out = {
        "params": best.params,
        "val_mse_log": best.value,
        "trial": best.number,
        "study": args.study,
        "n_train": args.n_train,
        "n_val": args.n_val,
        "max_epochs": args.max_epochs,
        "data": nc.rel(args.data),
        "updated": datetime.now().isoformat(timespec="seconds"),
    }
    args.params_out.parent.mkdir(parents=True, exist_ok=True)
    args.params_out.write_text(json.dumps(out, indent=2) + "\n")
    study.trials_dataframe().to_csv(args.storage_dir / f"{args.study}_trials.csv", index=False)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Optuna hyperparameter search for the KE_ratio MLP.")
    p.add_argument("--data", type=nc.repo_path, default=nc.DEFAULT_CSV, help="simulation CSV")
    p.add_argument("--study", default="nn_v1", help="study name; reuse it to resume")
    p.add_argument("--trials", type=int, default=60, help="total finished trials wanted (default 60)")
    p.add_argument("--max-epochs", type=int, default=40, help="epochs per trial (default 40)")
    p.add_argument("--n-train", type=int, default=100_000, help="rows sampled from the train split")
    p.add_argument("--n-val", type=int, default=20_000, help="rows sampled from the val split")
    p.add_argument("--seed", type=int, default=42, help="split seed and subset/model seed")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--storage-dir", type=nc.repo_path, default=nc.TUNING_DIR)
    p.add_argument("--splits-dir", type=nc.repo_path, default=nc.SPLITS_DIR)
    p.add_argument("--params-out", type=nc.repo_path, default=nc.BEST_PARAMS)
    return p.parse_args(argv)


def main(argv=None):
    import optuna
    args = parse_args(argv)
    device = nc.get_device(args.device)

    df = nc.load_data(args.data)
    splits = nc.load_or_make_splits(df, args.data, args.seed, args.splits_dir)
    rng = np.random.default_rng(args.seed)
    tr_rows = rng.choice(splits["train"], size=min(args.n_train, len(splits["train"])), replace=False)
    va_rows = rng.choice(splits["val"], size=min(args.n_val, len(splits["val"])), replace=False)
    train_df, val_df = df.iloc[tr_rows], df.iloc[va_rows]
    scaler = nc.Standardizer.fit(train_df[nc.FEATURES].to_numpy(), train_df[nc.TARGET].to_numpy())
    train_t = nc.to_device_tensors(train_df, scaler, device)
    val_t = nc.to_device_tensors(val_df, scaler, device)
    print(f"Tuning on {len(train_df):,} train rows / {len(val_df):,} val rows from {nc.rel(args.data)}",
          flush=True)

    args.storage_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=args.study,
        storage=f"sqlite:///{args.storage_dir / (args.study + '.db')}",
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    n_done = len(study.get_trials(states=finished))
    if n_done >= args.trials:
        print(f"Study '{args.study}' already has {n_done} finished trials (>= --trials {args.trials}).")
    else:
        print(f"Study '{args.study}': {n_done} finished trials so far, running until {args.trials}.",
              flush=True)
        study.optimize(
            make_objective(train_t, val_t, scaler, device, args.max_epochs, args.seed),
            callbacks=[optuna.study.MaxTrialsCallback(args.trials, states=finished),
                       lambda s, t: write_outputs(s, args)],
            gc_after_trial=True,
        )

    write_outputs(study, args)
    if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        print(f"\nBest val MSE (log space): {study.best_value:.6g}  (trial {study.best_trial.number})")
        print("Best params:", json.dumps(study.best_params, indent=2))
        print(f"Written to {nc.rel(args.params_out)}")
    else:
        print("No trial finished without being pruned; nothing written.")


if __name__ == "__main__":
    main()
