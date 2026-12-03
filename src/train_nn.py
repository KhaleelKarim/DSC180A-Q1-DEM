"""
train_nn.py -- Train the KE_ratio network on the full training split, for many epochs.

    python src/train_nn.py --run nn_v1 --epochs 200
    nohup python src/train_nn.py --run nn_v1 --epochs 200 > models/neural_network/nn_v1.log 2>&1 &   # background
    tail -f models/neural_network/nn_v1.log                                                          # watch it
    python src/train_nn.py --run nn_v1 --epochs 200 --resume       # continue after a crash / pod restart

Architecture and optimizer settings come from config/nn_best_params.json (written by tune_nn.py),
or from --params FILE. One "epoch" = one pass over all ~800k training rows.

Every epoch, models/neural_network/<run>/ gets:
    last.pt       everything needed to resume (model, optimizer, LR schedule, RNG, history)
    best.pt       the model with the lowest validation loss so far
    history.csv   epoch, train/val MSE (log space), learning rate, seconds
Training stops at --epochs, or earlier if val loss hasn't improved for --patience epochs.
Ctrl-C or a pod shutdown (SIGTERM) finishes the current epoch, saves, and exits cleanly.
At the end best.pt is scored on the TEST split (see evaluate_nn.py) -> metrics.json.
"""

import argparse
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import nn_common as nc  # noqa: E402
from src.evaluate_nn import evaluate_run  # noqa: E402

_stop_requested = False


def _request_stop(signum, frame):
    global _stop_requested
    if _stop_requested:                   # second Ctrl-C: give up immediately
        raise KeyboardInterrupt
    _stop_requested = True
    print(f"\n[{signal.Signals(signum).name}] Stopping after this epoch (checkpoint will be saved)...",
          flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the KE_ratio MLP for many epochs, with checkpoints.")
    p.add_argument("--run", required=True, help="run name -> models/neural_network/<run>/")
    p.add_argument("--epochs", type=int, default=200, help="total epochs (default 200)")
    p.add_argument("--resume", action="store_true", help="continue from models/neural_network/<run>/last.pt")
    p.add_argument("--params", type=nc.repo_path, default=nc.BEST_PARAMS,
                   help="params JSON (default config/nn_best_params.json; ignored with --resume)")
    p.add_argument("--data", type=nc.repo_path, default=nc.DEFAULT_CSV, help="simulation CSV")
    p.add_argument("--patience", type=int, default=20,
                   help="stop if val loss hasn't improved for this many epochs (default 20)")
    p.add_argument("--lr-patience", type=int, default=5,
                   help="halve the learning rate after this many epochs without improvement (default 5)")
    p.add_argument("--seed", type=int, default=42, help="split seed and training seed")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--runs-dir", type=nc.repo_path, default=nc.NN_DIR)
    p.add_argument("--splits-dir", type=nc.repo_path, default=nc.SPLITS_DIR,
                   help="where the shared train/val/test split file lives (default data/processed/)")
    p.add_argument("--no-eval", action="store_true", help="skip the test-set evaluation at the end")
    return p.parse_args(argv)


def main(argv=None):
    global _stop_requested
    _stop_requested = False
    args = parse_args(argv)
    run_dir = args.runs_dir / args.run
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"

    if args.resume and not last_path.is_file():
        raise SystemExit(f"--resume given but {nc.rel(last_path)} doesn't exist.")
    if not args.resume and last_path.is_file():
        raise SystemExit(f"{nc.rel(run_dir)} already has a checkpoint. Use --resume to continue it, "
                         f"or pick a new --run name.")

    device = nc.get_device(args.device)
    ckpt = nc.load_checkpoint(last_path, device) if args.resume else None
    data_csv = nc.repo_path(ckpt["data"]) if ckpt else args.data
    split_seed = ckpt["split_seed"] if ckpt else args.seed
    df = nc.load_data(data_csv)
    splits_dir = nc.repo_path(ckpt["splits_dir"]) if ckpt else args.splits_dir
    splits = nc.load_or_make_splits(df, data_csv, split_seed, splits_dir)
    train_df, val_df = df.iloc[splits["train"]], df.iloc[splits["val"]]

    # ---- build or restore everything ------------------------------------------------------------
    if ckpt:
        params = ckpt["params"]
        scaler = nc.Standardizer.from_state(ckpt["scaler"])
    else:
        params = nc.read_params(args.params)
        scaler = nc.Standardizer.fit(train_df[nc.FEATURES].to_numpy(), train_df[nc.TARGET].to_numpy())
        nc.set_seed(args.seed)

    model = nc.build_mlp(**params).to(device)
    opt = nc.build_optimizer(model, params)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=args.lr_patience)
    gen = torch.Generator().manual_seed(args.seed)
    history, best_val, best_epoch, start_epoch = [], float("inf"), 0, 0

    if ckpt:
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["optimizer_state"])
        sched.load_state_dict(ckpt["scheduler_state"])
        gen.set_state(ckpt["generator_state"])
        torch.set_rng_state(ckpt["torch_rng_state"])
        if device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu())
        history, best_val, best_epoch = ckpt["history"], ckpt["best_val"], ckpt["best_epoch"]
        start_epoch = ckpt["epoch"]
        print(f"Resuming {args.run} from epoch {start_epoch} (best val {best_val:.6g} at epoch {best_epoch})",
              flush=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps({
            "params": params, "params_file": nc.rel(args.params), "data": nc.rel(data_csv),
            "seed": args.seed, "patience": args.patience, "lr_patience": args.lr_patience,
            "device": str(device), "started": datetime.now().isoformat(timespec="seconds"),
        }, indent=2) + "\n")

    X_tr, y_tr = nc.to_device_tensors(train_df, scaler, device)
    X_va, y_va = nc.to_device_tensors(val_df, scaler, device)
    to_log_mse = scaler.y_std ** 2      # scaled MSE -> MSE of log(KE_ratio)
    n_weights = sum(p.numel() for p in model.parameters())
    print(f"Model: {params['n_layers']} x {params['width']} {params['activation']} "
          f"({n_weights:,} weights) | {len(train_df):,} train / {len(val_df):,} val rows | "
          f"batch {params['batch_size']}", flush=True)

    def checkpoint_state(epoch):
        return dict(
            epoch=epoch, params=params, scaler=scaler.state_dict(),
            model_state=model.state_dict(), optimizer_state=opt.state_dict(),
            scheduler_state=sched.state_dict(), generator_state=gen.get_state(),
            torch_rng_state=torch.get_rng_state(),
            cuda_rng_state=torch.cuda.get_rng_state() if device.type == "cuda" else None,
            history=history, best_val=best_val, best_epoch=best_epoch,
            data=nc.rel(data_csv), split_seed=split_seed, splits_dir=nc.rel(splits_dir),
        )

    # ---- the epoch loop ---------------------------------------------------------------------------
    old_handlers = {s: signal.signal(s, _request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    reason = "max epochs reached"
    try:
        epoch = start_epoch
        if epoch - best_epoch >= args.patience and epoch > 0:
            reason = "early stopping (already triggered before resume)"
        while epoch < args.epochs and reason == "max epochs reached":
            t0 = time.time()
            train_loss = nc.train_one_epoch(model, opt, X_tr, y_tr, params["batch_size"], gen) * to_log_mse
            val_loss = nc.evaluate_loss(model, X_va, y_va) * to_log_mse
            if not np.isfinite(val_loss):
                raise SystemExit(f"Val loss became {val_loss} at epoch {epoch + 1}; try a lower learning rate.")
            sched.step(val_loss)
            epoch += 1

            improved = val_loss < best_val
            if improved:
                best_val, best_epoch = val_loss, epoch
            history.append({"epoch": epoch, "train_mse_log": train_loss, "val_mse_log": val_loss,
                            "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
            state = checkpoint_state(epoch)
            if improved:
                nc.save_checkpoint(best_path, **state)
            nc.save_checkpoint(last_path, **state)
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

            print(f"epoch {epoch:4d}/{args.epochs}  train {train_loss:.6f}  val {val_loss:.6f}  "
                  f"lr {opt.param_groups[0]['lr']:.2e}  {history[-1]['seconds']:.1f}s"
                  f"{'  *best*' if improved else ''}", flush=True)

            if epoch - best_epoch >= args.patience:
                reason = f"early stopping (no val improvement for {args.patience} epochs)"
            if _stop_requested:
                reason = "interrupted"
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)

    print(f"\nStopped: {reason}. Best val MSE (log space) {best_val:.6g} at epoch {best_epoch}.", flush=True)
    if reason == "interrupted":
        print(f"Continue with: python src/train_nn.py --run {args.run} --epochs {args.epochs} --resume")
        return
    if not args.no_eval and best_path.is_file():
        evaluate_run(run_dir, "test", device, df=df)


if __name__ == "__main__":
    main()
