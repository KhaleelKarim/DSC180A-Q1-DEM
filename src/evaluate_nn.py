"""
evaluate_nn.py -- Score a trained network on the held-out TEST split.

    python src/evaluate_nn.py --run nn_v1             # uses models/nn/nn_v1/best.pt
    python src/evaluate_nn.py --run nn_v1 --split val

Prints the same report as the random-forest notebook (src/helper.py: MSE / R2 / MAPE,
overall + het + het_excl_bist), on the log scale the network was trained on and on the raw
KE_ratio scale, and saves it to models/nn/<run>/metrics.json (metrics_val.json for --split val).
train_nn.py calls this automatically when training ends.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import nn_common as nc  # noqa: E402
from src.helper import display_eval, evalute_model  # noqa: E402


def evaluate_run(run_dir, split="test", device="auto", df=None, checkpoint="best.pt", verbose=True):
    """Load run_dir/<checkpoint>, score it on one split, write the metrics file, return the metrics."""
    run_dir = Path(run_dir)
    device = nc.get_device(device, verbose=verbose) if isinstance(device, str) else device
    ckpt = nc.load_checkpoint(run_dir / checkpoint, device)
    model, scaler = nc.model_from_checkpoint(ckpt, device)

    data_csv = nc.repo_path(ckpt["data"])
    if df is None:
        df = nc.load_data(data_csv)
    splits = nc.load_or_make_splits(df, data_csv, ckpt["split_seed"], nc.repo_path(ckpt["splits_dir"]))
    part = df.iloc[splits[split]]

    # helper.evalute_model always compares against the "KE_ratio" column, so for the log-scale
    # report hand it a copy where that column holds log values (same trick as the RF notebook).
    log_metrics = evalute_model(nc.NNPredictor(model, scaler, device, log_scale=True),
                                part.assign(KE_ratio=part[nc.TARGET]))
    raw_metrics = evalute_model(nc.NNPredictor(model, scaler, device), part)
    metrics = {"split": split, "n_rows": len(part), "checkpoint": checkpoint,
               "epoch": ckpt["epoch"], "log_scale": log_metrics, "raw_scale": raw_metrics}

    out = run_dir / ("metrics.json" if split == "test" else f"metrics_{split}.json")
    out.write_text(json.dumps(metrics, indent=2) + "\n")
    if verbose:
        print(f"\nEvaluating {nc.rel(run_dir / checkpoint)} (epoch {ckpt['epoch']}) "
              f"on {len(part):,} {split} rows")
        print("##### LOG SCALE #####")
        display_eval(log_metrics)
        print("##### RAW SCALE #####")
        display_eval(raw_metrics)
        print(f"Saved to {nc.rel(out)}")
    return metrics


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a trained KE_ratio network.")
    p.add_argument("--run", required=True, help="run name (folder under --runs-dir)")
    p.add_argument("--runs-dir", type=nc.repo_path, default=nc.NN_DIR)
    p.add_argument("--split", choices=["test", "val", "train"], default="test")
    p.add_argument("--checkpoint", default="best.pt", help="best.pt (default) or last.pt")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_dir = args.runs_dir / args.run
    if not (run_dir / args.checkpoint).is_file():
        raise SystemExit(f"No checkpoint at {run_dir / args.checkpoint}")
    evaluate_run(run_dir, args.split, args.device, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
