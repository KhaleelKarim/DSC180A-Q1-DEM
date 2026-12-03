"""
evaluate_nn.py -- Score a trained network on the held-out TEST split.

    python src/evaluate_nn.py --run nn_v1             # uses models/neural_network/nn_v1/best.pt
    python src/evaluate_nn.py --run nn_v1 --split val

Prints the shared report (src/helper.py; log scale: MSE / R2 / MALE / median symmetric accuracy,
raw scale: MSE / R2 / MAPE; overall + het + het_excl_bist) and saves it to
models/neural_network/<run>/metrics.json (metrics_val.json for --split val).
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

    # NNPredictor returns KE_ratio; the helper computes both the log-scale and raw-scale metrics.
    scores = evalute_model(nc.NNPredictor(model, scaler, device), part)
    metrics = {"split": split, "n_rows": len(part), "checkpoint": checkpoint,
               "epoch": ckpt["epoch"], **scores}

    out = run_dir / ("metrics.json" if split == "test" else f"metrics_{split}.json")
    out.write_text(json.dumps(metrics, indent=2) + "\n")
    if verbose:
        print(f"\nEvaluating {nc.rel(run_dir / checkpoint)} (epoch {ckpt['epoch']}) "
              f"on {len(part):,} {split} rows")
        display_eval(scores)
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
