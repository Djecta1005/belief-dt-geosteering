"""Run the 4-variant comparison across seeds -> Tables 3 & 4 (mean +/- std).

Trains {dt, parallel, coupled, bottleneck} for the requested seeds, evaluates on
the held-out test split, and writes an aggregated results table.

Example (smoke):
    python scripts/offline/03_run_experiments.py --epochs 5 --seeds 0 1 \
        --npz artifacts/processed/ddrl_small.npz --device cpu
Full protocol:
    python scripts/offline/03_run_experiments.py --epochs 200 --seeds 0 1 2 3
"""
import argparse
import json
from pathlib import Path
import numpy as np
import _bootstrap  # noqa: F401
from torch.utils.data import DataLoader

from geosteering_dt.config import Config, PROCESSED_DIR, ARTIFACTS
from geosteering_dt.data.loader import make_datasets
from geosteering_dt.training.trainer import Trainer, build_model, set_seed

VARIANTS = ["dt", "parallel", "coupled", "bottleneck"]


def train_one(variant, seed, npz, args):
    cfg = Config()
    cfg.dataset = args.dataset
    cfg.model.variant = variant
    cfg.action.mode = args.action
    cfg.train.epochs = args.epochs
    cfg.train.seed = seed
    cfg.train.lambda_belief = args.lambda_belief
    if args.device:
        cfg.train.device = args.device
    set_seed(seed)
    data = make_datasets(npz, cfg, seed=seed)
    cfg.model.state_dim = int(data["arr"]["states"].shape[1])
    max_ep_len = int(data["arr"]["ep_len"].max()) + 1
    model = build_model(cfg, "belief_dt", max_ep_len)
    out_dir = ARTIFACTS / "runs" / f"{args.dataset}_{variant}_{args.action}_s{seed}"
    tr = Trainer(cfg, model, data["train"], data["val"], data["stats"], out_dir)
    tr.fit(epochs=args.epochs, eval_every=max(1, args.epochs // 4))
    test = tr.evaluate(loader=DataLoader(data["test"], batch_size=cfg.train.batch_size))
    return test


def agg(rows, key):
    vals = [r[key] for r in rows if key in r and r[key] == r[key]]
    if not vals:
        return None
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ddrl", "expert"], default="ddrl")
    ap.add_argument("--action", choices=["continuous", "discrete"], default="continuous")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--lambda-belief", type=float, default=1.0)
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--npz", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    npz = Path(args.npz) if args.npz else PROCESSED_DIR / f"{args.dataset}.npz"

    results = {}
    for variant in args.variants:
        per_seed = []
        for seed in args.seeds:
            print(f"\n### {variant} seed={seed}")
            per_seed.append(train_one(variant, seed, npz, args))
        results[variant] = per_seed

    # build summary tables
    summary = {}
    for variant, rows in results.items():
        summary[variant] = {}
        for key in ["val_mse", "action_acc", "rcr", "violations",
                    "top_err", "base_err", "mean_err"]:
            a = agg(rows, key)
            if a is not None:
                summary[variant][key] = {"mean": a[0], "std": a[1]}

    out = ARTIFACTS / "results" / f"{args.dataset}_{args.action}_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "raw": results}, indent=2))

    print("\n==================== SUMMARY ====================")
    print(f"{'variant':12s} {'val_mse':>16s} {'rcr':>14s} {'violations':>14s} {'mean_err':>14s}")
    for v in args.variants:
        s = summary[v]
        def fmt(k):
            return f"{s[k]['mean']:.3f}+/-{s[k]['std']:.3f}" if k in s else "      -      "
        print(f"{v:12s} {fmt('val_mse'):>16s} {fmt('rcr'):>14s} "
              f"{fmt('violations'):>14s} {fmt('mean_err'):>14s}")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
