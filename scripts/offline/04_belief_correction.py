"""Offline-to-online belief-correction experiment -> Table 5.

Trains the belief-aware variants (and the DT baseline at p=0), then on a shifted
test set (doubled gamma-ray noise) measures RCR as the belief-correction rate p
sweeps {0, 0.05, 0.10, 0.20}. The encoder and action head are frozen at eval.

Example (smoke):
    python scripts/offline/04_belief_correction.py --epochs 5 --seeds 0 \
        --npz artifacts/processed/ddrl_small.npz --device cpu
"""
import argparse
import json
from pathlib import Path
import numpy as np
import _bootstrap  # noqa: F401

from geosteering_dt.config import Config, PROCESSED_DIR, ARTIFACTS
from geosteering_dt.data.loader import make_datasets
from geosteering_dt.training.trainer import Trainer, build_model, set_seed
from geosteering_dt.eval.offline_to_online import ShiftedStateDataset, run_correction_curve

VARIANTS = ["dt", "coupled", "bottleneck"]
P_VALUES = [0.0, 0.05, 0.10, 0.20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ddrl", "expert"], default="ddrl")
    ap.add_argument("--action", choices=["continuous", "discrete"], default="continuous")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--gr-sigma", type=float, default=1.0,
                    help="std of GR noise added to the shifted test set")
    ap.add_argument("--npz", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    npz = Path(args.npz) if args.npz else PROCESSED_DIR / f"{args.dataset}.npz"

    table = {v: {p: [] for p in P_VALUES} for v in args.variants}
    for variant in args.variants:
        for seed in args.seeds:
            print(f"\n### {variant} seed={seed}")
            cfg = Config()
            cfg.dataset = args.dataset
            cfg.model.variant = variant
            cfg.action.mode = args.action
            cfg.train.epochs = args.epochs
            cfg.train.seed = seed
            if args.device:
                cfg.train.device = args.device
            set_seed(seed)
            data = make_datasets(npz, cfg, seed=seed)
            cfg.model.state_dim = int(data["arr"]["states"].shape[1])
            max_ep_len = int(data["arr"]["ep_len"].max()) + 1
            model = build_model(cfg, "belief_dt", max_ep_len)
            out_dir = ARTIFACTS / "runs" / f"corr_{args.dataset}_{variant}_s{seed}"
            tr = Trainer(cfg, model, data["train"], data["val"], data["stats"], out_dir)
            tr.fit(epochs=args.epochs, eval_every=args.epochs)

            shifted = ShiftedStateDataset(data["test"], gr_sigma=args.gr_sigma, seed=seed)
            rows = run_correction_curve(tr, shifted, P_VALUES, seed=seed)
            for r in rows:
                table[variant][r["p"]].append(r["rcr"])

    # aggregate Table 5
    summary = {}
    for v in args.variants:
        summary[v] = {}
        for p in P_VALUES:
            vals = table[v][p]
            if vals:
                summary[v][str(p)] = {"rcr_mean": float(np.mean(vals)),
                                      "rcr_std": float(np.std(vals))}
    out = ARTIFACTS / "results" / f"{args.dataset}_belief_correction.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    print("\n==================== TABLE 5: RCR vs correction rate p ====================")
    header = "variant".ljust(12) + "".join(f"p={p}".ljust(18) for p in P_VALUES)
    print(header)
    for v in args.variants:
        line = v.ljust(12)
        for p in P_VALUES:
            cell = summary[v].get(str(p))
            line += (f"{cell['rcr_mean']:.3f}+/-{cell['rcr_std']:.3f}".ljust(18)
                     if cell else "-".ljust(18))
        print(line)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
