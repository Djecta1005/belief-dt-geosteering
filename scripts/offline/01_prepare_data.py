"""Prepare processed arrays from raw data.

Usage:
    python scripts/offline/01_prepare_data.py --dataset ddrl   [--max-episodes N]
    python scripts/offline/01_prepare_data.py --dataset expert
"""
import argparse
import _bootstrap  # noqa: F401

from geosteering_dt.config import PROCESSED_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ddrl", "expert"], required=True)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--expert-belief", choices=["point", "pf"], default="point",
                    help="expert belief: 'point' (no PF) or 'pf' (probabilistic)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.dataset == "ddrl":
        from geosteering_dt.data.ddrl_dataset import prepare_ddrl
        out = prepare_ddrl(out_path=args.out, max_episodes=args.max_episodes)
    else:
        from geosteering_dt.data.expert_dataset import prepare_expert
        out = prepare_expert(out_path=args.out, belief_source=args.expert_belief)

    import numpy as np
    d = np.load(out, allow_pickle=True)
    print(f"saved -> {out}")
    print(f"  rows={len(d['states'])}  episodes={len(d['ep_start'])}  "
          f"state_dim={d['states'].shape[1]}  "
          f"in_res_frac={float(d['in_res'].mean()):.3f}")


if __name__ == "__main__":
    main()
