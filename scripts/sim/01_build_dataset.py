"""Build the offline dataset by running the DRL+PF demonstrator in the ICCS simulator (truth recorded).

    python scripts/sim/01_build_dataset.py --episodes 12000 --workers 24      # -> artifacts/processed/sim.npz
    python scripts/sim/01_build_dataset.py --episodes 200 --out artifacts/processed/sim_small.npz
"""
import argparse
from pathlib import Path
import time

import _bootstrap  # noqa: F401
import numpy as np

from geosteering_dt.config import PROCESSED_DIR
from geosteering_dt.data.sim_dataset import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=12000)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--epsilons", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    ap.add_argument("--noise", type=float, default=0.01, help="GR noise, fraction of the log's range")
    ap.add_argument("--particles", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default=str(PROCESSED_DIR / "sim.npz"))
    args = ap.parse_args()

    t0 = time.time()
    out = build(Path(args.out), args.episodes, args.first_seed, args.epsilons, args.noise, args.particles,
                args.workers)
    d = np.load(out)
    print(f"saved -> {out}  ({(time.time() - t0) / 60:.1f} min)")
    print(f"  rows={len(d['states'])} episodes={len(d['ep_start'])} obs_dim={d['states'].shape[1]} "
          f"in_res={d['in_res'].mean():.3f}")
    for e in sorted(set(d["ep_eps"].tolist())):
        m = d["ep_eps"] == e
        print(f"  epsilon {e:.1f}: {m.sum():5d} wells  RCR mean {d['ep_rcr'][m].mean():.3f}  "
              f"return mean {d['ep_reward'][m].mean():.0f}")


if __name__ == "__main__":
    main()
