import argparse
import os
import sys
from pathlib import Path

import numpy as np

from geosteering_dt.sim import ACTIONS

SEEDS = (0, 1, 7, 123)
EPISODE_SEED = 3
OUT = Path(__file__).resolve().parent / "data" / "original_sim.npz"


def original_env(src: str):
    os.chdir(src)
    sys.path.insert(0, src)
    import geosteering_v2 as g
    g.Geosteering.TrueBoundary1 = lambda self: -self.boundary.copy()
    env = g.Geosteering(pf=True, best=5)
    env.nParticles = 200
    env.nSteps = 1450
    env.nDecisions = env.nSteps // env.DecisionFreq
    env.nDiscretizations = env.nSteps + env.DecisionFreq
    return env


def main():
    p = argparse.ArgumentParser(description="Save the outputs of the original simulator that tests/test_sim.py checks against.")
    p.add_argument("src", help="folder of the original simulator (geosteering_v2.py)")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    out = args.out.resolve()
    env = original_env(args.src)
    ref = {"kde": env.kde, "zero_frac": env.zero_frac, "n_disc": env.nDiscretizations}
    for seed in SEEDS:
        np.random.seed(seed)
        env.boundary = np.zeros(env.nDiscretizations + 1)
        env.TrueBoundaryFunc()
        ref[f"boundary_{seed}"] = env.boundary.copy()
    np.random.seed(EPISODE_SEED)
    env.reset()
    ref["episode_boundary"] = env.boundary.copy()
    rng = np.random.default_rng(0)
    actions, rewards = [], []
    for _ in range(env.nDecisions):
        a = int(rng.integers(len(ACTIONS)))
        _, r, done, _ = env.pf_step(a)
        actions.append(a)
        rewards.append(r)
    if not done:
        raise SystemExit("the original episode did not end after its last decision")
    ref.update(actions=np.array(actions), rewards=np.array(rewards), bitdepth=np.asarray(env.bitdepth), gamma=np.asarray(env.gamma))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **ref)
    print(f"saved {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
