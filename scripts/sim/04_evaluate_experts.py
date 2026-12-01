"""Compare the trained models with the 172 human experts of the Geosteering World Cup 2021, round 1.

    python scripts/sim/04_evaluate_experts.py --runs 'artifacts/runs_sim/*_K20_h2_s*'   # -> artifacts/results/experts_*.csv

Steering (experts_steer.csv): every model, and the DRL+PF demonstrator, starts from each player's own path just
before VS = 1000 m and drills the rest of the round-1 geology in the simulator analog (geosteering_dt.eval.experts);
its RCR is set against the player's over the same stretch. The sensor noise of a start is the same for every model.
Belief (experts_belief.csv): along each player's own path, the belief models' predicted distance to the base against
the player's own interpretation of the base at the bit, both against the truth (m). Actions (experts_action.csv):
the agreement of each model's next move with the player's along the player's path.
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from geosteering_dt.config import ARTIFACTS

SEED0 = 50_000


def _setups(an, players):
    b = an.boundary()
    return [{"boundary": b, "start": an.path(p, 50)} for p in players]


def _job(job):
    kind, path, noise = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from geosteering_dt.eval.closed_loop import demonstrator_rollout, load_checkpoint, rollout
    from geosteering_dt.eval.experts import Analog, load_round1, sim_rcr, teacher_forced
    from geosteering_dt.sim import GeosteeringSim, SimConfig
    vs_a, sh_a, players = load_round1()
    an = Analog(vs_a, sh_a)
    seeds = [SEED0 + i for i in range(len(players))]
    if kind == "demonstrator":
        lo, hi = path
        rows = demonstrator_rollout(seeds[lo:hi], SimConfig(gr_noise_rel=noise), keep=True,
                                    setups=_setups(an, players[lo:hi]))
        return {"steer": [{"player": p.pid, "model": "demonstrator", "variant": "demonstrator", "group": "demonstrator",
                           "rcr": sim_rcr(r["bitdepth"], r["boundary"], an.x_end(p))}
                          for p, r in zip(players[lo:hi], rows)]}
    model, norm, ck = load_checkpoint(Path(path))
    import re
    meta = json.loads((Path(path).parent / "meta.json").read_text())
    run = Path(path).parent.name
    m = re.match(r"^[a-z]+_K\d+_h\d+(.*)_s\d+$", run)
    tag = {"model": run, "variant": meta["variant"], "group": meta["variant"] + (m.group(1) if m else ""),
           "seed": meta["seed"]}
    kb = 0 if meta.get("belief_vars", "topbase") == "basedip" else 1      # where d_base is in the belief
    rows = rollout(model, norm, seeds, SimConfig(gr_noise_rel=noise, pf=False), ck["target_return"], keep=True,
                   setups=_setups(an, players))
    steer = [tag | {"player": p.pid, "rcr": sim_rcr(r["bitdepth"], r["boundary"], an.x_end(p))}
             for p, r in zip(players, rows)]
    belief, acts = [], []
    sim = GeosteeringSim(SimConfig(gr_noise_rel=noise, pf=False))
    for i, p in enumerate(players):
        tf = teacher_forced(model, norm, ck["target_return"], an, p, sim, seed=seeds[i])
        if tf is None:
            continue
        acts.append(np.concatenate([tf["pred_action"], tf["player_action"]], axis=1))
        if "belief" in tf:
            belief.append(tag | {"player": p.pid, "source": "model",
                                 "err_m": float(np.abs(tf["belief"][:, kb] - tf["truth"][:, 1]).mean() / an.sz),
                                 "n": len(tf["truth"])})
    a = np.concatenate(acts)
    net_pred, net_true = a[:, 0] + a[:, 1], a[:, 2] + a[:, 3]
    action = tag | {"corr_dz1": float(np.corrcoef(a[:, 0], a[:, 2])[0, 1]),
                    "corr_net": float(np.corrcoef(net_pred, net_true)[0, 1]),
                    "sign_agree_net": float((np.sign(net_pred) == np.sign(net_true)).mean()),
                    "mae_net_ft": float(np.abs(net_pred - net_true).mean()), "n": len(a)}
    return {"steer": steer, "belief": belief, "action": [action]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["artifacts/runs_sim/*_K20_h2_s*"])
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    from geosteering_dt.eval.experts import Analog, load_round1
    vs_a, sh_a, players = load_round1()
    an = Analog(vs_a, sh_a)
    runs = sorted({p for pat in args.runs for p in glob.glob(pat) if Path(p, "best.pt").exists()})
    jobs = [("model", str(Path(r, "best.pt")), args.noise) for r in runs]
    jobs += [("demonstrator", (lo, min(lo + 12, len(players))), args.noise) for lo in range(0, len(players), 12)]
    print(f"{len(runs)} runs + the demonstrator, {len(players)} players", flush=True)
    out = {"steer": [], "belief": [], "action": []}
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(_job, jobs):
            for k, v in res.items():
                out[k] += v
    # the players themselves: RCR over the same stretch, and their interpretation of the base at the bit
    for p in players:
        out["steer"].append({"player": p.pid, "model": "player", "variant": "player", "group": "player",
                             "rcr": an.player_rcr(p),
                             "inside_at_start": an.inside_at_start(p), "vs_end": p.vs_end})
        snaps = [(v, b) for v, b in p.snapshots if an.vs0 <= v <= min(an.vs1, p.vs_end)]
        if snaps:
            out["belief"].append({"player": p.pid, "source": "player", "variant": "player", "group": "player",
                                  "err_m": float(np.mean([abs(b - an.base_m(v)) for v, b in snaps])), "n": len(snaps)})
    res = ARTIFACTS / "results"
    for k, v in out.items():
        pd.DataFrame(v).to_csv(res / f"experts_{k}.csv", index=False)
    steer = pd.DataFrame(out["steer"])
    print(steer.groupby("group").rcr.agg(["mean", "median", "count"]).round(3).to_string())
    bel = pd.DataFrame(out["belief"])
    print(bel.groupby("group").err_m.agg(["mean", "median", "count"]).round(2).to_string())
    print(pd.DataFrame(out["action"]).groupby("group")[["corr_dz1", "corr_net", "sign_agree_net"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
