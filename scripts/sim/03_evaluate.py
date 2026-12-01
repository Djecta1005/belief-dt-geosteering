"""Closed-loop and offline evaluation of trained runs (artifacts/runs_sim/<run>/best.pt) on the test wells.

    python scripts/sim/03_evaluate.py main     --runs 'artifacts/runs_sim/*_K20_h2_s*'      # Table 3 (+ demonstrator)
    python scripts/sim/03_evaluate.py main     --runs 'artifacts/runs_sim/dt_K*_s*' --out context
    python scripts/sim/03_evaluate.py shift    --runs 'artifacts/runs_sim/*_K20_h2_s*' --wells 500   # Table 5, Fig. 7
    python scripts/sim/03_evaluate.py offline  --runs 'artifacts/runs_sim/*'                  # action MSE, belief MAE
    python scripts/sim/03_evaluate.py ablation --runs 'artifacts/runs_sim/coupled_K20_h2_s*'  # h_t / b_t -> training mean

One CSV per call in artifacts/results/ (<mode>.csv, or --out): a row per (run, condition, well), with the run's
variant, seed, context and heads. Test wells = the test split of the dataset (fixed split, seed 0).
main: GR noise as in training (the dataset's), no filter. shift: twice the noise variance (noise x sqrt 2); the
belief models also with correction p in {0.05, 0.10, 0.20} by the oracle (truth) and by the filter (pf).
"""
import argparse
import glob
import json
import math
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch

from geosteering_dt.config import ARTIFACTS, PROCESSED_DIR
from geosteering_dt.eval.closed_loop import evaluate, load_checkpoint
from geosteering_dt.training.sim_windows import (GpuWindows, load_sim, offline_metrics, splits, training_means,
                                                 window_index)

RESULTS = ARTIFACTS / "results"
P_GRID = (0.05, 0.10, 0.20)


def run_info(run: Path) -> dict:
    m = json.loads((run / "meta.json").read_text())
    return {"run": run.name, "variant": m["variant"], "seed": m["seed"], "context": m["context"], "heads": m["heads"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["main", "shift", "offline", "ablation"])
    ap.add_argument("--runs", nargs="+", required=True, help="run directories or glob patterns")
    ap.add_argument("--wells", type=int, default=None, help="first N test wells (default: all)")
    ap.add_argument("--no-demonstrator", action="store_true")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--npz", default=str(PROCESSED_DIR / "sim.npz"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    runs = sorted({Path(p) for pat in args.runs for p in glob.glob(pat)
                   if (Path(p) / "best.pt").exists() and (Path(p) / "meta.json").exists()})   # finished runs only
    arr = load_sim(args.npz)
    test_ep = splits(arr)["test"]
    if args.wells:
        test_ep = test_ep[:args.wells]
    seeds = arr["ep_seed"][test_ep].tolist()
    noise = float(arr["gr_noise_rel"])
    print(f"{args.mode}: {len(runs)} runs, {len(seeds)} test wells, training GR noise {noise}", flush=True)
    rows = []

    def add(info, cond, res):
        rows.extend(info | cond | r for r in res)
        df = pd.DataFrame(res)
        print(f"  {info.get('run', 'demonstrator'):28s} {json.dumps(cond):58s} RCR {df.rcr.mean():.3f}  "
              f"viol {df.violations.mean():5.2f}" + (f"  be_base {df.be_base.mean():.2f} ft" if "be_base" in df else ""),
              flush=True)

    if args.mode in ("main", "shift"):
        level = noise if args.mode == "main" else noise * math.sqrt(2)
        if not args.no_demonstrator:
            add({"run": "demonstrator", "variant": "demonstrator"}, {"noise": level, "correction": "none", "p": 0.0},
                evaluate("demonstrator", seeds, {"gr_noise_rel": level, "pf": True}, workers=args.workers))
        for run in runs:
            info = run_info(run)
            ck = run / "best.pt"
            add(info, {"noise": level, "correction": "none", "p": 0.0},
                evaluate(ck, seeds, {"gr_noise_rel": level, "pf": args.mode == "shift"}, workers=args.workers))
            if args.mode == "shift" and info["variant"] in ("coupled", "bottleneck"):
                for corr in ("oracle", "pf"):
                    for p in P_GRID:
                        add(info, {"noise": level, "correction": corr, "p": p},
                            evaluate(ck, seeds, {"gr_noise_rel": level, "pf": corr == "pf"}, corr, p,
                                     workers=args.workers))

    elif args.mode == "offline":
        for run in runs:
            model, norm, ck = load_checkpoint(run / "best.pt", args.device)
            data = GpuWindows(arr, norm, args.device)
            idx = torch.as_tensor(window_index(arr, test_ep, model.K), device=args.device)
            m = offline_metrics(model, data, idx, norm)
            rows.append(run_info(run) | m | {"best_epoch": ck.get("epoch"), "val_rcr": ck.get("val_rcr")})
            print(f"  {run.name:28s} {m}", flush=True)

    elif args.mode == "ablation":
        train_ep = splits(arr)["train"]
        for run in runs:
            info = run_info(run)
            if info["variant"] != "coupled":      # the action head reads both h_t and b_t only in the coupled model
                print(f"  {run.name}: skipped (ablation is for the coupled model)")
                continue
            model, norm, ck = load_checkpoint(run / "best.pt", args.device)
            data = GpuWindows(arr, norm, args.device)
            idx = torch.as_tensor(window_index(arr, train_ep, model.K), device=args.device)
            means = training_means(model, data, idx)
            for name, ab in (("none", {}), ("h_t -> mean", {"h_mean": means["h_mean"]}),
                             ("b_t -> mean", {"b_mean": means["b_mean"]})):
                add(info, {"noise": noise, "ablation": name},
                    evaluate(run / "best.pt", seeds, {"gr_noise_rel": noise, "pf": False}, workers=args.workers,
                             ablate=ab))

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{args.out or args.mode}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
