"""Train one (belief) Decision Transformer on the simulator dataset; select it by closed-loop RCR on validation wells.

    python scripts/sim/02_train.py --variant coupled --seed 0                    # K=20, 2 heads, 200 epochs
    python scripts/sim/02_train.py --variant dt --context 5 --name ctx_K5_s0
    python scripts/sim/02_train.py --variant dt --heads 4 --name heads4_s0

Splits are by episode with a FIXED seed (0), whatever the training seed, so every model is tested on the same
wells. Windows are gathered on the GPU (the dataset is ~350k rows). Every --eval-every epochs the model drills the
first --val-wells validation wells (no filter, the dataset's GR noise) and the checkpoint with the best mean RCR
is kept (best.pt); last.pt is the final epoch. Curves go to W&B (project geosteering-dt) unless --no-wandb.
"""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch

from geosteering_dt import belief_vars as BV
from geosteering_dt.config import ARTIFACTS, PROCESSED_DIR, Config
from geosteering_dt.eval.closed_loop import rollout
from geosteering_dt.models.belief_dt import BeliefDecisionTransformer
from geosteering_dt.sim import Assets, SimConfig
from geosteering_dt.training.losses import joint_loss
from geosteering_dt.training.sim_windows import (GpuWindows, fit_normaliser, forward, load_sim, offline_metrics,
                                                 splits, window_index)

MAX_EP_LEN = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["dt", "parallel", "coupled", "bottleneck"], default="coupled")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context", type=int, default=20)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lambda-belief", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--val-wells", type=int, default=200)
    ap.add_argument("--target-quantile", type=float, default=0.9,
                    help="return-to-go target: this quantile of the training wells' returns")
    ap.add_argument("--belief-vars", choices=["topbase", "basedip"], default="topbase",
                    help="topbase: [d_top, d_base] (the paper's); basedip: [d_base, dip of the base] (no redundancy)")
    ap.add_argument("--correction-aware", type=float, default=0.0,
                    help="share of training positions at which the action head gets the target belief instead of the "
                         "predicted one, so that it learns to act on a corrected belief (0: off)")
    ap.add_argument("--belief-target", choices=["truth", "pf"], default="truth",
                    help="what the belief head learns: the simulator's truth, or the demonstrator's particle-filter "
                         "posterior mean (no ground truth needed; evaluation is still against the truth)")
    ap.add_argument("--npz", default=str(PROCESSED_DIR / "sim.npz"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tag = ("_bpf" if args.belief_target == "pf" else "") + ("_bd" if args.belief_vars == "basedip" else "") \
        + (f"_ca{int(round(args.correction_aware * 100))}" if args.correction_aware > 0 else "")
    name = args.name or f"{args.variant}_K{args.context}_h{args.heads}{tag}_s{args.seed}"
    out_dir = ARTIFACTS / "runs_sim" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    arr = load_sim(args.npz)
    arr["belief"] = BV.dataset_target(arr, args.belief_vars, args.belief_target)
    sp = splits(arr)
    train_ep, val_ep = sp["train"], sp["val"]
    norm = fit_normaliser(arr, train_ep)
    target_return = float(np.quantile(arr["ep_reward"][train_ep], args.target_quantile))
    noise = float(arr["gr_noise_rel"])

    cfg = Config()
    cfg.model.state_dim = arr["states"].shape[1]
    cfg.model.context_length = args.context
    cfg.model.n_heads = args.heads
    cfg.model.variant = args.variant
    cfg.action.mode = "continuous"
    model = BeliefDecisionTransformer(cfg.model, cfg.action, max_ep_len=MAX_EP_LEN).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    data = GpuWindows(arr, norm, args.device)
    to_t = lambda eps: torch.as_tensor(window_index(arr, eps, args.context), device=args.device)
    w_train, w_val = to_t(train_ep), to_t(val_ep)
    val_seeds = arr["ep_seed"][val_ep][:args.val_wells]
    sim_cfg, assets = SimConfig(pf=False, gr_noise_rel=noise), Assets()

    meta = {"variant": args.variant, "seed": args.seed, "context": args.context, "heads": args.heads,
            "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "lambda_belief": args.lambda_belief,
            "target_return": target_return, "gr_noise_rel": noise, "n_train_windows": len(w_train),
            "belief_target": args.belief_target, "belief_vars": args.belief_vars,
            "correction_aware": args.correction_aware,
            "params": sum(p.numel() for p in model.parameters())}
    print(f"== {name}: {meta}", flush=True)
    run = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(project="geosteering-dt", name=name, config=meta, dir=str(out_dir),
                         group=f"{args.variant}_K{args.context}_h{args.heads}")

    def save(fname, extra):
        torch.save({"model": model.state_dict(), "model_cfg": asdict(cfg.model), "action_cfg": asdict(cfg.action),
                    "norm": norm.__dict__, "target_return": target_return, "max_ep_len": MAX_EP_LEN,
                    "meta": meta, **extra}, out_dir / fname)

    history, best, t0 = [], -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = w_train[torch.randperm(len(w_train), device=args.device)]
        agg, nb = {}, 0
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            b = data.batch(perm[i:i + args.batch])
            kw = {}
            if args.correction_aware > 0 and model.use_belief:      # act on the target belief at some positions
                kw = {"belief_correct": b["belief"],
                      "correct_mask": (torch.rand_like(b["mask"]) < args.correction_aware).float() * b["mask"]}
            loss, parts = joint_loss(forward(model, b, **kw), b, "continuous", args.lambda_belief)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            nb += 1
        row = {"epoch": epoch, **{f"train/{k}": v / nb for k, v in agg.items()}, "minutes": (time.time() - t0) / 60}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            row |= {f"val/{k}": v for k, v in offline_metrics(model, data, w_val, norm, bs=1024).items()}
            cl = rollout(model, norm, val_seeds, sim_cfg, target_return, args.device, assets=assets,
                         belief_vars=args.belief_vars)
            row["val/rcr"] = float(np.mean([r["rcr"] for r in cl]))
            row["val/violations"] = float(np.mean([r["violations"] for r in cl]))
            row["val/return"] = float(np.mean([r["return"] for r in cl]))
            if row["val/rcr"] > best:
                best = row["val/rcr"]
                save("best.pt", {"epoch": epoch, "val_rcr": best})
            print(f"[{name}] epoch {epoch:3d}  loss {row['train/total']:.4f}  val mse {row['val/action_mse']:.3f}  "
                  f"val RCR {row['val/rcr']:.3f}  best {best:.3f}  ({row['minutes']:.1f} min)", flush=True)
        history.append(row)
        if run:
            run.log(row, step=epoch)
    save("last.pt", {"epoch": args.epochs})
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    (out_dir / "meta.json").write_text(json.dumps(meta | {"best_val_rcr": best}, indent=1))
    if run:
        run.summary["best_val_rcr"] = best
        run.finish()


if __name__ == "__main__":
    main()
