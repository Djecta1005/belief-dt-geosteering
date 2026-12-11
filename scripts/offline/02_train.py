import argparse
from pathlib import Path
import json
import _bootstrap
from torch.utils.data import DataLoader

from geosteering_dt.config import Config, PROCESSED_DIR, ARTIFACTS
from geosteering_dt.data.loader import make_datasets
from geosteering_dt.training.tracking import add_wandb_args, start_wandb
from geosteering_dt.training.trainer import Trainer, build_model, set_seed


def build_cfg(args) -> Config:
    cfg = Config()
    cfg.dataset = args.dataset
    cfg.model.variant = args.variant
    cfg.model.belief_mode = args.belief_mode
    cfg.action.mode = args.action
    cfg.train.epochs = args.epochs
    cfg.train.seed = args.seed
    cfg.train.lambda_belief = args.lambda_belief
    cfg.train.max_episodes = args.max_episodes
    if args.device:
        cfg.train.device = args.device
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ddrl", "expert"], default="ddrl")
    ap.add_argument("--model", choices=["belief_dt", "trajectory_transformer"],
                    default="belief_dt")
    ap.add_argument("--variant", choices=["dt", "parallel", "coupled", "bottleneck"],
                    default="coupled")
    ap.add_argument("--action", choices=["continuous", "discrete"], default="continuous")
    ap.add_argument("--belief-mode", choices=["point", "gaussian"], default="point",
                    help="'gaussian' = probabilistic belief head (mu, log var) + NLL")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lambda-belief", type=float, default=1.0)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--npz", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quality-key", default="ep_rcr",
                    choices=["ep_rcr", "ep_reward", "ep_offdist"])
    ap.add_argument("--min-quality", type=float, default=None,
                    help="keep episodes with quality >= this (e.g. --min-quality 0.5 on ep_rcr)")
    ap.add_argument("--top-frac", type=float, default=None,
                    help="keep only the best fraction of episodes (e.g. 0.5)")
    add_wandb_args(ap)
    args = ap.parse_args()

    cfg = build_cfg(args)
    set_seed(cfg.train.seed)

    npz = Path(args.npz) if args.npz else PROCESSED_DIR / f"{args.dataset}.npz"
    data = make_datasets(npz, cfg, seed=cfg.train.seed,
                         quality_key=args.quality_key,
                         min_quality=args.min_quality, top_frac=args.top_frac)
    cfg.model.state_dim = int(data["arr"]["states"].shape[1])
    max_ep_len = int(data["arr"]["ep_len"].max()) + 1

    model = build_model(cfg, args.model, max_ep_len)
    n_params = sum(p.numel() for p in model.parameters())
    name = args.out or f"{args.dataset}_{args.model}_{args.variant}_{args.action}_s{args.seed}"
    out_dir = ARTIFACTS / "runs" / name
    print(f"== {name} | params={n_params/1e3:.1f}k | state_dim={cfg.model.state_dim} "
          f"| train={len(data['train'])} val={len(data['val'])} test={len(data['test'])}")

    run = start_wandb(args, name, {"model": args.model, "variant": args.variant, "action": args.action,
                                   "dataset": args.dataset, "seed": args.seed, "epochs": args.epochs,
                                   "lambda_belief": args.lambda_belief, "params": n_params},
                      group=f"offline_{args.dataset}_{args.variant}")
    trainer = Trainer(cfg, model, data["train"], data["val"], data["stats"],
                      out_dir, model_type=args.model, run=run)
    trainer.fit(epochs=cfg.train.epochs)

    test_loader = DataLoader(data["test"], batch_size=cfg.train.batch_size)
    test_metrics = trainer.evaluate(loader=test_loader)
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    cfg.to_json(out_dir / "config.json")
    print("TEST:", json.dumps(test_metrics, indent=2))
    if run:
        run.summary.update({f"test/{k}": v for k, v in test_metrics.items()})
        run.finish()


if __name__ == "__main__":
    main()
