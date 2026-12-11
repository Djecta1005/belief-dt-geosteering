from __future__ import annotations

import argparse


def add_wandb_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--wandb", action="store_true", help="log the training curves to Weights & Biases")
    ap.add_argument("--wandb-project", default="geosteering-dt", help="the W&B project (default: geosteering-dt)")
    ap.add_argument("--wandb-entity", default=None, help="the W&B user or team (default: your own account)")


def start_wandb(args: argparse.Namespace, name: str, config: dict, group: str | None = None, dir: str | None = None):
    if not getattr(args, "wandb", False):
        return None
    try:
        import wandb
    except ImportError:
        raise SystemExit('--wandb needs Weights & Biases: pip install -e ".[wandb]" and run `wandb login` once')
    return wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=name, config=config, group=group,
                      dir=dir)
