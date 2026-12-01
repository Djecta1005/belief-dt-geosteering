"""Training / evaluation orchestration for all model types."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import Config, resolve_device
from ..models.belief_dt import BeliefDecisionTransformer
from ..models.trajectory_transformer import TrajectoryTransformer
from .losses import joint_loss
from ..eval import metrics as M


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(cfg: Config, model_type: str, max_ep_len: int):
    if model_type == "trajectory_transformer":
        return TrajectoryTransformer(cfg.model, cfg.action, max_ep_len=max_ep_len)
    return BeliefDecisionTransformer(cfg.model, cfg.action, max_ep_len=max_ep_len)


def _action_tokens(batch, action_mode):
    return batch["act_target_ct"] if action_mode == "continuous" else batch["act_target"]


def model_forward(model, batch, action_mode, **belief_kwargs):
    ts = batch["timesteps"]
    a_tok = _action_tokens(batch, action_mode)
    if isinstance(model, TrajectoryTransformer):
        return model(batch["states"], a_tok, ts, mask=batch["mask"])
    return model(batch["rtg"], batch["states"], a_tok, ts,
                 mask=batch["mask"], **belief_kwargs)


class Trainer:
    def __init__(self, cfg: Config, model, train_ds, val_ds, stats, out_dir: Path,
                 model_type: str = "belief_dt"):
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        self.model = model.to(self.device)
        self.stats = stats
        self.model_type = model_type
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.train_loader = DataLoader(
            train_ds, batch_size=cfg.train.batch_size, shuffle=True,
            num_workers=cfg.train.num_workers, drop_last=True)
        self.val_loader = DataLoader(
            val_ds, batch_size=cfg.train.batch_size, shuffle=False,
            num_workers=cfg.train.num_workers)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.train.lr,
                                    weight_decay=cfg.train.weight_decay)
        self.history = []

    def _to_dev(self, batch):
        return {k: v.to(self.device) for k, v in batch.items()}

    def train_epoch(self):
        self.model.train()
        agg = {}
        for batch in self.train_loader:
            batch = self._to_dev(batch)
            out = model_forward(self.model, batch, self.cfg.action.mode)
            loss, parts = joint_loss(out, batch, self.cfg.action.mode,
                                     self.cfg.train.lambda_belief)
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)
            self.opt.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + float(v)
        n = max(len(self.train_loader), 1)
        return {f"train_{k}": v / n for k, v in agg.items()}

    @torch.no_grad()
    def evaluate(self, loader=None, belief_override_fn=None):
        loader = loader or self.val_loader
        self.model.eval()
        preds_a, tgt_ct, tgt_idx, masks = [], [], [], []
        preds_b, tgt_b, used_b, logvar_b = [], [], [], []
        in_res_rec = []
        win_id = []
        wid = 0
        for batch in loader:
            bd = self._to_dev(batch)
            extra = belief_override_fn(bd) if belief_override_fn else {}
            out = model_forward(self.model, bd, self.cfg.action.mode, **extra)
            preds_a.append(out["action"].cpu().numpy())
            tgt_ct.append(batch["act_target_ct"].numpy())
            tgt_idx.append(batch["act_target"].numpy())
            masks.append(batch["mask"].numpy())
            B, K = batch["mask"].shape
            win_id.append(np.repeat(np.arange(wid, wid + B)[:, None], K, axis=1))
            wid += B
            in_res_rec.append(batch["in_res"].numpy())
            if "belief" in out:
                preds_b.append(out["belief"].cpu().numpy())
                tgt_b.append(batch["belief"].numpy())
                used_b.append(out.get("belief_used", out["belief"]).cpu().numpy())
                if "belief_logvar" in out:
                    logvar_b.append(out["belief_logvar"].cpu().numpy())

        preds_a = np.concatenate(preds_a); tgt_ct = np.concatenate(tgt_ct)
        tgt_idx = np.concatenate(tgt_idx); masks = np.concatenate(masks)
        win_id = np.concatenate(win_id)

        res = {}
        res.update(M.action_metrics(preds_a.reshape(-1, preds_a.shape[-1]),
                                    tgt_ct.reshape(-1, 2), tgt_idx.reshape(-1),
                                    masks.reshape(-1), self.cfg.action.mode, self.cfg.action))

        if preds_b:
            pb = np.concatenate(preds_b); tb = np.concatenate(tgt_b)
            ub = np.concatenate(used_b)
            pb_phys = M.unstandardize_belief(pb.reshape(-1, 2), self.stats)
            tb_phys = M.unstandardize_belief(tb.reshape(-1, 2), self.stats)
            ub_phys = M.unstandardize_belief(ub.reshape(-1, 2), self.stats)
            res.update(M.belief_errors(pb_phys, tb_phys, masks.reshape(-1)))
            if logvar_b:
                lv = np.concatenate(logvar_b).reshape(-1, 2)
                # predicted std in physical units; coverage = frac of |err| <= sigma
                sigma_phys = np.exp(0.5 * lv) * self.stats.belief_std
                res.update(M.belief_calibration(pb_phys, tb_phys, sigma_phys,
                                                masks.reshape(-1)))
            # RCR uses the belief actually fed to the action head (corrected one)
            inres = M.in_reservoir_from_belief(ub_phys)
            res.update(M.rcr_violations(inres, win_id.reshape(-1), masks.reshape(-1)))
        else:
            # models without a belief head: report dataset RCR (recorded trajectory)
            rec = np.concatenate(in_res_rec).reshape(-1).astype(bool)
            res.update(M.rcr_violations(rec, win_id.reshape(-1), masks.reshape(-1)))
        return res

    def fit(self, epochs=None, eval_every=1):
        epochs = epochs or self.cfg.train.epochs
        best = None
        for ep in range(1, epochs + 1):
            tr = self.train_epoch()
            row = {"epoch": ep, **tr}
            if ep % eval_every == 0 or ep == epochs:
                row.update(self.evaluate())
            self.history.append(row)
            key = row.get("val_mse", row.get("action_acc"))
            print(f"[{self.model_type}/{self.cfg.model.variant}] epoch {ep:3d} "
                  + " ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch"))
            if best is None or row.get("val_mse", 1e9) < best:
                best = row.get("val_mse", 1e9)
                self.save("best.pt")
        self.save("last.pt")
        (self.out_dir / "history.json").write_text(json.dumps(self.history, indent=2))
        return self.history

    def save(self, name):
        torch.save({"model": self.model.state_dict(),
                    "cfg": json.loads(json.dumps(self.cfg.__dict__, default=lambda o: o.__dict__)),
                    "stats": self.stats.to_dict()}, self.out_dir / name)
