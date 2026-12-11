from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_mean(per_elem: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp(min=1.0)
    return (per_elem * mask).sum() / denom


def action_loss(pred, target_ct, target_idx, mask, mode: str):
    if mode == "continuous":
        per = ((pred - target_ct) ** 2).sum(dim=-1)
        return _masked_mean(per, mask)
    B, K, C = pred.shape
    ce = F.cross_entropy(
        pred.reshape(B * K, C), target_idx.reshape(B * K), reduction="none"
    ).reshape(B, K)
    return _masked_mean(ce, mask)


def belief_loss(pred, target, mask, logvar=None):
    if logvar is None:
        per = ((pred - target) ** 2).sum(dim=-1)
        return _masked_mean(per, mask)
    logvar = logvar.clamp(-8.0, 8.0)
    per = (0.5 * ((target - pred) ** 2 * torch.exp(-logvar) + logvar)).sum(dim=-1)
    return _masked_mean(per, mask)


def joint_loss(out, batch, action_mode: str, lambda_belief: float):
    mask = batch["mask"]
    la = action_loss(out["action"], batch["act_target_ct"], batch["act_target"],
                     mask, action_mode)
    parts = {"action": la.detach()}
    total = la
    if "belief" in out:
        lb = belief_loss(out["belief"], batch["belief"], mask,
                         logvar=out.get("belief_logvar"))
        total = total + lambda_belief * lb
        parts["belief"] = lb.detach()
    parts["total"] = total.detach()
    return total, parts
