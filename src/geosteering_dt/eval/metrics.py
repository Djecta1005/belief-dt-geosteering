from __future__ import annotations

import numpy as np


def unstandardize_belief(b, stats):
    return b * stats.belief_std + stats.belief_mean


def belief_errors(pred_phys: np.ndarray, target_phys: np.ndarray, mask: np.ndarray) -> dict:
    m = mask.astype(bool)
    err = np.abs(pred_phys - target_phys)
    top = err[m][:, 0].mean()
    base = err[m][:, 1].mean()
    return {"top_err": float(top), "base_err": float(base),
            "mean_err": float(0.5 * (top + base))}


def belief_calibration(pred_phys, target_phys, sigma_phys, mask) -> dict:
    m = mask.astype(bool)
    err = np.abs(pred_phys - target_phys)[m]
    sig = sigma_phys[m]
    cover = (err <= sig).mean()
    return {"belief_sigma": float(sig.mean()), "belief_cov1sigma": float(cover)}


def action_metrics(pred, target_ct, target_idx, mask, mode, action_cfg) -> dict:
    from ..data.action_space import encode_continuous
    m = mask.astype(bool)
    out = {}
    if mode == "continuous":
        per = ((pred - target_ct) ** 2).sum(-1)
        out["val_mse"] = float(per[m].mean())
        pred_idx = encode_continuous(pred, action_cfg.grid,
                                     action_cfg.incl_halfspan, action_cfg.azim_halfspan)
        out["action_acc"] = float((pred_idx[m] == target_idx[m]).mean())
    else:
        pred_idx = pred.argmax(-1)
        out["action_acc"] = float((pred_idx[m] == target_idx[m]).mean())
        out["val_ce_argmax_err"] = float((pred_idx[m] != target_idx[m]).mean())
    return out


def in_reservoir_from_belief(belief_phys: np.ndarray) -> np.ndarray:
    return (belief_phys[..., 0] <= 0.0) & (belief_phys[..., 1] >= 0.0)


def rcr_violations(in_res_steps: np.ndarray, ep_index: np.ndarray, mask: np.ndarray) -> dict:
    m = mask.astype(bool)
    inres = in_res_steps[m].astype(np.float32)
    rcr = float(inres.mean()) if inres.size else float("nan")
    ep = ep_index[m]
    viol = (~in_res_steps[m].astype(bool)).astype(np.float32)
    if ep.size:
        per_traj = {}
        for e, v in zip(ep, viol):
            per_traj[e] = per_traj.get(e, 0.0) + v
        violations = float(np.mean(list(per_traj.values())))
    else:
        violations = float("nan")
    return {"rcr": rcr, "violations": violations}


def simulate_rcr(*args, **kwargs):
    raise NotImplementedError(
        "Closed-loop RCR requires the geosteering simulator, which is not bundled. "
        "Use the belief-bracket proxy in rcr_violations(), or wire the simulator here."
    )
