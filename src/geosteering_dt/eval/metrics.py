"""Decision-quality and belief-quality metrics.

Decision quality
  * val_mse           : mean squared-L2 action error (continuous head), the
                        paper's "Val. MSE"; for the discrete head we also report
                        action accuracy.
  * rcr               : Reservoir Contact Ratio. True RCR requires rolling the
                        policy through the simulator, which is NOT bundled in this
                        repo. We therefore report a *belief-bracket proxy*: the
                        fraction of evaluated steps whose predicted belief places
                        the bit inside the layer (d_top<=0<=d_base). For models
                        without a belief head we report the dataset RCR (recorded
                        trajectories) as the policy-independent reference.
  * violations        : mean number of out-of-reservoir steps per trajectory.

Belief quality (Eq. 13)
  * top_err/base_err/mean_err : mean-absolute boundary-distance error in PHYSICAL
                                units (belief is un-standardised before scoring).

To plug the real simulator, implement :func:`simulate_rcr` and call it instead of
the proxy; the interfaces are kept identical.
"""
from __future__ import annotations

import numpy as np


def unstandardize_belief(b, stats):
    return b * stats.belief_std + stats.belief_mean


def belief_errors(pred_phys: np.ndarray, target_phys: np.ndarray, mask: np.ndarray) -> dict:
    m = mask.astype(bool)
    err = np.abs(pred_phys - target_phys)              # (N,2)
    top = err[m][:, 0].mean()
    base = err[m][:, 1].mean()
    return {"top_err": float(top), "base_err": float(base),
            "mean_err": float(0.5 * (top + base))}


def belief_calibration(pred_phys, target_phys, sigma_phys, mask) -> dict:
    """Probabilistic-belief calibration: mean predicted sigma and 1-sigma coverage.

    Well-calibrated => coverage ~ 0.68 for a Gaussian. Reported per belief vector.
    """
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
        per = ((pred - target_ct) ** 2).sum(-1)        # squared-L2 per step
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
    """RCR = fraction of in-reservoir steps; violations = mean out-of-res per traj.

    ep_index groups steps into trajectories (e.g. window id or episode id).
    """
    m = mask.astype(bool)
    inres = in_res_steps[m].astype(np.float32)
    rcr = float(inres.mean()) if inres.size else float("nan")
    ep = ep_index[m]
    viol = (~in_res_steps[m].astype(bool)).astype(np.float32)
    if ep.size:
        # mean violations per trajectory
        per_traj = {}
        for e, v in zip(ep, viol):
            per_traj[e] = per_traj.get(e, 0.0) + v
        violations = float(np.mean(list(per_traj.values())))
    else:
        violations = float("nan")
    return {"rcr": rcr, "violations": violations}


def simulate_rcr(*args, **kwargs):
    """Closed-loop RCR via the external geosteering simulator (not in this repo).

    Implement this against the DDRL/GWC simulator to obtain true executed-trajectory
    RCR; the proxy above is used in its absence.
    """
    raise NotImplementedError(
        "Closed-loop RCR requires the geosteering simulator, which is not bundled. "
        "Use the belief-bracket proxy in rcr_violations(), or wire the simulator here."
    )
