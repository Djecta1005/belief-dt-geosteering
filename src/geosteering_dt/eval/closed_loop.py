"""Closed-loop evaluation: a trained (belief) Decision Transformer drills simulator wells.

All wells have 29 decisions, so a batch of wells is stepped in lockstep: at decision t the model sees, for every
well, the last K (return-to-go, observation, action) tokens and its action at position t is applied to that well.

Per well this returns the true Reservoir Contact Ratio (Eq. 20), the decisions at which the bit is outside the
layer (violations), the return, and -- for belief models -- the error of the predicted belief against the
simulator's truth (Eq. 21). Offline-to-online correction (Sec. 5.4): at each decision, with probability p, the
belief fed to the action head is replaced by the truth (oracle) or the particle filter's posterior mean (pf); the
encoder and the action head are untouched. The corrected decisions are drawn per well from a seed of their own,
so different models are corrected at the same decisions of the same well.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .. import belief_vars as BV
from ..sim import ACTION_LIMIT, Assets, Demonstrator, GeosteeringSim, SimConfig

DECISIONS = 29


@dataclass
class Normaliser:
    state_mean: np.ndarray
    state_std: np.ndarray
    rtg_scale: float
    belief_mean: np.ndarray
    belief_std: np.ndarray

    @classmethod
    def from_dict(cls, d):
        return cls(np.asarray(d["state_mean"], np.float32), np.asarray(d["state_std"], np.float32),
                   float(d["rtg_scale"]), np.asarray(d["belief_mean"], np.float32),
                   np.asarray(d["belief_std"], np.float32))


@torch.no_grad()
def rollout(model, norm: Normaliser, seeds, sim_cfg: SimConfig, target_return: float, device="cpu",
            correction: str | None = None, p: float = 0.0, assets: Assets | None = None,
            h_mean: np.ndarray | None = None, b_mean: np.ndarray | None = None, keep: bool = False,
            setups: list[dict] | None = None, belief_vars: str = "topbase") -> list[dict]:
    """Drill the wells `seeds` with `model` (eval mode) in lockstep; one dict of metrics per well.

    h_mean / b_mean (input ablation): the action head gets this constant (the training mean of h_t, or of the
    standardised predicted belief) instead of the model's own h_t / belief. keep: also return each well's
    trajectory, boundary and per-decision beliefs (for figures). setups: per well, extra reset arguments (a given
    boundary and start, e.g. a real well; see GeosteeringSim.reset)."""
    model.eval()
    K = model.K
    use_belief = model.use_belief
    if correction == "pf" and not sim_cfg.pf:
        raise ValueError("pf correction needs SimConfig(pf=True)")
    assets = assets or Assets()
    sims = [GeosteeringSim(sim_cfg, assets) for _ in seeds]
    for i, (sim, s) in enumerate(zip(sims, seeds)):
        sim.reset(int(s), **(setups[i] if setups else {}))
    B, T = len(sims), DECISIONS
    corr_rng = [np.random.default_rng([int(s), 7]) for s in seeds]
    obs = np.zeros((B, T, 28), np.float32)
    acts = np.zeros((B, T, 2), np.float32)
    rtg = np.zeros((B, T), np.float32)
    R = np.full(B, target_return, np.float64)
    ret = np.zeros(B)
    b_pred, b_true, b_pf, outside = np.zeros((B, T, 2)), np.zeros((B, T, 2)), np.zeros((B, T, 2)), np.zeros((B, T))
    corrected = np.zeros((B, T), bool)
    for t in range(T):
        obs[:, t] = [(sim.observation() - norm.state_mean) / norm.state_std for sim in sims]
        rtg[:, t] = R / norm.rtg_scale
        b_true[:, t] = [BV.truth(sim, belief_vars) for sim in sims]
        if sim_cfg.pf:
            b_pf[:, t] = [BV.from_filter(sim, belief_vars) for sim in sims]
        lo = max(0, t - K + 1)
        n = t + 1 - lo
        pad = K - n
        o = np.zeros((B, K, 28), np.float32); o[:, pad:] = obs[:, lo:t + 1]
        a = np.zeros((B, K, 2), np.float32); a[:, pad:] = acts[:, lo:t + 1]   # a_t itself is masked from s_t
        r = np.zeros((B, K), np.float32); r[:, pad:] = rtg[:, lo:t + 1]
        ts = np.zeros((B, K), np.int64); ts[:, pad:] = np.arange(lo, t + 1)
        mask = np.zeros((B, K), np.float32); mask[:, pad:] = 1
        kw = {}
        if use_belief and correction and p > 0:
            hit = np.array([g.uniform() < p for g in corr_rng])
            corrected[:, t] = hit
            src = b_true[:, t] if correction == "oracle" else b_pf[:, t]
            bc = np.zeros((B, K, 2), np.float32)
            bc[:, -1] = (src - norm.belief_mean) / norm.belief_std
            cm = np.zeros((B, K), np.float32)
            cm[:, -1] = hit
            kw = {"belief_correct": torch.as_tensor(bc, device=device),
                  "correct_mask": torch.as_tensor(cm, device=device)}
        if h_mean is not None:
            kw["h_override"] = torch.as_tensor(np.asarray(h_mean, np.float32), device=device)
        if b_mean is not None:
            kw["belief_override"] = torch.as_tensor(np.broadcast_to(np.asarray(b_mean, np.float32), (B, K, 2)).copy(),
                                                    device=device)
        out = model(torch.as_tensor(r, device=device), torch.as_tensor(o, device=device),
                    torch.as_tensor(a, device=device), torch.as_tensor(ts, device=device),
                    mask=torch.as_tensor(mask, device=device), **kw)
        act = np.clip(out["action"][:, -1].float().cpu().numpy(), -ACTION_LIMIT, ACTION_LIMIT)
        if use_belief:
            b_pred[:, t] = out["belief"][:, -1].float().cpu().numpy() * norm.belief_std + norm.belief_mean
        acts[:, t] = act
        for i, sim in enumerate(sims):
            rew = sim.step(*act[i])
            ret[i] += rew
            R[i] -= rew
            outside[i, t] = not (sim.truth_belief() >= 0).all()
    rows = []
    for i, sim in enumerate(sims):
        row = {"well": int(seeds[i]), "rcr": sim.rcr(), "centre_ft": sim.centre_distance(),
               "violations": int(outside[i].sum()), "return": float(ret[i]), "corrected": int(corrected[i].sum())}
        names = BV.NAMES[belief_vars]
        if use_belief:
            err = np.abs(b_pred[i] - b_true[i])
            row |= {f"be_{names[0]}": float(err[:, 0].mean()), f"be_{names[1]}": float(err[:, 1].mean())}
        if sim_cfg.pf:
            k = names.index("base")
            row["pf_be_base"] = float(np.abs(b_pf[i, :, k] - b_true[i, :, k]).mean())
        if keep:
            row |= {"bitdepth": sim.bitdepth.copy(), "boundary": sim.boundary.copy(), "b_true": b_true[i].copy(),
                    "b_pred": b_pred[i].copy(), "b_pf": b_pf[i].copy(), "corrected_at": corrected[i].copy()}
        rows.append(row)
    return rows


def demonstrator_rollout(seeds, sim_cfg: SimConfig, assets: Assets | None = None, keep: bool = False,
                         setups: list[dict] | None = None) -> list[dict]:
    """The greedy DRL+PF demonstrator on the same wells (the reference row of Table 3)."""
    from ..sim import ACTIONS
    assets = assets or Assets()
    demo = Demonstrator()
    sim = GeosteeringSim(sim_cfg, assets)
    rows = []
    for i, s in enumerate(seeds):
        sim.reset(int(s), **(setups[i] if setups else {}))
        ret, outside = 0.0, 0
        while not sim.done:
            ret += sim.step(*ACTIONS[demo.greedy(sim.demonstrator_state())])
            outside += not (sim.truth_belief() >= 0).all()
        rows.append({"well": int(s), "rcr": sim.rcr(), "centre_ft": sim.centre_distance(), "violations": outside,
                     "return": ret}
                    | ({"bitdepth": sim.bitdepth.copy(), "boundary": sim.boundary.copy()} if keep else {}))
    return rows


# ---------------------------------------------------------------------- parallel evaluation from a checkpoint
def load_checkpoint(path: Path, device="cpu"):
    from ..config import ActionConfig, ModelConfig
    from ..models.belief_dt import BeliefDecisionTransformer
    ck = torch.load(path, map_location=device, weights_only=False)
    mcfg, acfg = ModelConfig(**ck["model_cfg"]), ActionConfig(**ck["action_cfg"])
    model = BeliefDecisionTransformer(mcfg, acfg, max_ep_len=ck.get("max_ep_len", 32)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, Normaliser.from_dict(ck["norm"]), ck


def _eval_chunk(job):
    path, seeds, sim_kw, correction, p, ablate = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    if path == "demonstrator":
        return demonstrator_rollout(seeds, SimConfig(**sim_kw))
    model, norm, ck = load_checkpoint(Path(path))
    return rollout(model, norm, seeds, SimConfig(**sim_kw), ck["target_return"], "cpu", correction, p, **ablate,
                   belief_vars=ck.get("meta", {}).get("belief_vars", "topbase"))


def evaluate(path, seeds, sim_kw: dict, correction=None, p=0.0, workers=24, chunk=25, ablate=None) -> list[dict]:
    """Closed-loop metrics of a checkpoint (or path='demonstrator') on wells `seeds`, in worker processes.
    `ablate`: {"h_mean": ...} or {"b_mean": ...} (see rollout)."""
    seeds = list(map(int, seeds))
    jobs = [(str(path), seeds[i:i + chunk], sim_kw, correction, p, ablate or {})
            for i in range(0, len(seeds), chunk)]
    with Pool(min(workers, len(jobs))) as pool:
        return [row for part in pool.map(_eval_chunk, jobs) for row in part]
