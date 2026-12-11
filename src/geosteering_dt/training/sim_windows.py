from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..data.sequence_dataset import episode_split
from ..eval.closed_loop import Normaliser

STEP_FIELDS = {"states": (28,), "actions_ct": (2,), "rewards": (), "rtg": (), "belief": (2,), "dip": (),
               "pf_mean": (2,), "in_res": ()}
EPISODE_FIELDS = {"ep_start": (), "ep_len": (), "ep_seed": (), "ep_reward": ()}


def load_sim(npz) -> dict:
    path = Path(npz)
    if not path.is_file():
        raise FileNotFoundError(f"no simulator dataset at {path}: download the data with `python scripts/download_data.py` "
                                f"(see data/README.md), or pass --npz /path/to/sim.npz")
    d = np.load(path)
    arr = {k: d[k] for k in d.files}
    missing = [k for k in (*STEP_FIELDS, *EPISODE_FIELDS, "gr_noise_rel") if k not in arr]
    if missing:
        raise ValueError(f"{path} lacks the fields {missing}; download it again with `python scripts/download_data.py`")
    rows, eps = len(arr["states"]), len(arr["ep_start"])
    wrong = [f"{k} {arr[k].shape} (expected {(rows, *s)})" for k, s in STEP_FIELDS.items()
             if arr[k].shape != (rows, *s)]
    wrong += [f"{k} {arr[k].shape} (expected {(eps, *s)})" for k, s in EPISODE_FIELDS.items()
              if arr[k].shape != (eps, *s)]
    if wrong:
        raise ValueError(f"{path}: wrong shapes: " + "; ".join(wrong))
    if arr["ep_len"].sum() != rows or not np.array_equal(arr["ep_start"],
                                                         np.concatenate([[0], np.cumsum(arr["ep_len"])[:-1]])):
        raise ValueError(f"{path}: ep_start and ep_len do not split the {rows} rows into consecutive episodes")
    return arr


def splits(arr: dict) -> dict:
    tr, va, te = episode_split(len(arr["ep_start"]), 0.10, 0.10, seed=0)
    return {"train": tr, "val": va, "test": te}


def episode_rows(arr: dict, eps) -> np.ndarray:
    return np.concatenate([np.arange(arr["ep_start"][e], arr["ep_start"][e] + arr["ep_len"][e]) for e in eps])


def fit_normaliser(arr: dict, train_eps) -> Normaliser:
    tr = episode_rows(arr, train_eps)
    return Normaliser(arr["states"][tr].mean(0), arr["states"][tr].std(0) + 1e-6, float(np.abs(arr["rtg"][tr]).max()),
                      arr["belief"][tr].mean(0), arr["belief"][tr].std(0) + 1e-6)


def window_index(arr: dict, eps, K: int) -> np.ndarray:
    out = []
    for e in eps:
        s, n = int(arr["ep_start"][e]), int(arr["ep_len"][e])
        for t in range(n):
            w = np.arange(t - K + 1, t + 1)
            out.append(np.where(w >= 0, s + w, -1))
    return np.asarray(out, np.int64)


class GpuWindows:
    def __init__(self, arr: dict, norm: Normaliser, device):
        f = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)
        self.states = f((arr["states"] - norm.state_mean) / norm.state_std)
        self.rtg = f(arr["rtg"] / norm.rtg_scale)
        self.belief = f((arr["belief"] - norm.belief_mean) / norm.belief_std)
        self.acts = f(arr["actions_ct"])
        self.ts = torch.as_tensor(np.concatenate([np.arange(n) for n in arr["ep_len"]]), device=device)

    def batch(self, idx: torch.Tensor) -> dict:
        valid = idx >= 0
        j = idx.clamp(min=0)
        m = valid.float()
        return {"states": self.states[j] * m[..., None], "rtg": self.rtg[j] * m,
                "belief": self.belief[j] * m[..., None], "act_target_ct": self.acts[j] * m[..., None],
                "act_target": torch.zeros_like(j), "timesteps": self.ts[j] * valid, "mask": m}


def forward(model, b: dict, **kw):
    return model(b["rtg"], b["states"], b["act_target_ct"], b["timesteps"], mask=b["mask"], **kw)


@torch.no_grad()
def offline_metrics(model, data: GpuWindows, idx: torch.Tensor, norm: Normaliser, bs: int = 4096) -> dict:
    model.eval()
    se, ae, n, sums = 0.0, np.zeros(2), 0, []
    for i in range(0, len(idx), bs):
        b = data.batch(idx[i:i + bs])
        out = forward(model, b)
        se += float(((out["action"][:, -1] - b["act_target_ct"][:, -1]) ** 2).sum(-1).sum())
        if "belief" in out:
            ae += ((out["belief"][:, -1] - b["belief"][:, -1]).abs().cpu().numpy() * norm.belief_std).sum(0)
            sums.append((out["belief"][:, -1].cpu().numpy() * norm.belief_std + norm.belief_mean).sum(1))
        n += len(b["mask"])
    res = {"action_mse": se / n}
    if model.use_belief:
        res |= {"be_top": ae[0] / n, "be_base": ae[1] / n, "sum_sd": float(np.concatenate(sums).std())}
    return res


@torch.no_grad()
def training_means(model, data: GpuWindows, idx: torch.Tensor, bs: int = 4096) -> dict:
    model.eval()
    hs, bs_, n = 0.0, 0.0, 0
    for i in range(0, len(idx), bs):
        out = forward(model, data.batch(idx[i:i + bs]))
        hs = hs + out["h"][:, -1].sum(0)
        if "belief" in out:
            bs_ = bs_ + out["belief"][:, -1].sum(0)
        n += len(out["h"])
    res = {"h_mean": (hs / n).cpu().numpy()}
    if model.use_belief:
        res["b_mean"] = (bs_ / n).cpu().numpy()
    return res
