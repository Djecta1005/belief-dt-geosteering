from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EXPERT_DIR

TOP_M, BASE_M = 3705.0195, 3722.0182


@dataclass
class Player:
    pid: str
    vs: np.ndarray
    tvd: np.ndarray
    snapshots: list = field(default_factory=list)

    @property
    def vs_end(self) -> float:
        return float(self.vs[-1])


def load_round1(root: Path = EXPERT_DIR) -> tuple[np.ndarray, np.ndarray, list[Player]]:
    r1 = root / "round1"
    ans = pd.read_csv(r1 / "interpretations_csv/answer_round_1.csv")
    vs_a, sh_a = ans.VS.to_numpy(float), ans.TVD.to_numpy(float)
    players = []
    for f in sorted((r1 / "json").glob("Player*.json")):
        d = json.loads(f.read_text())
        wp = pd.DataFrame(d["final_trajectory"]["well_points"])
        vs = np.arange(0.0, wp.vs.max(), 1.0)
        p = Player(d["player_id"], vs, np.interp(vs, wp.vs, wp.tvd))
        for snap in d["interpretation_time_lapse"]:
            hd = np.asarray(snap["horizon_depths"], float)
            base_h = hd[np.argmin(np.abs(hd - BASE_M))]
            csv = pd.read_csv(r1 / "interpretations_csv" / Path(snap["csv_file_name"]).name)
            vs_bit = float(np.interp(max(snap["md_points"]), wp.md, wp.vs))
            p.snapshots.append((vs_bit, base_h + float(np.interp(vs_bit, csv.VS, csv.TVD))))
        players.append(p)
    return vs_a, sh_a, players


@dataclass
class Analog:
    vs_a: np.ndarray
    sh_a: np.ndarray
    vs0: float = 1000.0
    vs1: float = 3146.0
    n_disc: int = 1500
    start: int = 50

    def __post_init__(self):
        self.sx = (self.n_disc - self.start) / (self.vs1 - self.vs0)
        self.sz = 15.0 / (BASE_M - TOP_M)
        self.ref = self.base_m(self.vs_of(0.0))

    def base_m(self, vs):
        return BASE_M + np.interp(vs, self.vs_a, self.sh_a)

    def top_m(self, vs):
        return TOP_M + np.interp(vs, self.vs_a, self.sh_a)

    def vs_of(self, x):
        return self.vs0 + (np.asarray(x, float) - self.start) / self.sx

    def x_of(self, vs):
        return self.start + (np.asarray(vs, float) - self.vs0) * self.sx

    def z(self, tvd):
        return self.sz * (np.asarray(tvd, float) - self.ref)

    def boundary(self) -> np.ndarray:
        return self.z(self.base_m(self.vs_of(np.arange(self.n_disc + 1))))

    def path(self, p: Player, x_end: int | None = None) -> np.ndarray:
        x_end = x_end if x_end is not None else self.x_end(p)
        x = np.arange(x_end + 1)
        return self.z(np.interp(self.vs_of(x), p.vs, p.tvd))

    def x_end(self, p: Player) -> int:
        return int(min(self.n_disc, np.floor(self.x_of(p.vs_end))))

    def player_rcr(self, p: Player) -> float:
        sel = (p.vs >= self.vs0) & (p.vs <= self.vs1)
        v, t = p.vs[sel], p.tvd[sel]
        return float(((t > self.top_m(v)) & (t < self.base_m(v))).mean())

    def inside_at_start(self, p: Player) -> bool:
        t = np.interp(self.vs0, p.vs, p.tvd)
        return bool(self.top_m(self.vs0) < t < self.base_m(self.vs0))


def sim_rcr(bitdepth: np.ndarray, boundary: np.ndarray, x_end: int, start: int = 50, h: float = 15.0) -> float:
    x = np.arange(start + 1, x_end + 1)
    return float(((boundary[x] - h < bitdepth[x]) & (bitdepth[x] < boundary[x])).mean())


def teacher_forced(model, norm, target_return: float, analog: Analog, p: Player, sim, seed: int = 0) -> dict | None:
    import torch
    x_end = analog.x_end(p)
    T = (x_end - analog.start) // 50
    if T < 2:
        return None
    path = analog.path(p, x_end)
    sim.reset(seed, boundary=analog.boundary(), start=path[:51])
    sim.bitdepth[:x_end + 1] = path
    sim._measure(np.arange(0, x_end + 1))
    obs, act, rew, truth = [], [], [], []
    for t in range(T):
        bd = analog.start + 50 * t
        sim.bd, sim.t = bd, t
        obs.append((sim.observation() - norm.state_mean) / norm.state_std)
        truth.append(sim.truth_belief())
        z0, z1, z2 = path[bd], path[min(bd + 25, x_end)], path[min(bd + 50, x_end)]
        act.append([z1 - z0, z2 - z1])
        seg = np.arange(bd + 1, min(bd + 50, x_end) + 1)
        c = sim.boundary[seg] - 7.5
        dist = np.abs(path[seg] - c) / 7.5
        inside = (sim.boundary[seg] - 15 < path[seg]) & (path[seg] < sim.boundary[seg])
        rew.append(float(np.where(inside, -0.5 * dist, -2.0 + 0.5 * (1 - dist)).sum()))
    obs, act, truth = np.array(obs, np.float32), np.array(act, np.float32), np.array(truth)
    R = target_return - np.concatenate([[0.0], np.cumsum(rew)[:-1]])
    K = model.K
    B = T
    o = np.zeros((B, K, obs.shape[1]), np.float32); a = np.zeros((B, K, 2), np.float32)
    r = np.zeros((B, K), np.float32); ts = np.zeros((B, K), np.int64); m = np.zeros((B, K), np.float32)
    for t in range(T):
        lo = max(0, t - K + 1); n = t + 1 - lo; pad = K - n
        o[t, pad:] = obs[lo:t + 1]; r[t, pad:] = R[lo:t + 1] / norm.rtg_scale
        a[t, pad:] = act[lo:t + 1]; a[t, -1] = 0.0
        ts[t, pad:] = np.arange(lo, t + 1); m[t, pad:] = 1
    with torch.no_grad():
        out = model(torch.as_tensor(r), torch.as_tensor(o), torch.as_tensor(a), torch.as_tensor(ts),
                    mask=torch.as_tensor(m))
    res = {"truth": truth, "player_action": act, "pred_action": out["action"][:, -1].numpy()}
    if "belief" in out:
        res["belief"] = out["belief"][:, -1].numpy() * norm.belief_std + norm.belief_mean
    return res
