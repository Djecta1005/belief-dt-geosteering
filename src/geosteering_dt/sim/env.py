from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

from ..config import DATA_DIR
from .curve import dl_curve_general

ASSETS = DATA_DIR / "simulator"
WINDOW = 64


@dataclass(frozen=True)
class SimConfig:
    lateral_ft: int = 1450
    decision_ft: int = 50
    thickness_ft: float = 15.0
    dogleg_deg_per_100ft: float = 12.0
    particles: int = 10000
    best: int = 5
    gr_noise_rel: float = 0.0
    pf: bool = True

    @property
    def n_disc(self) -> int:
        return self.lateral_ft + self.decision_ft

    @property
    def decisions(self) -> int:
        return self.lateral_ft // self.decision_ft


class Assets:
    def __init__(self, root: Path = ASSETS, kde_seed: int = 0):
        root = Path(root)
        missing = [f for f in ("gr1.csv", "distribution.json") if not (root / f).is_file()]
        if missing:
            raise FileNotFoundError(f"simulator files {missing} not found in {root}: download the data with "
                                    f"`python scripts/download_data.py` (see data/README.md)")
        gr = pd.read_csv(root / "gr1.csv")
        self.grid = np.arange(2, 3400, 0.5)
        self.log = np.interp(self.grid, gr["md"].to_numpy(), gr["GR"].to_numpy())
        self.ub_idx = int(np.where(self.grid == 3212.0)[0][0])
        d = json.loads((root / "distribution.json").read_text())
        kde = stats.gaussian_kde(d["dataset"], bw_method=d["bw_method_factor"])
        self.kde = kde.resample(size=10000, seed=np.random.RandomState(kde_seed))[0]
        self.zero_frac = d["total_zeros"] / d["total_samples"]


def _true_boundary(rs: np.random.RandomState, kde: np.ndarray, zero_frac: float, n_disc: int) -> np.ndarray:
    scale = 2
    n = int(n_disc / scale)
    pos, angle, last = 0.0, 0.0, (0.0, 0.0)
    max_angle, fault_through_max, fault, fault_idx = 0.15, 20, True, 0
    walk = np.zeros(n + 2)
    for idx in range(1, n + 2):
        delta = 0.0 if rs.uniform() < zero_frac else kde[rs.randint(0, len(kde))]
        new_angle = last[1] - delta
        if idx > int(800 / scale) and fault_idx <= 1:
            fault = True
        if (int(300 / scale) < idx <= int(500 / scale) or int(800 / scale) < idx <= int(1100 / scale)) and fault:
            if new_angle > max_angle:
                if new_angle > 1.0:
                    angle = new_angle
                    fault_idx += 1
                    fault = False
                    if idx > int(800 / scale):
                        fault_idx += 1
                else:
                    angle = max_angle
            elif new_angle < -max_angle:
                if new_angle < -1.0:
                    angle = new_angle
                    fault_idx += 1
                    fault = False
                    if idx > int(800 / scale):
                        fault_idx += 1
                else:
                    angle = -max_angle
            else:
                angle = new_angle
        else:
            angle = min(max(new_angle, -max_angle), max_angle)
        pos = last[0] + math.tan(angle)
        if abs(math.tan(angle)) > fault_through_max:
            pos = last[0] + np.sign(math.tan(angle)) * fault_through_max
        if pos < -100 or pos > 100:
            pos, angle = last[0], 0.0
        if abs(angle) > max_angle:
            angle = last[1]
        last = (pos, angle)
        walk[idx] = pos
    boundary = np.zeros(n_disc + 1)
    boundary[0] = walk[0]
    boundary[1:] = np.interp(np.linspace(1, n, n_disc), np.arange(1, n + 1), walk[1:n + 1])
    return boundary


class GeosteeringSim:
    def __init__(self, cfg: SimConfig = SimConfig(), assets: Assets | None = None):
        self.cfg = cfg
        self.assets = assets or Assets()
        self.adj = cfg.thickness_ft
        self.h = cfg.thickness_ft * 2
        self.radius = 1.0 / (cfg.dogleg_deg_per_100ft / 100 / 180 * math.pi * math.pi)
        log = self.assets.log
        self.noise_std = (log.max() - log.min()) * cfg.gr_noise_rel
        dist = np.arange(-8, 8)
        self.noise_kernel = np.exp(-dist ** 2 / (2 * 8))

    def gamma_at(self, svd: np.ndarray) -> np.ndarray:
        log = self.assets.log
        p = np.clip(self.assets.ub_idx + self.h + np.asarray(svd, float) * 2, 0, len(log) - 2 - 1e-9)
        i0 = np.floor(p).astype(int)
        return (i0 + 1 - p) * log[i0] + (p - i0) * log[i0 + 1]

    def _measure(self, x: np.ndarray) -> None:
        g = self.gamma_at(self.bitdepth[x] - self.boundary[x])
        if self.noise_std > 0:
            noise = self.noise_rs.normal(scale=self.noise_std, size=len(x))
            g = g + signal.fftconvolve(noise, self.noise_kernel, mode="same")
        self.gamma[x] = g

    def _pf_init(self) -> None:
        n = self.cfg.particles
        self.p_pos = self.rs.uniform(-1, 1, n)
        self.p_ang = self.rs.uniform(-0.02, 0.02, n)
        self.p_hist = np.zeros((n, WINDOW))
        self.p_hist[:, 0] = self.p_pos
        self.post = np.ones(n) / n
        self.snap_hist, self.snap_post = None, None

    def _pf_update(self, x: np.ndarray) -> None:
        a, n = self.assets, self.cfg.particles
        resample_every = self.cfg.decision_ft // 2
        for i in x:
            delta = np.where(self.rs.uniform(size=n) < a.zero_frac, 0.0, a.kde[self.rs.randint(0, len(a.kde), n)])
            delta = delta + self.rs.normal(0, 0.005, n)
            ang = self.p_ang + delta
            t = np.tan(ang)
            pos = np.where(np.abs(t) > 20, self.p_pos + np.sign(t) * 20, self.p_pos + t)
            out = (pos < -100) | (pos > 100)
            pos = np.where(out, self.p_pos, pos)
            ang = np.where(out, 0.0, ang)
            ang = np.where(np.abs(ang) > 0.15, self.p_ang, ang)
            self.p_pos, self.p_ang = pos, ang
            self.p_hist[:, i % WINDOW] = pos

            g = self.gamma[i]
            r1 = self.gamma_at(self.bitdepth[i] - pos) - g
            r2 = self.gamma_at(self.bitdepth[i] - ang) - g
            rmse = np.sqrt((r1 ** 2 + r2 ** 2) / 2)
            m = rmse.max()
            rmse = rmse / m if m > 0 else rmse
            lik = np.exp(-0.5 * (rmse / 0.25) ** 2) / (0.25 * math.sqrt(2 * math.pi))
            post = self.post * lik
            post /= post.sum()
            if i % resample_every != 0:
                self.post = post
                continue
            if i % self.cfg.decision_ft == 0:
                self.snap_hist, self.snap_post = self.p_hist.copy(), self.post.copy()
            idx = np.minimum(np.searchsorted(np.cumsum(post), self.rs.uniform(size=n)), n - 1)
            self.p_pos, self.p_ang, self.p_hist = self.p_pos[idx], self.p_ang[idx], self.p_hist[idx]
            self.post = np.ones(n) / n

    def reset(self, seed: int, boundary: np.ndarray | None = None, start: np.ndarray | None = None) -> None:
        cfg = self.cfg
        self.rs = np.random.RandomState(seed)
        self.noise_rs = np.random.RandomState([seed, 1])
        self.seed = seed
        n = cfg.n_disc + 1
        self.boundary = _true_boundary(self.rs, self.assets.kde, self.assets.zero_frac, cfg.n_disc)
        if boundary is not None:
            self.boundary = np.asarray(boundary, float).copy()
        self.bitdepth = np.zeros(n)
        self.bitdepth[:cfg.decision_ft + 1] = -self.adj / 2 if start is None else np.asarray(start, float)
        self.gamma = np.zeros(n)
        self.bd = cfg.decision_ft
        self.t = 0
        self.penalty = 0.0
        x = np.arange(0, self.bd + 1)
        self._measure(x)
        if cfg.pf:
            self._pf_init()
            self._pf_update(x[1:])

    @property
    def done(self) -> bool:
        return self.bd >= self.cfg.n_disc

    def _min_curvature(self, act1: float, act2: float) -> tuple[float, float]:
        half = self.cfg.decision_ft // 2
        bd, bit = self.bd, self.bitdepth
        x11, y11, x12, y12 = bd - half, bit[bd - half], bd, bit[bd]
        x21, y21 = x12 + half, y12 + act1
        x22, y22 = x21 + half, y21 + act2
        cx, cy = dl_curve_general(x11, y11, x12, y12, x21, y21, x22, y22, self.radius,
                                  segemnt_length=self.cfg.decision_ft, sample_density=0.5)
        xs = np.arange(bd + 1, bd + self.cfg.decision_ft + 1)
        ys = np.interp(xs, cx, cy)

        def angle(a, b, c):
            ab, bc = np.subtract(b, a), np.subtract(c, b)
            cos = np.clip(np.dot(ab, bc) / (np.linalg.norm(ab) * np.linalg.norm(bc)), -1.0, 1.0)
            return float(np.degrees(np.arccos(cos)))

        end = (xs[-1], ys[-1])
        mid = (xs[-half], ys[-half])
        deg1 = angle((x11, y11), (x12, y12), end)
        deg2 = angle((x12, y12), mid, end)
        bit[xs] = ys
        self.bd += self.cfg.decision_ft
        return deg1, deg2

    def step(self, act1: float, act2: float) -> float:
        if self.done:
            raise RuntimeError(f"the well is finished after {self.t} decisions; call reset() to drill another")
        deg1, deg2 = self._min_curvature(float(act1), float(act2))
        reward, inside = 0.0, False
        for k in range(self.cfg.decision_ft):
            j = self.bd - k
            centre = self.boundary[j] - self.adj / 2
            dist = abs(self.bitdepth[j] - centre) / (self.adj / 2)
            inside = self.boundary[j] - self.adj < self.bitdepth[j] < self.boundary[j]
            reward += -dist * 0.5 if inside else -2.0 + (1 - dist) * 0.5
        if inside:
            pen = -0.25 * deg1 ** 2 - 0.25 * deg2 ** 2
            self.penalty += pen
            reward += pen
        x = np.arange(self.bd - self.cfg.decision_ft + 1, self.bd + 1)
        self._measure(x)
        if self.cfg.pf:
            self._pf_update(x)
        self.t += 1
        return reward

    def inclination(self) -> float:
        bd = self.bd
        return math.atan2(self.bitdepth[bd] - self.bitdepth[bd - 25], 25)

    def truth_belief(self) -> np.ndarray:
        bd = self.bd
        base, bit = self.boundary[bd], self.bitdepth[bd]
        return np.array([bit - (base - self.adj), base - bit])

    def true_dip_deg(self) -> float:
        bd = self.bd
        return float(np.degrees(np.arctan((self.boundary[bd] - self.boundary[bd - 2]) / 2)))

    def pf_belief(self) -> dict:
        bd, bit = self.bd, self.bitdepth[self.bd]
        base = self.snap_hist[:, bd % WINDOW]
        w = self.snap_post
        mean = float(w @ base)
        std = float(np.sqrt(w @ (base - mean) ** 2))
        b_map = float(base[int(np.argmax(w))])
        to_belief = lambda b: np.array([bit - (b - self.adj), b - bit])
        slope = (base - self.snap_hist[:, (bd - 2) % WINDOW]) / 2
        dip = float(np.degrees(np.arctan(w @ slope)))
        return {"mean": to_belief(mean), "map": to_belief(b_map), "std": std, "dip": dip}

    def demonstrator_state(self) -> np.ndarray:
        cfg, bd, bit, adj = self.cfg, self.bd, self.bitdepth, self.adj
        ax = np.arange(bd - cfg.decision_ft, bd + 1, 2)
        if self.t == 0:
            inc = math.atan2(bit[bd] - bit[bd - 1], 1)
            blocks = [(1.0 / cfg.best, self.boundary[ax])] * cfg.best
        else:
            inc = self.inclination()
            order = np.argsort(self.snap_post)[::-1][:cfg.best]
            blocks = [(self.snap_post[i], self.snap_hist[i, ax % WINDOW]) for i in order]
        state = [inc]
        for weight, b in blocks:
            pairs = np.stack([(bit[ax] - b + adj) / adj, (b - bit[ax]) / adj], axis=1).reshape(-1)
            state += [weight, *pairs]
        return np.asarray(state, dtype=np.float32)

    def observation(self) -> np.ndarray:
        bd = self.bd
        ax = np.arange(bd - self.cfg.decision_ft, bd + 1, 2)
        return np.concatenate([self.gamma[ax], [self.inclination(), (self.bitdepth[bd] - self.bitdepth[0]) / self.adj]]
                              ).astype(np.float32)

    def in_layer(self) -> np.ndarray:
        x = np.arange(self.cfg.decision_ft + 1, self.bd + 1)
        b = self.boundary[x]
        return (b - self.adj < self.bitdepth[x]) & (self.bitdepth[x] < b)

    def rcr(self) -> float:
        return float(self.in_layer().mean())

    def centre_distance(self) -> float:
        x = np.arange(self.cfg.decision_ft + 1, self.bd + 1)
        return float(np.abs(self.bitdepth[x] - (self.boundary[x] - self.adj / 2)).mean())
