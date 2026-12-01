"""The ICCS geosteering simulator of the DRL+PF demonstrator (Djecta et al., ICCS 2025), as a vectorised port.

The original (`solo-API-1-target_line/geosteering_v2.py`, `rl/state_last.py`) is a 2-D vertical section, 1 ft per
index along the horizontal distance x:

    geology     the BASE of a 15 ft layer, a random walk of its dip drawn from a kde of real dip changes
                (`distribution.json`), with up to two faults (between x = 300-500 and 800-1100 ft); the top is
                15 ft above (constant thickness). Positive down.
    well        starts flat in the middle of the layer; every 50 ft the agent sets two target-line control
                points, `act1` ft below the bit 25 ft ahead and `act2` ft below that 25 ft further, and the well
                follows them by a dogleg-limited S-curve (`curve.py`).
    gamma ray   read at the bit from the round-1 type log (`gr1.csv`) at the bit's depth below the base;
                noise-free in the original (`noise=False`); `gr_noise_rel` switches on the original's own noise
                model (correlated Gaussian, std a fraction of the log's range).
    filter      10,000 particles, each a boundary random walk; at every foot each particle steps, is weighted by
                the gamma-ray misfit, and the set is resampled every 25 ft.
    state       the demonstrator's 266-d input: the bit inclination and, for the 5 highest-posterior particles,
                their weight and 26 (top, base) distances over the last 50 ft, in layer thicknesses.

This port keeps the original's arithmetic, including its quirks, so that the trained DQN sees the inputs it was
trained on: the misfit also scores the gamma ray at (bit - particle angle), a meaningless second column; the
reward's angle penalty uses whether the FIRST new foot is inside; the first state shows the true boundary; the
dogleg constant carries an extra factor pi (radius 152 ft). What changed: the particles are numpy arrays (the
original deep-copies 10,000 Python objects at every resample, about 40 s an episode), the boundary is the random
geology (`TrueBoundaryFunc`; the snapshot overrode it with the round-1 well), the lateral is 1,450 ft (29
decisions, as in the DDRL dataset; the snapshot had 1,150), and out-of-log indices are clipped instead of wrapping.

With the same seed the geology is identical to the original's (one RandomState drawn in the same order); the
filter's draws are vectorised, so its particles match only in distribution (`tests/test_sim.py`).
"""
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

ASSETS = DATA_DIR / "iccs-sim"   # gr1.csv, distribution.json, dqn_best5.pth (from solo-API-1-target_line.zip)
WINDOW = 64                      # feet of particle history kept (the state reads the last 51)


@dataclass(frozen=True)
class SimConfig:
    lateral_ft: int = 1450        # 29 decisions of 50 ft
    decision_ft: int = 50
    thickness_ft: float = 15.0
    dogleg_deg_per_100ft: float = 12.0
    particles: int = 10000
    best: int = 5
    gr_noise_rel: float = 0.0     # the original's noise model: 0.01 (std 1% of the log's range, before smoothing)
    pf: bool = True               # run the filter (the demonstrator and PF correction need it; a DT does not)

    @property
    def n_disc(self) -> int:
        return self.lateral_ft + self.decision_ft

    @property
    def decisions(self) -> int:
        return self.lateral_ft // self.decision_ft


class Assets:
    """The type log and the dip-change kde, loaded once per process."""

    def __init__(self, root: Path = ASSETS, kde_seed: int = 0):
        gr = pd.read_csv(root / "gr1.csv")
        self.grid = np.arange(2, 3400, 0.5)
        self.log = np.interp(self.grid, gr["md"].to_numpy(), gr["GR"].to_numpy())
        self.ub_idx = int(np.where(self.grid == 3212.0)[0][0])
        d = json.loads((root / "distribution.json").read_text())
        kde = stats.gaussian_kde(d["dataset"], bw_method=d["bw_method_factor"])
        self.kde = kde.resample(size=10000, seed=np.random.RandomState(kde_seed))[0]
        self.zero_frac = d["total_zeros"] / d["total_samples"]


def _true_boundary(rs: np.random.RandomState, kde: np.ndarray, zero_frac: float, n_disc: int) -> np.ndarray:
    """`TrueBoundaryFunc` with `SubsurfaceState.get_next_state_random_true`: the base, one value per foot."""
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
    """One well at a time. `reset(seed)`, then `step(act1, act2)` 29 times; truth, gamma ray and the filter's
    state are read from the attributes and helpers below."""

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

    # ------------------------------------------------------------------ physics
    def gamma_at(self, svd: np.ndarray) -> np.ndarray:
        """The type log at `svd` ft below the base (bit - base), linearly interpolated (noise-free)."""
        log = self.assets.log
        p = np.clip(self.assets.ub_idx + self.h + np.asarray(svd, float) * 2, 0, len(log) - 2 - 1e-9)
        i0 = np.floor(p).astype(int)
        return (i0 + 1 - p) * log[i0] + (p - i0) * log[i0 + 1]

    def _measure(self, x: np.ndarray) -> None:
        """Gamma ray along the newly drilled feet x (one call of the original's eval_along_y, noise included)."""
        g = self.gamma_at(self.bitdepth[x] - self.boundary[x])
        if self.noise_std > 0:
            noise = self.noise_rs.normal(scale=self.noise_std, size=len(x))
            g = g + signal.fftconvolve(noise, self.noise_kernel, mode="same")
        self.gamma[x] = g

    # ------------------------------------------------------------------ filter
    def _pf_init(self) -> None:
        n = self.cfg.particles
        self.p_pos = self.rs.uniform(-1, 1, n)
        self.p_ang = self.rs.uniform(-0.02, 0.02, n)
        self.p_hist = np.zeros((n, WINDOW))
        self.p_hist[:, 0] = self.p_pos
        self.post = np.ones(n) / n
        self.snap_hist, self.snap_post = None, None

    def _pf_update(self, x: np.ndarray) -> None:
        """MainPF over the feet x: step every particle, weight by the misfit, resample every 25 ft. At a decision
        foot the set before resampling and the posterior one foot back are kept: the state is built from them."""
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
            r2 = self.gamma_at(self.bitdepth[i] - ang) - g        # the original's second (angle) column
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

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int, boundary: np.ndarray | None = None, start: np.ndarray | None = None) -> None:
        """A new well. `boundary` (n_disc + 1 values) replaces the random base, e.g. a real well's; `start`
        (decision_ft + 1 values) replaces the flat start in the middle of the layer, e.g. a drilled path. The filter
        assumes the base is known at x = 0, so a given boundary should start at 0."""
        cfg = self.cfg
        self.rs = np.random.RandomState(seed)                # geology, then the filter
        self.noise_rs = np.random.RandomState([seed, 1])     # the sensor: the same noise whatever drills the well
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
        """Drill the next 50 ft toward the target line (act1, act2 in ft, positive down); returns the reward."""
        deg1, deg2 = self._min_curvature(float(act1), float(act2))
        reward, inside = 0.0, False
        for k in range(self.cfg.decision_ft):
            j = self.bd - k
            centre = self.boundary[j] - self.adj / 2
            dist = abs(self.bitdepth[j] - centre) / (self.adj / 2)
            inside = self.boundary[j] - self.adj < self.bitdepth[j] < self.boundary[j]
            reward += -dist * 0.5 if inside else -2.0 + (1 - dist) * 0.5
        if inside:                                   # the original: inside at the first new foot (last k)
            pen = -0.25 * deg1 ** 2 - 0.25 * deg2 ** 2
            self.penalty += pen
            reward += pen
        x = np.arange(self.bd - self.cfg.decision_ft + 1, self.bd + 1)
        self._measure(x)
        if self.cfg.pf:
            self._pf_update(x)
        self.t += 1
        return reward

    # ------------------------------------------------------------------ readouts
    def inclination(self) -> float:
        """The original's state[0]: atan2 of the TVD change over the last 25 ft (rad, positive = dropping)."""
        bd = self.bd
        return math.atan2(self.bitdepth[bd] - self.bitdepth[bd - 25], 25)

    def truth_belief(self) -> np.ndarray:
        """[d_top, d_base] at the bit (ft): depth below the top and height above the base; both >= 0 inside."""
        bd = self.bd
        base, bit = self.boundary[bd], self.bitdepth[bd]
        return np.array([bit - (base - self.adj), base - bit])

    def true_dip_deg(self) -> float:
        """The base's dip at the bit, from its slope over the last 2 ft (deg, positive = deepening)."""
        bd = self.bd
        return float(np.degrees(np.arctan((self.boundary[bd] - self.boundary[bd - 2]) / 2)))

    def pf_belief(self) -> dict:
        """The filter at the bit, from the set and weights the state uses: posterior mean, MAP and spread of
        [d_top, d_base]."""
        bd, bit = self.bd, self.bitdepth[self.bd]
        base = self.snap_hist[:, bd % WINDOW]
        w = self.snap_post
        mean = float(w @ base)
        std = float(np.sqrt(w @ (base - mean) ** 2))
        b_map = float(base[int(np.argmax(w))])
        to_belief = lambda b: np.array([bit - (b - self.adj), b - bit])
        slope = (base - self.snap_hist[:, (bd - 2) % WINDOW]) / 2           # as true_dip_deg: over the last 2 ft
        dip = float(np.degrees(np.arctan(w @ slope)))
        return {"mean": to_belief(mean), "map": to_belief(b_map), "std": std, "dip": dip}

    def demonstrator_state(self) -> np.ndarray:
        """The DQN's 266-d input. After reset the original shows the TRUE boundary with equal weights."""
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
        """What the sequence model sees (paper Sec. 3.1): the gamma ray over the last 50 ft every 2 ft (26),
        the inclination (rad) and the bit's TVD below its start in layer thicknesses."""
        bd = self.bd
        ax = np.arange(bd - self.cfg.decision_ft, bd + 1, 2)
        return np.concatenate([self.gamma[ax], [self.inclination(), (self.bitdepth[bd] - self.bitdepth[0]) / self.adj]]
                              ).astype(np.float32)

    def in_layer(self) -> np.ndarray:
        """Per drilled foot after the start (x = 51 .. bd): inside the layer."""
        x = np.arange(self.cfg.decision_ft + 1, self.bd + 1)
        b = self.boundary[x]
        return (b - self.adj < self.bitdepth[x]) & (self.bitdepth[x] < b)

    def rcr(self) -> float:
        """Reservoir Contact Ratio (Eq. 20): share of the drilled feet inside the layer."""
        return float(self.in_layer().mean())

    def centre_distance(self) -> float:
        """Mean absolute distance (ft) of the bit from the centre of the layer over the same drilled feet as rcr."""
        x = np.arange(self.cfg.decision_ft + 1, self.bd + 1)
        return float(np.abs(self.bitdepth[x] - (self.boundary[x] - self.adj / 2)).mean())
