from __future__ import annotations

from pathlib import Path
import numpy as np

from ..config import PROCESSED_DIR

_KDE = None


def load_kde(path: Path | None = None):
    global _KDE
    if _KDE is None:
        path = path or (PROCESSED_DIR / "kde_dynamics.npz")
        if not Path(path).is_file():
            raise FileNotFoundError(f"no dip-change samples at {path}: download them with "
                                    f"`python scripts/download_data.py --offline` (see data/README.md)")
        d = np.load(path)
        _KDE = (d["delta"].astype(np.float32), float(d["zero_frac"]))
    return _KDE


def _propagate(pos, angle, n_steps, rng, delta_pool, zero_frac,
               max_angle=0.15, fault_through_max=20.0):
    M = pos.shape[0]
    for _ in range(max(int(n_steps), 0)):
        draw = rng.random(M)
        delta = np.where(draw < zero_frac, 0.0,
                         delta_pool[rng.integers(0, delta_pool.size, M)])
        delta = delta + rng.normal(0, 0.005, M)
        angle = np.clip(angle + delta, -max_angle, max_angle)
        step = np.tan(angle)
        step = np.clip(step, -fault_through_max, fault_through_max)
        pos = pos + step
    return pos, angle


def pf_belief_for_player(bit_md, bit_tvd, top_bit, base_bit,
                         n_particles=256, obs_std=2.0, prior_std=8.0,
                         seed=0):
    delta_pool, zero_frac = load_kde()
    rng = np.random.default_rng(seed)
    bit_md = np.asarray(bit_md, float); bit_tvd = np.asarray(bit_tvd, float)
    top_bit = np.asarray(top_bit, float); base_bit = np.asarray(base_bit, float)
    T = len(bit_md)

    pos = base_bit[0] + rng.normal(0, prior_std, n_particles)
    angle = np.zeros(n_particles)
    w = np.ones(n_particles) / n_particles

    out_mean = np.zeros((T, 2), np.float32)
    out_std = np.zeros((T, 2), np.float32)
    prev_md = bit_md[0]
    for i in range(T):
        n_steps = round(abs(bit_md[i] - prev_md))
        pos, angle = _propagate(pos, angle, n_steps, rng, delta_pool, zero_frac)
        prev_md = bit_md[i]

        w = w * np.exp(-0.5 * ((pos - base_bit[i]) / obs_std) ** 2)
        s = w.sum()
        w = (w / s) if s > 1e-12 else np.ones(n_particles) / n_particles

        h = max(base_bit[i] - top_bit[i], 1e-6)
        d_top = np.full(n_particles, (bit_tvd[i] - top_bit[i]) / h)
        d_base = (pos - bit_tvd[i]) / h
        mean = np.array([np.average(d_top, weights=w),
                         np.average(d_base, weights=w)], np.float32)
        std = np.array([0.0,
                        np.sqrt(np.average((d_base - mean[1]) ** 2, weights=w))], np.float32)
        out_mean[i] = mean
        out_std[i] = std

        ess = 1.0 / np.sum(w ** 2)
        if ess < n_particles / 2:
            idx = rng.choice(n_particles, n_particles, p=w)
            pos, angle = pos[idx], angle[idx]
            w = np.ones(n_particles) / n_particles
    return out_mean, out_std
