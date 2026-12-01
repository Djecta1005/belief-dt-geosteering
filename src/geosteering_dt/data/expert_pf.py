"""Self-contained particle filter for the *probabilistic* expert belief.

The non-probabilistic expert builder uses the player's single interpreted boundary
as a point belief. This module instead maintains a DISTRIBUTION over the boundary
location along the well, mirroring the DDRL/particle-filter setup and realising the
ICCS-2026 abstract's "particle-filter belief updates + Transformer sequence
modeling".

Mechanics (uses only `artifacts/processed/kde_dynamics.npz`, extracted once from
the simulator's `distribution.json`, plus each player's interpreted boundary):

  * a particle is a base-boundary TVD that evolves along MD by the simulator's
    stochastic angle model: angle += kde-sampled delta (98% zero -> mostly flat),
    pos += tan(angle);
  * at each decision the particles are reweighted by Gaussian likelihood against
    the player's interpreted base boundary at the bit, then resampled on low ESS;
  * the belief at the bit is the weighted mean and std of (d_top, d_base) over the
    particle cloud -- a genuine probabilistic belief with calibrated uncertainty
    that grows where the player has not interpreted and shrinks where they have.

Returned per decision step: belief mean (2,), belief std (2,).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from ..config import PROCESSED_DIR

_KDE = None


def load_kde(path: Path | None = None):
    global _KDE
    if _KDE is None:
        path = path or (PROCESSED_DIR / "kde_dynamics.npz")
        d = np.load(path)
        _KDE = (d["delta"].astype(np.float32), float(d["zero_frac"]))
    return _KDE


def _propagate(pos, angle, n_steps, rng, delta_pool, zero_frac,
               max_angle=0.15, fault_through_max=20.0):
    """Advance particle boundary by n_steps MD-feet (vectorised over particles)."""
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
    """Run the PF over one player; return belief mean/std arrays (T, 2).

    bit_md, bit_tvd: (T,) bit MD and TVD at each decision.
    top_bit, base_bit: (T,) interpreted top/base boundary TVD at the bit per step.
    """
    delta_pool, zero_frac = load_kde()
    rng = np.random.default_rng(seed)
    bit_md = np.asarray(bit_md, float); bit_tvd = np.asarray(bit_tvd, float)
    top_bit = np.asarray(top_bit, float); base_bit = np.asarray(base_bit, float)
    T = len(bit_md)

    pos = base_bit[0] + rng.normal(0, prior_std, n_particles)  # particle base TVD
    angle = np.zeros(n_particles)
    w = np.ones(n_particles) / n_particles

    out_mean = np.zeros((T, 2), np.float32)
    out_std = np.zeros((T, 2), np.float32)
    prev_md = bit_md[0]
    for i in range(T):
        n_steps = round(abs(bit_md[i] - prev_md))
        pos, angle = _propagate(pos, angle, n_steps, rng, delta_pool, zero_frac)
        prev_md = bit_md[i]

        w = w * np.exp(-0.5 * ((pos - base_bit[i]) / obs_std) ** 2)  # vs interpretation
        s = w.sum()
        w = (w / s) if s > 1e-12 else np.ones(n_particles) / n_particles

        # belief in normalised (d_top, d_base) like the rest of the pipeline
        h = max(base_bit[i] - top_bit[i], 1e-6)
        d_top = np.full(n_particles, (bit_tvd[i] - top_bit[i]) / h)  # top ~fixed
        d_base = (pos - bit_tvd[i]) / h                              # per particle
        mean = np.array([np.average(d_top, weights=w),
                         np.average(d_base, weights=w)], np.float32)
        std = np.array([0.0,
                        np.sqrt(np.average((d_base - mean[1]) ** 2, weights=w))], np.float32)
        out_mean[i] = mean
        out_std[i] = std

        # resample on low effective sample size
        ess = 1.0 / np.sum(w ** 2)
        if ess < n_particles / 2:
            idx = rng.choice(n_particles, n_particles, p=w)
            pos, angle = pos[idx], angle[idx]
            w = np.ones(n_particles) / n_particles
    return out_mean, out_std
