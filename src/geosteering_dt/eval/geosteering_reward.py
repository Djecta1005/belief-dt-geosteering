"""Exact geosteering reward, ported from the simulator (`pf_step`).

Per drilled foot between the layer top and base boundaries:

    inside  (top < bit < base):  r += -|bit - center| / (halfspan) * inside_scale
    outside                    :  r += -outside_factor * |dvs|
                                   r += (-|bit - center|/halfspan + 1) * inside_scale

where center = (top + base) / 2 and halfspan = (base - top) / 2. Summing over a
decision segment reproduces the env's per-step reward (sans the dogleg and the
terminal horizontality penalties, which need the steering geometry). The DDRL
data already carries the env reward; this port is used to score the EXPERT
dataset with the *same* shaping so the two datasets are comparable.
"""
from __future__ import annotations

import numpy as np


def segment_reward(bit, top, base, vs, outside_factor: float = 2.0,
                   inside_scale: float = 0.5) -> float:
    """Reward for one decision segment given per-foot arrays.

    bit/top/base: TVD of the bit, layer top, layer base at each sampled foot.
    vs: vertical-section (horizontal) coordinate at each foot (for the outside
    horizontal-distance penalty). All arrays same length, ordered along MD.
    """
    bit = np.asarray(bit, float); top = np.asarray(top, float)
    base = np.asarray(base, float); vs = np.asarray(vs, float)
    center = 0.5 * (top + base)
    halfspan = np.maximum(0.5 * (base - top), 1e-6)
    inside = (bit > top) & (bit < base)
    nd = np.abs(bit - center) / halfspan
    dvs = np.abs(np.diff(vs, prepend=vs[:1]))

    r_inside = -nd * inside_scale
    r_outside = -outside_factor * dvs + (-nd + 1.0) * inside_scale
    per_foot = np.where(inside, r_inside, r_outside)
    return float(per_foot.sum())


def contact_ratio(bit, top, base, vs) -> float:
    """True Reservoir Contact Ratio over a path: vs-weighted fraction inside layer
    (mirrors the simulator's `contact()`)."""
    bit = np.asarray(bit, float); top = np.asarray(top, float)
    base = np.asarray(base, float); vs = np.asarray(vs, float)
    inside = (bit > top) & (bit < base)
    dvs = np.abs(np.diff(vs, prepend=vs[:1]))
    tot = dvs.sum()
    return float((dvs * inside).sum() / tot) if tot > 0 else float("nan")
