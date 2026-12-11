from __future__ import annotations

import numpy as np


def segment_reward(bit, top, base, vs, outside_factor: float = 2.0,
                   inside_scale: float = 0.5) -> float:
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
    bit = np.asarray(bit, float); top = np.asarray(top, float)
    base = np.asarray(base, float); vs = np.asarray(vs, float)
    inside = (bit > top) & (bit < base)
    dvs = np.abs(np.diff(vs, prepend=vs[:1]))
    tot = dvs.sum()
    return float((dvs * inside).sum() / tot) if tot > 0 else float("nan")
