"""Dogleg-limited target-line curve, vendored from the ICCS simulator (`target_line_curve.py`).

The well follows the target line through two control points by an S-curve of two circular arcs of radius
r = 1 / dogleg, found by bisection on the angle at which the first arc ends. The logic is the original's; only
dead code, plotting and the module-level `random.seed(42)` were removed.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.linalg import inv

EPS = 1e-7


def dl_s_curve_find_y(x21, y21, x22, y22, r, alpha):
    """End of the second arc when the first one ends at angle `alpha`: (x_last, y on the curve, y on the line)."""
    x_centre = np.cos(-math.pi / 2 + alpha) * r * 2
    y_centre = r + np.sin(-math.pi / 2 + alpha) * r * 2
    line_angle = math.atan2(y22 - y21, x22 - x21)
    x_last = x_centre + np.cos(math.pi / 2 + line_angle) * r
    y_curve = y_centre + np.sin(math.pi / 2 + line_angle) * r
    y_line = (x_last - x21) / (x22 - x21) * (y22 - y21) + y21
    return x_last, y_curve, y_line


def dl_s_curve_bin_search(x21, y21, x22, y22, r, segemnt_length=30, sample_density=0.1, run_recursive=True):
    line_angle = math.atan2(y22 - y21, x22 - x21)
    alpha_min_start = max(line_angle, 0)
    alpha_min, alpha_max = alpha_min_start, 90.0 / 180 * math.pi
    alpha = (alpha_max + alpha_min) / 2
    while alpha_max - alpha_min > EPS:
        alpha = (alpha_max + alpha_min) / 2
        x_last, y_curve, y_line = dl_s_curve_find_y(x21, y21, x22, y22, r, alpha)
        if abs(y_curve - y_line) < EPS:
            break
        if y_curve > y_line:
            alpha_max = alpha
        else:
            alpha_min = alpha

    if alpha < alpha_min_start + EPS * 4 and run_recursive:
        inverted_x, inverted_y = dl_s_curve_bin_search(x21, -y21, x22, -y22, r, segemnt_length=segemnt_length,
                                                       sample_density=sample_density, run_recursive=False)
        if inverted_x is not None:
            return inverted_x, -inverted_y

    last_element = math.ceil(segemnt_length / sample_density)
    angle_sample_density = sample_density / r

    angles_1 = np.arange(-math.pi / 2 + angle_sample_density, -math.pi / 2 + alpha, angle_sample_density)
    x_circle_1 = np.cos(angles_1) * r
    y_circle_1 = r + np.sin(angles_1) * r

    y_offset = 0
    x_line_1, y_line_1 = np.zeros(0), np.zeros(0)
    if y_line - y_curve > EPS:
        if alpha < alpha_max - EPS * 2:
            return None, None
        y_offset = y_line - y_curve
        y_line_1 = r + np.arange(sample_density, y_offset, sample_density)
        x_line_1 = np.ones(len(y_line_1)) * r

    x_centre = np.cos(-math.pi / 2 + alpha) * r * 2
    y_centre = r + np.sin(-math.pi / 2 + alpha) * r * 2 + y_offset
    angles_2 = np.arange(math.pi / 2 + alpha, math.pi / 2 + line_angle, -angle_sample_density)
    x_circle_2 = x_centre + np.cos(angles_2) * r
    y_circle_2 = y_centre + np.sin(angles_2) * r

    x_last = x_centre + np.cos(math.pi / 2 + line_angle) * r
    y_last = y_centre + np.sin(math.pi / 2 + line_angle) * r
    t_line = np.arange(last_element) * sample_density + sample_density
    x_line_2 = x_last + t_line * math.cos(line_angle)
    y_line_2 = y_last + t_line * math.sin(line_angle)

    full_x = np.concatenate([x_circle_1, x_line_1, x_circle_2, x_line_2])
    full_y = np.concatenate([y_circle_1, y_line_1, y_circle_2, y_line_2])
    return full_x[0:last_element + 1], full_y[0:last_element + 1]


def dl_curve_general_angle(line_1_angle, x12, y12, x21, y21, x22, y22, r, segemnt_length=30, sample_density=0.1):
    c, s = np.cos(line_1_angle), np.sin(line_1_angle)
    affine = np.array([[c, -s, x12], [s, c, y12], [0, 0, 1]])
    affine_inv = inv(affine)
    v21_tr = affine_inv.dot(np.array([x21, y21, 1]))
    v22_tr = affine_inv.dot(np.array([x22, y22, 1]))
    xs_tr, ys_tr = dl_s_curve_bin_search(v21_tr[0], v21_tr[1], v22_tr[0], v22_tr[1], r,
                                         segemnt_length=segemnt_length, sample_density=sample_density)
    results = affine.dot(np.vstack([xs_tr, ys_tr, np.ones(len(xs_tr))]))
    return results[0, :], results[1, :]


def dl_curve_general(x11, y11, x12, y12, x21, y21, x22, y22, r, segemnt_length=30 * 5, sample_density=0.5):
    """The curve from the segment (x11, y11)-(x12, y12) onto the line (x21, y21)-(x22, y22)."""
    angle_1 = math.atan2(y12 - y11, x12 - x11)
    return dl_curve_general_angle(angle_1, x12, y12, x21, y21, x22, y22, r,
                                  segemnt_length=segemnt_length, sample_density=sample_density)
