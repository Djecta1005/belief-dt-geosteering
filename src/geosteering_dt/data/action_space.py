"""Discrete <-> continuous steering-action conversion.

The DDRL dataset stores the steering action as a single index in [0, 624] over a
25x25 grid of (delta_inclination, delta_azimuth). The papers describe the action
as a continuous pair (d_incl, d_azim) regressed with MSE. We expose both views.

Decoding assumption (documented, configurable):
  index = azim_idx * GRID + incl_idx        (inclination is the fast axis)
which makes the most common indices (8, 9, 10) pure-inclination moves with no
azimuth change -- consistent with the 2-D vertical-cross-section simulator where
azimuth is essentially fixed. Each axis index in [0, GRID-1] maps linearly to
[-halfspan, +halfspan]; index (GRID-1)/2 == 0 (no change).

The physical halfspan only rescales regression targets; it does not change the
grid topology, the accuracy/RCR metrics, or any conclusions.
"""
from __future__ import annotations

import numpy as np


def decode_indices(idx: np.ndarray, grid: int = 25,
                   incl_halfspan: float = 1.0, azim_halfspan: float = 1.0,
                   incl_fast: bool = True) -> np.ndarray:
    """Map discrete action indices -> continuous (d_incl, d_azim) in physical units.

    Returns array of shape (..., 2).
    """
    idx = np.asarray(idx, dtype=np.int64)
    if incl_fast:
        incl_idx = idx % grid
        azim_idx = idx // grid
    else:
        azim_idx = idx % grid
        incl_idx = idx // grid
    half = (grid - 1) / 2.0
    d_incl = (incl_idx - half) / half * incl_halfspan
    d_azim = (azim_idx - half) / half * azim_halfspan
    return np.stack([d_incl, d_azim], axis=-1).astype(np.float32)


def encode_continuous(cont: np.ndarray, grid: int = 25,
                      incl_halfspan: float = 1.0, azim_halfspan: float = 1.0,
                      incl_fast: bool = True) -> np.ndarray:
    """Map continuous (d_incl, d_azim) -> nearest discrete index in [0, grid**2-1].

    Inverse of :func:`decode_indices` up to grid quantisation. Used to score a
    regression head with discrete-accuracy / RCR metrics.
    """
    cont = np.asarray(cont, dtype=np.float32)
    half = (grid - 1) / 2.0
    incl_idx = np.rint(cont[..., 0] / max(incl_halfspan, 1e-9) * half + half)
    azim_idx = np.rint(cont[..., 1] / max(azim_halfspan, 1e-9) * half + half)
    incl_idx = np.clip(incl_idx, 0, grid - 1).astype(np.int64)
    azim_idx = np.clip(azim_idx, 0, grid - 1).astype(np.int64)
    if incl_fast:
        return azim_idx * grid + incl_idx
    return incl_idx * grid + azim_idx
