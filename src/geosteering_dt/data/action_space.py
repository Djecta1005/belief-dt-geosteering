from __future__ import annotations

import numpy as np


def decode_indices(idx: np.ndarray, grid: int = 25,
                   incl_halfspan: float = 1.0, azim_halfspan: float = 1.0,
                   incl_fast: bool = True) -> np.ndarray:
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
    cont = np.asarray(cont, dtype=np.float32)
    half = (grid - 1) / 2.0
    incl_idx = np.rint(cont[..., 0] / max(incl_halfspan, 1e-9) * half + half)
    azim_idx = np.rint(cont[..., 1] / max(azim_halfspan, 1e-9) * half + half)
    incl_idx = np.clip(incl_idx, 0, grid - 1).astype(np.int64)
    azim_idx = np.clip(azim_idx, 0, grid - 1).astype(np.int64)
    if incl_fast:
        return azim_idx * grid + incl_idx
    return incl_idx * grid + azim_idx
