from __future__ import annotations

import numpy as np

from ..config import N_REALIZATIONS, N_LOOKAHEAD, STATE_DIM

THICKNESS = 15.0


def _block_offsets() -> list[int]:
    offs = []
    cur = 1
    for _ in range(N_REALIZATIONS):
        cur += 1
        offs.append(cur)
        cur += 2 * N_LOOKAHEAD
    return offs


_BLOCK_OFFSETS = _block_offsets()
_WEIGHT_IDX = [o - 1 for o in _BLOCK_OFFSETS]


def parse_states(states: np.ndarray) -> dict:
    states = np.asarray(states, dtype=np.float32)
    assert states.shape[-1] == STATE_DIM, f"expected last dim {STATE_DIM}, got {states.shape}"
    n = states.shape[0]
    inc = states[:, 0]
    weights = states[:, _WEIGHT_IDX]
    pairs = np.empty((n, N_REALIZATIONS, N_LOOKAHEAD, 2), dtype=np.float32)
    for r, off in enumerate(_BLOCK_OFFSETS):
        pairs[:, r] = states[:, off:off + 2 * N_LOOKAHEAD].reshape(n, N_LOOKAHEAD, 2)
    return {"inc": inc, "weights": weights, "pairs": pairs}


def belief_targets(states: np.ndarray, with_uncertainty: bool = False):
    parsed = parse_states(states)
    nearest = parsed["pairs"][:, :, -1, :]
    mean = nearest[:, 0, :].astype(np.float32)
    std = nearest.std(axis=1).astype(np.float32)
    return (mean, std) if with_uncertainty else mean


def in_reservoir(belief: np.ndarray) -> np.ndarray:
    belief = np.asarray(belief, dtype=np.float32)
    return (belief[..., 0] >= 0.0) & (belief[..., 1] >= 0.0)
