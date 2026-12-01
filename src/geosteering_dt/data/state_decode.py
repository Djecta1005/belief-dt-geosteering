"""Decode the 266-d DDRL state and derive belief targets.

Verified against the actual simulator (`geosteering_landing_md.py`, `pf_step`):

    state[0]                                  = bit inclination, atan2(dTVD, 25)
    then for each of best=5 highest-posterior particles:
        [ posterior_weight,
          26 * ( pair0, pair1 ) ]             # 1 + 52 = 53 each
    1 + 5*53 = 266.

Each lookahead pair is, with thickness h = calc_adj = 15:
    pair0 = (bit - boundary + h) / h          # signed depth below the TOP boundary
    pair1 = (boundary - bit) / h              # signed depth above the BASE boundary
and pair0 + pair1 == 1 by construction. The bit is INSIDE the layer iff both
components are in [0, 1], i.e. (pair0 >= 0) AND (pair1 >= 0). The 26 pairs run
from the oldest logged depth to the bit; the NEAREST-to-bit pair is index -1.

The structured belief target b* = [d_top, d_base] is the posterior-WEIGHTED
consensus of the nearest pair across the 5 particles (a proper PF consensus, not
a plain mean). The inter-particle weighted std gives an optional uncertainty
channel for a Gaussian belief head (Paper 3's per-dimension-variance extension).
"""
from __future__ import annotations

import numpy as np

from ..config import N_REALIZATIONS, N_LOOKAHEAD, STATE_DIM

THICKNESS = 15.0  # calc_adj in the simulator (layer thickness in ft)


def _block_offsets() -> list[int]:
    """Start index of each particle's pair block. Layout: inc(1) + 5*[w(1)+52]."""
    offs = []
    cur = 1  # index 0 is inclination
    for _ in range(N_REALIZATIONS):
        cur += 1  # particle posterior weight
        offs.append(cur)
        cur += 2 * N_LOOKAHEAD
    return offs


_BLOCK_OFFSETS = _block_offsets()
_WEIGHT_IDX = [o - 1 for o in _BLOCK_OFFSETS]


def parse_states(states: np.ndarray) -> dict:
    """Vectorised parse of a (N, 266) state matrix.

    Returns:
      inc      (N,)                              bit inclination
      weights  (N, 5)                            particle posterior weights
      pairs    (N, 5, 26, 2)                     (pair0, pair1) per particle/lookahead
    """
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
    """Structured belief b* = [d_top, d_base] at the bit, from the PF state.

    The particles are sorted by posterior in the simulator, so block 0 is the MAP
    particle -- exactly the env's ``best_state`` interpretation -- and we use its
    nearest-to-bit pair as the point belief. (The raw posterior weights underflow
    to ~0 between resamples and are not a usable simplex, so MAP is the robust
    choice over weighted averaging.) The uncertainty is the spread (std) of the
    nearest pair across the 5 retained particles -- the PF ensemble disagreement.
    """
    parsed = parse_states(states)
    nearest = parsed["pairs"][:, :, -1, :]                # (N, 5, 2) nearest-to-bit
    mean = nearest[:, 0, :].astype(np.float32)            # MAP particle (best_state)
    std = nearest.std(axis=1).astype(np.float32)          # ensemble spread
    return (mean, std) if with_uncertainty else mean


def in_reservoir(belief: np.ndarray) -> np.ndarray:
    """Boolean (N,) -- bit inside the layer iff both belief components >= 0
    (equivalently both in [0, 1], since pair0 + pair1 == 1)."""
    belief = np.asarray(belief, dtype=np.float32)
    return (belief[..., 0] >= 0.0) & (belief[..., 1] >= 0.0)
