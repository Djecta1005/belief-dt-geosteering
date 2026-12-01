"""Sliding-window Decision-Transformer dataset over the processed arrays.

Each item is a context window of length K ending at some step of an episode,
left-padded when the episode is shorter than K near its start:

    rtg        (K,)        return-to-go (normalised)
    states     (K, 266)    standardised observations
    actions_in (K,)        previous actions a_{t-1} (int index; -1 -> 0 pad)
    actions_ct (K, 2)      previous actions, continuous (for cont. action head)
    act_target (K,)        target action index a_t
    act_target_ct (K, 2)   target action, continuous
    belief     (K, 2)      PF-consensus belief target (standardised)
    in_res     (K,)        in-reservoir flag (bool)
    timesteps  (K,)        absolute step index within the episode
    mask       (K,)        1 for valid positions, 0 for left padding

Splitting is done at the EPISODE level (80/10/10) to avoid leaking overlapping
windows across train/val/test. Normalisation statistics are fit on TRAIN only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from .action_space import decode_indices


@dataclass
class NormStats:
    state_mean: np.ndarray
    state_std: np.ndarray
    rtg_scale: float
    belief_mean: np.ndarray
    belief_std: np.ndarray

    def to_dict(self):
        return {
            "state_mean": self.state_mean,
            "state_std": self.state_std,
            "rtg_scale": np.float32(self.rtg_scale),
            "belief_mean": self.belief_mean,
            "belief_std": self.belief_std,
        }

    @classmethod
    def from_npz(cls, d):
        return cls(
            state_mean=d["state_mean"], state_std=d["state_std"],
            rtg_scale=float(d["rtg_scale"]),
            belief_mean=d["belief_mean"], belief_std=d["belief_std"],
        )


def episode_split(n_ep: int, val: float, test: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_ep)
    n_test = int(round(test * n_ep))
    n_val = int(round(val * n_ep))
    test_ids = perm[:n_test]
    val_ids = perm[n_test:n_test + n_val]
    train_ids = perm[n_test + n_val:]
    return np.sort(train_ids), np.sort(val_ids), np.sort(test_ids)


def fit_norm_stats(arr: dict, train_rows: np.ndarray) -> NormStats:
    s = arr["states"][train_rows]
    state_mean = s.mean(0).astype(np.float32)
    state_std = (s.std(0) + 1e-6).astype(np.float32)
    rtg_scale = float(np.abs(arr["rtg"][train_rows]).max() + 1e-6)
    b = arr["belief"][train_rows]
    belief_mean = b.mean(0).astype(np.float32)
    belief_std = (b.std(0) + 1e-6).astype(np.float32)
    return NormStats(state_mean, state_std, rtg_scale, belief_mean, belief_std)


class GeosteeringSequenceDataset(Dataset):
    def __init__(self, arr: dict, ep_ids: np.ndarray, stats: NormStats,
                 context_length: int = 20, action_cfg=None):
        self.K = context_length
        self.stats = stats
        self.action_cfg = action_cfg

        self.states = arr["states"]
        self.actions = arr["actions"]
        self.rtg = arr["rtg"]
        self.belief = arr["belief"]
        self.in_res = arr["in_res"]
        ep_start = arr["ep_start"]
        ep_len = arr["ep_len"]

        # continuous action lookup table for the whole dataset
        grid = getattr(action_cfg, "grid", 25)
        ih = getattr(action_cfg, "incl_halfspan", 1.0)
        ah = getattr(action_cfg, "azim_halfspan", 1.0)
        self.actions_ct = decode_indices(self.actions, grid, ih, ah)

        ep_ids = set(int(e) for e in ep_ids)
        # build (start_row, end_step_local, ep_first_row, ep_length) index of windows
        self.index = []
        for e in range(len(ep_start)):
            if e not in ep_ids:
                continue
            first = int(ep_start[e])
            length = int(ep_len[e])
            for t in range(length):
                self.index.append((first, t, length))
        self.index = np.asarray(self.index, dtype=np.int64)

    def __len__(self):
        return len(self.index)

    def all_rows(self) -> np.ndarray:
        """Row indices of every step belonging to this split (for stats / eval)."""
        rows = []
        for first, t, length in self.index:
            rows.append(first + t)
        return np.asarray(rows, dtype=np.int64)

    def _norm_state(self, s):
        return (s - self.stats.state_mean) / self.stats.state_std

    def _norm_belief(self, b):
        return (b - self.stats.belief_mean) / self.stats.belief_std

    def __getitem__(self, i):
        first, t, length = self.index[i]
        K = self.K
        lo = t - K + 1
        valid = K if lo >= 0 else K + lo
        lo = max(lo, 0)
        rows = np.arange(first + lo, first + t + 1)  # length = valid
        pad = K - valid

        def lpad(x, fill=0.0):
            if pad == 0:
                return x
            pad_block = np.full((pad,) + x.shape[1:], fill, dtype=x.dtype)
            return np.concatenate([pad_block, x], axis=0)

        states = self._norm_state(self.states[rows]).astype(np.float32)
        rtg = (self.rtg[rows] / self.stats.rtg_scale).astype(np.float32)
        belief = self._norm_belief(self.belief[rows]).astype(np.float32)
        in_res = self.in_res[rows].astype(np.float32)
        act_idx = self.actions[rows].astype(np.int64)
        act_ct = self.actions_ct[rows].astype(np.float32)
        timesteps = np.arange(lo, t + 1, dtype=np.int64)

        # previous-action inputs (shift right within the window)
        act_in = np.concatenate([[0], act_idx[:-1]]).astype(np.int64) if valid > 0 else act_idx
        act_in_ct = np.concatenate([np.zeros((1, 2), np.float32), act_ct[:-1]], axis=0) \
            if valid > 0 else act_ct

        item = {
            "rtg": lpad(rtg[:, None])[:, 0],
            "states": lpad(states),
            "actions_in": lpad(act_in[:, None])[:, 0],
            "actions_in_ct": lpad(act_in_ct),
            "act_target": lpad(act_idx[:, None])[:, 0],
            "act_target_ct": lpad(act_ct),
            "belief": lpad(belief),
            "in_res": lpad(in_res[:, None])[:, 0],
            "timesteps": lpad(timesteps[:, None])[:, 0],
            "mask": lpad(np.ones(valid, np.float32)),
        }
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in item.items()}
