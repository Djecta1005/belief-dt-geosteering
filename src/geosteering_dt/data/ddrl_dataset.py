"""Convert the cleaned DDRL pickle into compact, model-ready arrays.

Output (saved as a single ``.npz`` for fast reload):
    states   (N, 266)  float32
    actions  (N,)      int64    discrete steering index in [0, 624]
    rtg      (N,)      float32  return-to-go
    rewards  (N,)      float32
    belief   (N, 2)    float32  PF-consensus [d_top, d_base]
    in_res   (N,)      bool     in-reservoir flag from consensus belief
    ep_id    (N,)      int64    episode id
    ep_start (E,)      int64    row index where each episode begins
    ep_len   (E,)      int64    length of each episode (29 for DDRL)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from ..config import DDRL_PKL, PROCESSED_DIR
from .state_decode import belief_targets, in_reservoir


def build_ddrl_arrays(pkl_path: Path = DDRL_PKL, max_episodes: int | None = None) -> dict:
    import pandas as pd

    with open(pkl_path, "rb") as f:
        df = pd.read_pickle(f)

    # keep a stable per-episode, per-step ordering
    df = df.sort_values(["episode_id", "step_t"]).reset_index(drop=True)
    if max_episodes is not None:
        keep = df["episode_id"].unique()[:max_episodes]
        df = df[df["episode_id"].isin(keep)].reset_index(drop=True)

    states = np.stack(df["state_t"].apply(lambda x: np.asarray(x, np.float32)).to_numpy())
    actions = df["action_t"].to_numpy(np.int64)
    rtg = df["return_to_go_t"].to_numpy(np.float32)
    rewards = df["reward_t"].to_numpy(np.float32)
    ep_id = df["episode_id"].to_numpy(np.int64)

    belief, belief_std = belief_targets(states, with_uncertainty=True)
    in_res = in_reservoir(belief)

    # episode boundaries (df is sorted by episode then step)
    _, ep_start = np.unique(ep_id, return_index=True)
    ep_start = np.sort(ep_start)
    ep_len = np.diff(np.append(ep_start, len(ep_id)))

    return {
        "states": states,
        "actions": actions,
        "rtg": rtg,
        "rewards": rewards,
        "belief": belief,
        "belief_std": belief_std,   # PF posterior spread over particles (calibration ref)
        "in_res": in_res,
        "ep_id": ep_id,
        "ep_start": ep_start.astype(np.int64),
        "ep_len": ep_len.astype(np.int64),
    }


def save_arrays(arrays: dict, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return out_path


def prepare_ddrl(out_path=None, max_episodes: int | None = None) -> Path:
    out_path = Path(out_path) if out_path else (PROCESSED_DIR / "ddrl.npz")
    arrays = build_ddrl_arrays(max_episodes=max_episodes)
    save_arrays(arrays, out_path)
    return out_path
