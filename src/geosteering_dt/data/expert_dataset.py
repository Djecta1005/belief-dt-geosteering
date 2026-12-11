from __future__ import annotations

from pathlib import Path
import glob
import json
import numpy as np

from ..config import EXPERT_DIR, PROCESSED_DIR
from ..eval.geosteering_reward import segment_reward, contact_ratio

N_LOOKAHEAD = 26
LOOKAHEAD_STEP = 30.0
N_HORIZONS = 6
EXPERT_STATE_DIM = 4 + 2 * N_LOOKAHEAD


def _interp(x, xp, fp):
    order = np.argsort(xp)
    xp, fp = np.asarray(xp)[order], np.asarray(fp)[order]
    xp, idx = np.unique(xp, return_index=True)
    return np.interp(x, xp, fp[idx])


def _well_arrays(well_points):
    md = np.array([w["md"] for w in well_points], float)
    incl = np.array([w["incl"] for w in well_points], float)
    azim = np.array([w["azim"] for w in well_points], float)
    tvd = np.array([w["tvd"] for w in well_points], float)
    vs = np.array([w["vs"] for w in well_points], float)
    return md, incl, azim, tvd, vs


def _horizon_tvds(snapshot, md):
    hz = np.asarray(snapshot["horizon_depths"], float)
    if hz.size == 0:
        hz = np.zeros(N_HORIZONS)
    elif hz.size < N_HORIZONS:
        hz = np.concatenate([hz, np.full(N_HORIZONS - hz.size, hz[-1])])
    else:
        hz = hz[:N_HORIZONS]
    mdp = np.asarray(snapshot["md_points"], float)
    shifts = np.asarray(snapshot["tvd_shifts"], float)
    n = min(len(mdp), len(shifts))
    shift = _interp(md, mdp[:n], shifts[:n]) if n >= 1 else 0.0
    return hz + shift


def _load_player(path):
    d = json.load(open(path))
    snaps = sorted(d["interpretation_time_lapse"], key=lambda s: s["timestamp"])
    snaps = [s for s in snaps if s.get("md_points")]
    return d, snaps


def _select_target_pair(players, round_dir):
    counts = np.zeros(N_HORIZONS - 1)
    for path in players:
        try:
            d, snaps = _load_player(path)
        except Exception:
            continue
        md, incl, azim, tvd, vs = _well_arrays(d["final_trajectory"]["well_points"])
        for s in snaps:
            bit_md = float(np.max(s["md_points"]))
            bit_tvd = float(_interp(bit_md, md, tvd))
            hz = _horizon_tvds(s, bit_md)
            order = np.argsort(hz)
            hz_sorted = hz[order]
            for k in range(N_HORIZONS - 1):
                if hz_sorted[k] <= bit_tvd <= hz_sorted[k + 1]:
                    counts[k] += 1
    return int(np.argmax(counts))


def build_expert_arrays(expert_dir: Path = EXPERT_DIR,
                        belief_source: str = "point", max_episodes: int | None = None) -> dict:
    states, actions_ct, rewards, belief, ep_ids = [], [], [], [], []
    top_bit_l, base_bit_l, bit_md_l = [], [], []
    ep_start, ep_len = [], []
    eid = 0
    row = 0
    for rnd in ["round1", "round2"]:
        if max_episodes is not None and eid >= max_episodes:
            break
        players = sorted(glob.glob(str(expert_dir / rnd / "json" / "*.json")))
        if not players:
            continue
        target_k = _select_target_pair(players, rnd)
        for path in players:
            if max_episodes is not None and eid >= max_episodes:
                break
            try:
                d, snaps = _load_player(path)
            except Exception:
                continue
            if len(snaps) < 3:
                continue
            md, incl, azim, tvd, vs = _well_arrays(d["final_trajectory"]["well_points"])
            md_max = md.max() if md.size else 1.0
            vs_max = vs.max() if vs.size else 1.0

            bit_md = np.array([float(np.max(s["md_points"])) for s in snaps])
            bit_incl = _interp(bit_md, md, incl)
            bit_azim = _interp(bit_md, md, azim)
            bit_tvd = _interp(bit_md, md, tvd)
            bit_vs = _interp(bit_md, md, vs)

            ep_rows = []
            for i, s in enumerate(snaps):
                bmd = bit_md[i]
                look_md = bmd + np.arange(N_LOOKAHEAD) * LOOKAHEAD_STEP
                hz = np.stack([_horizon_tvds(s, m) for m in look_md])
                hz_sorted = np.sort(hz, axis=1)
                top_tvd = hz_sorted[:, target_k]
                base_tvd = hz_sorted[:, target_k + 1]
                h_local = np.maximum(base_tvd - top_tvd, 1e-6)
                d_top = (bit_tvd[i] - top_tvd) / h_local
                d_base = (base_tvd - bit_tvd[i]) / h_local
                pairs = np.stack([d_top, d_base], axis=1).reshape(-1)

                obs = np.concatenate([
                    [bit_incl[i], bit_azim[i],
                     (bit_tvd[i] - top_tvd[0]) / h_local[0],
                     bmd / max(md_max, 1.0)],
                    pairs,
                ]).astype(np.float32)
                states.append(obs)
                belief.append([d_top[0], d_base[0]])
                top_bit_l.append(float(top_tvd[0]))
                base_bit_l.append(float(base_tvd[0]))
                bit_md_l.append(float(bmd))

                nxt = bit_md[i + 1] if i + 1 < len(snaps) else bmd + LOOKAHEAD_STEP
                seg_md = np.arange(bmd, max(nxt, bmd + 1.0))
                seg_bit = _interp(seg_md, md, tvd)
                seg_vs = _interp(seg_md, md, vs)
                seg_top = np.array([np.sort(_horizon_tvds(s, m))[target_k] for m in seg_md])
                seg_base = np.array([np.sort(_horizon_tvds(s, m))[target_k + 1] for m in seg_md])
                rewards.append(segment_reward(seg_bit, seg_top, seg_base, seg_vs))

                if i + 1 < len(snaps):
                    a = [bit_incl[i + 1] - bit_incl[i], bit_azim[i + 1] - bit_azim[i]]
                else:
                    a = [0.0, 0.0]
                actions_ct.append(a)
                ep_ids.append(eid)
                ep_rows.append(row)
                row += 1

            ep_start.append(ep_rows[0])
            ep_len.append(len(ep_rows))
            eid += 1

    if not states:
        raise FileNotFoundError(f"no expert data in {expert_dir}: download it with "
                                f"`python scripts/download_data.py --offline` (see data/README.md)")
    states = np.stack(states).astype(np.float32)
    actions_ct = np.asarray(actions_ct, np.float32)
    rewards = np.asarray(rewards, np.float32)
    belief = np.asarray(belief, np.float32)
    ep_id = np.asarray(ep_ids, np.int64)
    ep_start = np.asarray(ep_start, np.int64)
    ep_len = np.asarray(ep_len, np.int64)

    top_bit = np.asarray(top_bit_l, np.float32)
    base_bit = np.asarray(base_bit_l, np.float32)
    bit_md_arr = np.asarray(bit_md_l, np.float32)

    rtg = np.zeros_like(rewards)
    for s0, L in zip(ep_start, ep_len):
        seg = rewards[s0:s0 + L]
        rtg[s0:s0 + L] = np.cumsum(seg[::-1])[::-1]

    belief_std = np.zeros_like(belief)
    if belief_source == "pf":
        from .expert_pf import pf_belief_for_player
        for s0, L in zip(ep_start, ep_len):
            sl = slice(int(s0), int(s0) + int(L))
            h = np.maximum(base_bit[sl] - top_bit[sl], 1e-6)
            bit_tvd = top_bit[sl] + belief[sl, 0] * h
            mean, std = pf_belief_for_player(bit_md_arr[sl], bit_tvd,
                                             top_bit[sl], base_bit[sl])
            belief[sl] = mean
            belief_std[sl] = std

    in_res = (belief[:, 0] >= 0.0) & (belief[:, 1] >= 0.0)

    ep_rcr = np.zeros(len(ep_start), np.float32)
    ep_reward = np.zeros(len(ep_start), np.float32)
    ep_offdist = np.zeros(len(ep_start), np.float32)
    for i, (s0, L) in enumerate(zip(ep_start, ep_len)):
        sl = slice(int(s0), int(s0) + int(L))
        ep_rcr[i] = in_res[sl].mean()
        ep_reward[i] = rewards[sl].sum()
        bb = belief[sl]
        inside = (bb[:, 0] >= 0) & (bb[:, 1] >= 0)
        off = np.where(inside, 0.0, np.minimum(np.abs(bb[:, 0]), np.abs(bb[:, 1])))
        ep_offdist[i] = off.mean()

    from .action_space import encode_continuous
    span = np.percentile(np.abs(actions_ct), 99, axis=0) + 1e-6
    actions_norm = np.clip(actions_ct / span, -1, 1)
    actions = encode_continuous(actions_norm, grid=25)

    return {
        "states": states,
        "actions": actions.astype(np.int64),
        "actions_ct_raw": actions_ct,
        "action_span": span.astype(np.float32),
        "rtg": rtg.astype(np.float32),
        "rewards": rewards,
        "belief": belief,
        "belief_std": belief_std,
        "in_res": in_res,
        "ep_id": ep_id,
        "ep_start": ep_start,
        "ep_len": ep_len,
        "ep_rcr": ep_rcr,
        "ep_reward": ep_reward,
        "ep_offdist": ep_offdist,
    }


def prepare_expert(out_path=None, belief_source: str = "point", max_episodes: int | None = None) -> Path:
    out_path = Path(out_path) if out_path else (PROCESSED_DIR / "expert.npz")
    arrays = build_expert_arrays(belief_source=belief_source, max_episodes=max_episodes)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return out_path
