"""Convert the Geosteering World Cup 2021 expert dataset into DT-ready arrays.

The expert data is interpretations + decisions, not raw RL transitions, so we
reconstruct a Decision-Transformer episode per player:

  decision steps  = interpretation snapshots (sorted by timestamp)
  bit position    = max(md_points) of the snapshot (drilling progress)
  well state      = inclination/azimuth/TVD/VS interpolated from the drilled
                    final trajectory at the bit MD
  geology model   = 6 stratigraphic horizons (horizon_depths) shifted vertically
                    along MD by the piecewise-linear tvd_shifts(md_points); the
                    reservoir target layer is the consecutive horizon pair that
                    most often brackets the bit (selected per round, shared by all
                    players, matching the single baseline model of the round)
  observation     = [incl, azim, tvd_rel, md_frac] + 26 lookahead (d_top,d_base)
  belief b*       = [d_top, d_base] at the bit (nearest lookahead pair)
  action          = (d_incl, d_azim) applied between this decision and the next
  reward          = -(depth outside the target layer); 0 when inside
  return-to-go    = sum of future rewards

The emitted ``.npz`` uses the SAME keys as the DDRL prep so the rest of the
pipeline (sequence dataset, models, trainer, metrics) is reused unchanged.
"""
from __future__ import annotations

from pathlib import Path
import glob
import json
import numpy as np

from ..config import EXPERT_DIR, PROCESSED_DIR
from ..eval.geosteering_reward import segment_reward, contact_ratio

N_LOOKAHEAD = 26
LOOKAHEAD_STEP = 30.0          # MD increment per lookahead sample (ft)
N_HORIZONS = 6
EXPERT_STATE_DIM = 4 + 2 * N_LOOKAHEAD   # 56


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
    """TVD of the N_HORIZONS horizons at measured depth `md` for one interpretation.

    horizon_depths occasionally has fewer than N_HORIZONS entries; we edge-pad to
    a fixed length so downstream indexing of the target pair is always valid.
    """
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
    return hz + shift            # (N_HORIZONS,)


def _load_player(path):
    d = json.load(open(path))
    snaps = sorted(d["interpretation_time_lapse"], key=lambda s: s["timestamp"])
    snaps = [s for s in snaps if s.get("md_points")]
    return d, snaps


def _select_target_pair(players, round_dir):
    """Pick the consecutive horizon pair (k,k+1) that most often brackets the bit."""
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
            hz = _horizon_tvds(s, bit_md)            # ascending? sort to be safe
            order = np.argsort(hz)
            hz_sorted = hz[order]
            for k in range(N_HORIZONS - 1):
                if hz_sorted[k] <= bit_tvd <= hz_sorted[k + 1]:
                    counts[k] += 1
    return int(np.argmax(counts))


def build_expert_arrays(expert_dir: Path = EXPERT_DIR,
                        belief_source: str = "point") -> dict:
    """belief_source: 'point' (single interpretation, no PF, sigma=0) or
    'pf' (probabilistic belief from a particle filter -> mean + sigma)."""
    states, actions_ct, rewards, belief, ep_ids = [], [], [], [], []
    top_bit_l, base_bit_l, bit_md_l = [], [], []
    ep_start, ep_len = [], []
    eid = 0
    row = 0
    for rnd in ["round1", "round2"]:
        players = sorted(glob.glob(str(expert_dir / rnd / "json" / "*.json")))
        if not players:
            continue
        target_k = _select_target_pair(players, rnd)
        for path in players:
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
                hz = np.stack([_horizon_tvds(s, m) for m in look_md])   # (L,6)
                hz_sorted = np.sort(hz, axis=1)
                top_tvd = hz_sorted[:, target_k]
                base_tvd = hz_sorted[:, target_k + 1]
                # normalise like the DDRL pair convention: both >=0 == inside.
                # d_top = depth below top / thickness, d_base = depth above base / thickness.
                h_local = np.maximum(base_tvd - top_tvd, 1e-6)
                d_top = (bit_tvd[i] - top_tvd) / h_local
                d_base = (base_tvd - bit_tvd[i]) / h_local
                pairs = np.stack([d_top, d_base], axis=1).reshape(-1)   # (2L,)

                obs = np.concatenate([
                    [bit_incl[i], bit_azim[i],
                     (bit_tvd[i] - top_tvd[0]) / h_local[0],  # normalised pos in layer
                     bmd / max(md_max, 1.0)],
                    pairs,
                ]).astype(np.float32)
                states.append(obs)
                belief.append([d_top[0], d_base[0]])
                top_bit_l.append(float(top_tvd[0]))
                base_bit_l.append(float(base_tvd[0]))
                bit_md_l.append(float(bmd))

                # reward: simulator shaping over the segment to the next decision
                nxt = bit_md[i + 1] if i + 1 < len(snaps) else bmd + LOOKAHEAD_STEP
                seg_md = np.arange(bmd, max(nxt, bmd + 1.0))
                seg_bit = _interp(seg_md, md, tvd)
                seg_vs = _interp(seg_md, md, vs)
                seg_top = np.array([np.sort(_horizon_tvds(s, m))[target_k] for m in seg_md])
                seg_base = np.array([np.sort(_horizon_tvds(s, m))[target_k + 1] for m in seg_md])
                rewards.append(segment_reward(seg_bit, seg_top, seg_base, seg_vs))

                # action between this and next decision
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

    # recompute rtg cleanly per episode
    rtg = np.zeros_like(rewards)
    for s0, L in zip(ep_start, ep_len):
        seg = rewards[s0:s0 + L]
        rtg[s0:s0 + L] = np.cumsum(seg[::-1])[::-1]

    # belief uncertainty: 0 for the point builder; PF spread for the proba builder
    belief_std = np.zeros_like(belief)
    if belief_source == "pf":
        from .expert_pf import pf_belief_for_player
        # need per-step bit TVD; recover from belief: bit_tvd = top + d_top*h
        for s0, L in zip(ep_start, ep_len):
            sl = slice(int(s0), int(s0) + int(L))
            h = np.maximum(base_bit[sl] - top_bit[sl], 1e-6)
            bit_tvd = top_bit[sl] + belief[sl, 0] * h
            mean, std = pf_belief_for_player(bit_md_arr[sl], bit_tvd,
                                             top_bit[sl], base_bit[sl])
            belief[sl] = mean
            belief_std[sl] = std

    in_res = (belief[:, 0] >= 0.0) & (belief[:, 1] >= 0.0)  # both >=0 == inside

    # ---- per-player quality scores ----------------------------------------
    # GWC-2021 had 349 participants of very mixed skill; ~a third barely reach the
    # target. We score every player so low-quality demonstrations can be filtered
    # or down-weighted for imitation, and so return-conditioning has a meaningful
    # quality signal. Scores are stored per episode (not used to drop data here).
    ep_rcr = np.zeros(len(ep_start), np.float32)        # frac of steps in reservoir
    ep_reward = np.zeros(len(ep_start), np.float32)     # total reward (<=0)
    ep_offdist = np.zeros(len(ep_start), np.float32)    # mean off-target depth (ft)
    for i, (s0, L) in enumerate(zip(ep_start, ep_len)):
        sl = slice(int(s0), int(s0) + int(L))
        ep_rcr[i] = in_res[sl].mean()
        ep_reward[i] = rewards[sl].sum()
        bb = belief[sl]
        inside = (bb[:, 0] >= 0) & (bb[:, 1] >= 0)
        off = np.where(inside, 0.0, np.minimum(np.abs(bb[:, 0]), np.abs(bb[:, 1])))
        ep_offdist[i] = off.mean()

    # discrete action index (nearest grid cell) for compatibility / CE head
    from .action_space import encode_continuous
    # scale continuous actions into [-1,1] using robust span before encoding
    span = np.percentile(np.abs(actions_ct), 99, axis=0) + 1e-6
    actions_norm = np.clip(actions_ct / span, -1, 1)
    actions = encode_continuous(actions_norm, grid=25)

    return {
        "states": states,
        "actions": actions.astype(np.int64),
        "actions_ct_raw": actions_ct,          # physical (d_incl, d_azim)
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


def prepare_expert(out_path=None, belief_source: str = "point") -> Path:
    out_path = Path(out_path) if out_path else (PROCESSED_DIR / "expert.npz")
    arrays = build_expert_arrays(belief_source=belief_source)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return out_path
