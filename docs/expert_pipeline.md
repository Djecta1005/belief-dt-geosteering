# Treating the raw Geosteering World Cup expert data

How the raw GWC-2021 player logs are turned into Decision-Transformer-ready arrays
that share the exact schema of the DDRL dataset. Code:
[`expert_dataset.py`](../src/geosteering_dt/data/expert_dataset.py) and, for the
probabilistic belief, [`expert_pf.py`](../src/geosteering_dt/data/expert_pf.py).

A running example traces **Player #003, step 0** (round 1).

---

## 0. What the raw data is

Each player is one JSON with three relevant parts:

| field | meaning |
|-------|---------|
| `final_trajectory.well_points` | the path actually drilled: `(md, incl, azim, tvd, vs)` (114 points for #003) |
| `interpretation_time_lapse` | ~30 snapshots (every ~2 min); each holds the player's interpreted geology: 6 `horizon_depths`, `md_points`, `tvd_shifts` |
| `answer_pair` | ground-truth *ideal trajectory* only — **no** true horizons |

This is interpretations + decisions, **not** RL transitions, so we reconstruct an
episode per player.

---

## 1. One player → one episode, one snapshot → one step

Decision steps = interpretation snapshots, ordered by timestamp. Player #003 → 30 steps.

## 2. Bit position: `bit_md = max(md_points)`

The interpreted horizon's MD points extend to the current bit, so the deepest is the
bit. Well state (incl, azim, tvd, vs) is interpolated from `final_trajectory` there.

```
step 0:  bit_md = max(md_points) = 3700 ft
         bit_tvd = 3571.9   bit_incl = 1.005 rad   bit_vs = 369.4
```

## 3. Geology + target layer

The 6 `horizon_depths` form a stratigraphic stack, slid vertically along MD by the
piecewise `tvd_shifts(md_points)`. `_horizon_tvds()` returns all six boundary TVDs at
any MD. The **reservoir target** is one consecutive horizon pair, chosen per round by
`_select_target_pair()` as the pair that most often brackets the bit across **all**
players in that round (the round shares one baseline model).

```
round 1 target pair (k, k+1) = (2, 3)
horizons @ bit (sorted) = [3559, 3631, 3691, 3708, 3712, 3756]
target layer: top = 3690.8   base = 3707.8   thickness h = 17 ft
```

## 4. Belief target `b* = [d_top, d_base]`

Normalised exactly like the DDRL pair convention, so both datasets mean the same thing:

```
d_top  = (bit_tvd - top) / h        d_base = (base - bit_tvd) / h
```

`d_top + d_base == 1`; the bit is **inside the layer ⟺ both ≥ 0**.

```
step 0:  d_top = -6.997   d_base = 7.997   -> inside = False  (still landing, ~7h above)
step 4:  both become positive            -> inside = True   (well enters reservoir)
```

## 5. Observation vector (56-d)

`[incl, azim, normalised-position-in-layer, md_fraction]` + 26 look-ahead
`(d_top, d_base)` pairs sampled every 30 ft ahead — the same pair structure as the
DDRL state, so the model architecture is unchanged.

## 6. Action `(Δincl, Δazim)`

Steering applied between this decision and the next: `incl[i+1] - incl[i]`,
`azim[i+1] - azim[i]` (azimuth ≈ 0 — the simulator is 2-D). Also encoded to a 625-cell
grid index (99th-percentile-normalised) for the discrete action head.

## 7. Reward & return-to-go — the real simulator shaping

Not invented: [`eval/geosteering_reward.py`](../src/geosteering_dt/eval/geosteering_reward.py)
ports the simulator's `pf_step` reward. Per drilled foot:

```
inside  (top < bit < base):  -|bit - center| / halfspan * 0.5
outside                    :  -2 * |dvs|  +  (-|bit-center|/halfspan + 1) * 0.5
```

with `center = (top+base)/2`, `halfspan = (base-top)/2`. The segment to the next
decision is sampled at 1-ft spacing and summed. RTG = cumulative future reward per
episode. This makes expert reward/RTG comparable to the DDRL data.

## 8. Per-player quality (skill varies a lot)

`ep_rcr` (fraction in reservoir), `ep_reward`, `ep_offdist` are stored per player so
weak demonstrations can be filtered (`--top-frac`, `--min-quality`). In this data
**32% of players keep RCR < 0.25**; ~17% stay in > 75% of the time.

## 9. Belief, two ways (`--expert-belief`)

Steps 1–8 are identical; only the belief differs:

| mode | belief | uncertainty | pair with |
|------|--------|-------------|-----------|
| `point` (no PF) | player's single interpreted `[d_top, d_base]` | `σ = 0` | `--belief-mode point` |
| `pf` (probabilistic) | particle-filter mean over the base boundary | PF spread `σ` | `--belief-mode gaussian` |

The PF (`expert_pf.py`) evolves particles along MD with the simulator's kde dynamics
(`artifacts/processed/kde_dynamics.npz`, extracted once from `distribution.json`) and
reweights them against the player's interpretation, so uncertainty grows where the
player has not interpreted. This realises the ICCS-2026 abstract's "particle-filter
belief updates + Transformer sequence modeling".

---

## Output schema (same as DDRL)

```
states (N, 56)   actions (N,)        actions_ct_raw (N, 2)   rtg (N,)
rewards (N,)     belief (N, 2)       belief_std (N, 2)       in_res (N,)
ep_id (N,)       ep_start (E,)       ep_len (E,)
ep_rcr (E,)      ep_reward (E,)      ep_offdist (E,)
```

Saved as `.npz`; view/export with `scripts/offline/05_export_table.py`.

## Caveats

- Target layer and belief are referenced to the **player's own interpretation**, not
  true horizons (the JSON has only the ideal trajectory). A confidently-wrong player
  can look "in zone". With the true round model this becomes ground-truth-referenced
  (swap `_horizon_tvds`/target selection).
- Target-pair selection is a **bracketing heuristic**; hardcode the real reservoir
  horizon indices if known.
- No per-step numeric GR channel exists in this dataset, so the 56-d state is
  directional + interpreted-geometry only (no raw-log lead scalars like DDRL).
