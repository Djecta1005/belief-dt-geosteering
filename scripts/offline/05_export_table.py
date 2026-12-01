"""View / export a processed .npz as a flat table (CSV or Parquet).

The scalar per-step fields become columns; the high-dim state vector is expanded
into state_000.. columns (use --no-state to omit it).

Examples:
    python scripts/offline/05_export_table.py artifacts/processed/expert_pf.npz --head 20
    python scripts/offline/05_export_table.py artifacts/processed/expert_pf.npz --csv out.csv
"""
import argparse
import numpy as np
import pandas as pd
import _bootstrap  # noqa: F401


def to_frame(npz_path, with_state=True):
    d = np.load(npz_path, allow_pickle=True)
    n = len(d["states"])
    step = np.zeros(n, int)
    for s0, L in zip(d["ep_start"], d["ep_len"]):
        step[int(s0):int(s0) + int(L)] = np.arange(int(L))
    cols = {"episode": d["ep_id"], "step": step}
    if "actions" in d.files:
        cols["action_idx"] = d["actions"]
    if "actions_ct_raw" in d.files:
        cols["d_incl"] = d["actions_ct_raw"][:, 0]
        cols["d_azim"] = d["actions_ct_raw"][:, 1]
    cols["reward"] = d["rewards"]
    cols["rtg"] = d["rtg"]
    cols["belief_d_top"] = d["belief"][:, 0]
    cols["belief_d_base"] = d["belief"][:, 1]
    if "belief_std" in d.files:
        cols["sigma_top"] = d["belief_std"][:, 0]
        cols["sigma_base"] = d["belief_std"][:, 1]
    cols["in_res"] = d["in_res"].astype(int)
    df = pd.DataFrame(cols)
    if with_state:
        S = d["states"]
        sdf = pd.DataFrame(S, columns=[f"state_{i:03d}" for i in range(S.shape[1])])
        df = pd.concat([df, sdf], axis=1)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--head", type=int, default=10)
    ap.add_argument("--no-state", action="store_true")
    args = ap.parse_args()

    df = to_frame(args.npz, with_state=not args.no_state)
    print(f"{args.npz}: {len(df)} rows x {df.shape[1]} cols")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(df.head(args.head).to_string(index=False))
    if args.csv:
        df.to_csv(args.csv, index=False); print(f"wrote {args.csv}")
    if args.parquet:
        df.to_parquet(args.parquet, index=False); print(f"wrote {args.parquet}")


if __name__ == "__main__":
    main()
