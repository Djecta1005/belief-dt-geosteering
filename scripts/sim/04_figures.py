import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import _bootstrap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from geosteering_dt.config import ARTIFACTS, PROCESSED_DIR

COLOR = {"dt": "#2a78d6", "parallel": "#eb6834", "coupled": "#1baf7a", "bottleneck": "#eda100"}
NAME = {"dt": "Decision Transformer", "parallel": "Parallel", "coupled": "Coupled", "bottleneck": "Strict Bottleneck"}
K_LOSS = {1: "#d55e00", 5: "#0072b2", 10: "#009e73", 20: "#cc79a7", 29: "#000000"}
K_PATH = {1: "#2e9e44", 10: "#f29f05", 20: "#8e2c90"}
CONTEXT = ("#0072b2", "#d55e00", "#009e73")
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
WIDTH = 6.3
HARD_THROW_FT = 7.5
TAG = re.compile(r"^[a-z]+_K\d+_h\d+(.*)_s\d+$")

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "lines.solid_joinstyle": "round", "lines.solid_capstyle": "round",
    "lines.dash_joinstyle": "round", "lines.dash_capstyle": "round",
})


class Paths:
    def __init__(self, args):
        self.runs = Path(args.runs)
        self.results = Path(args.results)
        self.npz = Path(args.npz)
        self.out = Path(args.out)


def group(df: pd.DataFrame) -> list[str]:
    return [v + (TAG.match(r).group(1) if TAG.match(r) else "") for r, v in zip(df.run.astype(str), df.variant)]


def histories(p: Paths, pattern: str) -> pd.DataFrame:
    rows = []
    for run in sorted(p.runs.glob(pattern)):
        if (run / "history.json").exists() and (run / "meta.json").exists():
            meta = json.loads((run / "meta.json").read_text())
            rows += [meta | h for h in json.loads((run / "history.json").read_text())]
    return pd.DataFrame(rows)


def save(p: Paths, fig, name: str) -> None:
    p.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(p.out / f"{name}.pdf")
    fig.savefig(p.out / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {p.out / name}.pdf")


def skip(name: str, why: str) -> None:
    print(f"skipped {name}: {why}")


def band(ax, df: pd.DataFrame, x: str, y: str, color: str, ls: str = "-") -> pd.Series:
    g = df.dropna(subset=[y]).groupby(x)[y]
    m, s = g.mean(), g.std(ddof=1).fillna(0)
    ax.plot(m.index, m.values, color=color, ls=ls, lw=1.2)
    ax.fill_between(m.index, (m - s).values, (m + s).values, color=color, alpha=0.18, lw=0)
    return m


def context_loss(p: Paths) -> None:
    h = histories(p, "dt_K*_h2_s*")
    if h.empty or h.context.nunique() < 2:
        return skip("context_loss", "needs Decision Transformer runs with several context lengths")
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for k in sorted(h.context.unique()):
        m = h[h.context == k].groupby("epoch")["train/action"].mean()
        ax.plot(m.index, m.values, color=K_LOSS.get(int(k), INK2), lw=1.6 if k == 10 else 1.0, label=f"K = {int(k)}")
    ax.set(xlabel="Epoch", ylabel="Training loss (ft²)", title="Training loss")
    ax.legend(ncol=2, loc="upper right", fontsize=7.5)
    save(p, fig, "context_loss")


def test_geology(seeds) -> pd.DataFrame:
    from geosteering_dt.sim import GeosteeringSim, SimConfig
    sim, rows = GeosteeringSim(SimConfig(pf=False)), []
    for w in sorted(set(int(s) for s in seeds)):
        sim.reset(w)
        d = np.diff(sim.boundary)[1:]
        idx = np.flatnonzero(np.abs(d) > 0.1)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []
        rows.append({"well": w, "max_throw_ft": float(max((abs(d[r].sum()) for r in runs), default=0.0))})
    return pd.DataFrame(rows)


def context_rcr(p: Paths) -> None:
    if not (p.results / "context.csv").exists():
        return skip("context_rcr", "needs artifacts/results/context.csv (evaluate_all.sh context)")
    cx = pd.read_csv(p.results / "context.csv")
    cx = cx[(cx.variant == "dt") & (cx.heads == 2)].assign(rcr_pct=lambda d: d.rcr * 100,
                                                            full=lambda d: (d.rcr >= 1 - 1e-9) * 100.0)
    geo = test_geology(cx.well.unique())
    hard = set(geo[geo.max_throw_ft > HARD_THROW_FT].well)
    panels = [("(a) RCR, all test wells", cx, "rcr_pct", (50, 100), "{:.1f}%"),
              ("(b) RCR, hard wells", cx[cx.well.isin(hard)], "rcr_pct", (50, 100), "{:.1f}%"),
              ("(c) Wells fully in the layer", cx, "full", (0, 25), "{:.0f}%")]
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 7.0), gridspec_kw={"hspace": 0.55})
    for ax, (title, d, col, ylim, fmt), color in zip(axes, panels, CONTEXT):
        per_seed = d.groupby(["context", "seed"])[col].mean().groupby("context").mean()
        ks = [int(k) for k in per_seed.index]
        ax.plot(ks, per_seed.values, "-o", color=color, ms=4, lw=1.4)
        for k, v in zip(ks, per_seed.values):
            ax.annotate(fmt.format(v), (k, v), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5,
                        color=color)
        ax.set(ylim=ylim, xticks=ks, xlim=(min(ks) - 1, max(ks) + 1))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9, color=INK)
    axes[-1].set_xlabel("Context length, K")
    save(p, fig, "context_rcr")


def rollouts(p: Paths, run: str, seeds, noise: float, **kw):
    from geosteering_dt.eval.closed_loop import load_checkpoint, rollout
    from geosteering_dt.sim import SimConfig
    model, norm, ck = load_checkpoint(p.runs / run / "best.pt")
    return rollout(model, norm, seeds, SimConfig(gr_noise_rel=noise, pf=False), ck["target_return"], keep=True, **kw)


def trajectory_panel(ax, x, top, base, paths: dict, title: str, pad: float) -> None:
    from scipy.ndimage import gaussian_filter1d
    for k, z in paths.items():
        z = gaussian_filter1d(np.asarray(z, float), 40, mode="nearest")
        ax.plot(x, z, ls="--" if k == 1 else "-", color=K_PATH[k], lw=0.8, label=f"DT K = {k}", zorder=3)
    ax.plot(x, top, color=INK, lw=0.8, label="True top")
    ax.plot(x, base, color=INK, lw=0.6, label="True base")
    lo = min(min(np.min(z) for z in paths.values()), np.min(top))
    hi = max(max(np.max(z) for z in paths.values()), np.max(base))
    ax.set_ylim(hi + pad, lo - pad)
    ax.set_xlim(x[0], x[-1])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(INK)
    ax.grid(True, color="#b5b5b5", lw=0.5)
    ax.tick_params(colors=INK, labelcolor=INK, labelsize=7.5)
    ax.set_title(title, fontweight="bold", fontsize=7.8, color=INK)


def rcr_note(rolls: dict) -> str:
    return "RCR " + " / ".join(f"{r['rcr']:.2f}" for r in rolls.values())


def trajectories(p: Paths) -> None:
    runs = {k: f"dt_K{k}_h2_s0" for k in (1, 10, 20)}
    if not all((p.runs / r / "best.pt").exists() for r in runs.values()) or not p.npz.exists():
        return skip("trajectories", "needs the runs dt_K1_h2_s0, dt_K10_h2_s0, dt_K20_h2_s0 and the dataset")
    from geosteering_dt.training.sim_windows import load_sim, splits
    arr = load_sim(p.npz)
    noise = float(arr["gr_noise_rel"])
    wells = [int(arr["ep_seed"][e]) for e in splits(arr)["test"]][:6]
    try:
        from geosteering_dt.eval.experts import Analog, load_round1
        vs_a, sh_a, _ = load_round1()
    except (FileNotFoundError, OSError):
        vs_a = None
    fig = plt.figure(figsize=(WIDTH, 7.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.25, 1, 1, 1], hspace=0.62, wspace=0.24)
    if vs_a is not None:
        an = Analog(vs_a, sh_a)
        rolls = {k: rollouts(p, run, [50_000], noise, setups=[{"boundary": an.boundary()}])[0]
                 for k, run in runs.items()}
        vs = an.vs_of(np.arange(len(an.boundary())))
        ax = fig.add_subplot(gs[0, :])
        trajectory_panel(ax, vs, an.top_m(vs), an.base_m(vs),
                         {k: np.asarray(r["bitdepth"]) / an.sz + an.ref for k, r in rolls.items()},
                         f"(a) GWC 2021, round-1 well ({rcr_note(rolls)})", pad=12)
        ax.set_xlabel("VS (m)", fontweight="bold", color=INK, fontsize=8)
        ax.set_ylabel("TVD (m)", fontweight="bold", color=INK, fontsize=8)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=5, frameon=True, edgecolor=AXIS, fontsize=7.5)
    else:
        print("trajectories: panel (a) left out; it needs the expert data (download_data.py --experts)")
    for i, w in enumerate(wells):
        ax = fig.add_subplot(gs[1 + i // 2, i % 2])
        rolls = {k: rollouts(p, run, [w], noise)[0] for k, run in runs.items()}
        base = np.asarray(rolls[1]["boundary"])
        trajectory_panel(ax, np.arange(len(base)), base - 15, base,
                         {k: np.asarray(r["bitdepth"]) for k, r in rolls.items()},
                         f"({'bcdefg'[i]}) Test well {i + 1} ({rcr_note(rolls)})", pad=15)
        if i >= len(wells) - 2:
            ax.set_xlabel("Horizontal distance (ft)", fontweight="bold", color=INK, fontsize=8)
        if i % 2 == 0:
            ax.set_ylabel("TVD (ft)", fontweight="bold", color=INK, fontsize=8)
    save(p, fig, "trajectories")


def belief_error(p: Paths) -> None:
    if not (p.results / "main.csv").exists():
        return skip("belief_error", "needs artifacts/results/main.csv (evaluate_all.sh main)")
    main = pd.read_csv(p.results / "main.csv").assign(grp=group)
    off = pd.read_csv(p.results / "offline.csv").assign(grp=group) if (p.results / "offline.csv").exists() else None
    models = [("parallel", "Parallel", COLOR["parallel"], None), ("coupled", "Coupled", COLOR["coupled"], None),
              ("bottleneck", "Strict\nBottleneck", COLOR["bottleneck"], None),
              ("coupled_bpf", "Coupled\n(PF belief)", COLOR["coupled"], "////")]
    models = [m for m in models if (main.grp == m[0]).any()]
    if not models:
        return skip("belief_error", "main.csv has no belief model")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), gridspec_kw={"wspace": 0.22})
    panels = [(axes[0], "(a) Error of the distance to the base", "Mean absolute error (ft)"),
              (axes[1], "(b) Consistency with the 15-ft thickness", "SD of predicted top + base (ft)")]
    for j, (ax, title, ylabel) in enumerate(panels):
        for i, (g, label, color, hatch) in enumerate(models):
            if j == 0:
                vals = main[main.grp == g].groupby("seed").be_base.mean()
            else:
                vals = off[off.grp == g].groupby("seed").sum_sd.mean() if off is not None else pd.Series(dtype=float)
            if not len(vals):
                continue
            sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
            ax.bar(i, vals.mean(), 0.62, color="white" if hatch else color, edgecolor=color, hatch=hatch, lw=0.7,
                   zorder=2)
            ax.errorbar(i, vals.mean(), yerr=sd, fmt="none", ecolor=INK2, elinewidth=0.7, capsize=3, zorder=3)
            ax.annotate(f"{vals.mean():.2f}", (i, vals.mean() + sd), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK)
        if j == 0 and p.npz.exists():
            from geosteering_dt.training.sim_windows import load_sim
            d = load_sim(p.npz)
            pf = float(np.abs(d["pf_mean"][:, 1] - d["belief"][:, 1]).mean())
            ax.axhline(pf, color=INK, ls="--", lw=0.8, zorder=4)
            ax.annotate(f"{pf:.2f}", (-0.5, pf), xytext=(0, 2), textcoords="offset points", ha="left", va="bottom",
                        fontsize=6.8, color=INK)
            ax.set_ylim(0, 3.2)
        ax.set_xticks(range(len(models)), [m[1] for m in models], fontsize=7)
        ax.set(ylabel=ylabel, xlim=(-0.6, len(models) - 0.4))
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", visible=False)
    handles = [Patch(facecolor="white" if hatch else color, edgecolor=color, hatch=hatch, lw=0.7,
                     label=label.replace("\n", " ")) for _, label, color, hatch in models]
    handles.append(Line2D([], [], color=INK, ls="--", lw=0.8, label="particle filter (demonstrator's paths)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=7.5,
               handlelength=1.6, columnspacing=1.2, frameon=False)
    save(p, fig, "belief_error")


def correction(p: Paths) -> None:
    if not (p.results / "shift.csv").exists():
        return skip("correction", "needs artifacts/results/shift.csv (evaluate_all.sh shift)")
    sh = pd.read_csv(p.results / "shift.csv").assign(grp=group)
    runs = sh.groupby(["grp", "variant", "seed", "correction", "p"], dropna=False).rcr.mean().reset_index()
    panels = [v for v in ("coupled", "bottleneck") if (runs.grp == v).any()]
    if not panels:
        return skip("correction", "shift.csv has no Coupled or Strict Bottleneck run")
    dt = runs[runs.grp == "dt"].rcr.mean()
    demo = runs[runs.variant == "demonstrator"].rcr.mean()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, v in zip(axes, panels):
        base = runs[(runs.grp == v) & (runs.correction == "none")].assign(p=0.0)
        for corr, ls, label in (("oracle", "-", "oracle"), ("pf", "--", "PF")):
            d = pd.concat([base, runs[(runs.grp == v) & (runs.correction == corr)]])
            m = band(ax, d, "p", "rcr", COLOR[v], ls=ls)
            ax.annotate(label, (m.index[-1], m.values[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=INK2)
        if dt == dt:
            ax.axhline(dt, color=COLOR["dt"], ls=":", lw=1.0)
        if demo == demo:
            ax.axhline(demo, color=INK, ls="--", lw=0.9)
        ax.set(title=NAME[v], xlabel="Belief-correction rate $p$", xticks=[0, 0.05, 0.10, 0.20],
               xticklabels=["0.00", "0.05", "0.10", "0.20"], xlim=(-0.01, 0.245))
    axes[0].set_ylabel("RCR, shifted test set (2× GR noise variance)")
    c = COLOR[panels[0]]
    handles = [Line2D([], [], color=c, ls="-", lw=1.2, label="true belief (oracle)"),
               Line2D([], [], color=c, ls="--", lw=1.2, label="particle filter"),
               Line2D([], [], color=COLOR["dt"], ls=":", lw=1.0, label="Decision Transformer (no belief)"),
               Line2D([], [], color=INK, ls="--", lw=0.9, label="DRL+PF demonstrator")]
    axes[0].legend(handles=handles, loc="lower left", fontsize=7.5)
    save(p, fig, "correction")


def experts(p: Paths) -> None:
    if not (p.results / "experts_steer.csv").exists() or not (p.results / "experts_belief.csv").exists():
        return skip("experts", "needs artifacts/results/experts_*.csv (evaluate_all.sh experts)")
    from scipy import stats
    st, be = pd.read_csv(p.results / "experts_steer.csv"), pd.read_csv(p.results / "experts_belief.csv")
    pl = st[st.group == "player"].set_index("player").rcr
    m = st[st.group == "parallel"].groupby("player").rcr.mean().reindex(pl.index)
    pb = be[be.source == "player"].set_index("player").err_m
    mb = be[be.group == "parallel"].groupby("player").err_m.mean().reindex(pb.index)
    if m.isna().all() or mb.isna().all():
        return skip("experts", "the expert results have no Parallel run")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"wspace": 0.32})
    top = pl.quantile(0.75)
    a.axvspan(top, 1.0, color="#f0efec", lw=0)
    a.plot([0, 1], [0, 1], color=AXIS, lw=0.9)
    a.scatter(pl, m, s=12, color=COLOR["parallel"], edgecolor="white", lw=0.5, zorder=3)
    a.text(0.02, 0.97, f"model better on {(m > pl).mean() * 100:.0f}% of starts", transform=a.transAxes, va="top",
           fontsize=7.5, color=INK2)
    a.text(top + 0.01, 0.03, "top-quartile\nplayers", fontsize=7, color=INK2)
    a.set(xlim=(0, 1), ylim=(0, 1), xlabel="Player's RCR (VS 1000-3146 m)", ylabel="Parallel model's RCR, same start",
          title="(a) Steering")
    lim = (1, max(pb.max(), mb.max()) * 1.2)
    b.plot(lim, lim, color=AXIS, lw=0.9)
    b.scatter(pb, mb, s=12, color=COLOR["parallel"], edgecolor="white", lw=0.5, zorder=3)
    b.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Player's error in interpreting the base (m)",
          ylabel="Model's belief error (m)", title="(b) Where is the base?")
    ok = pb.notna() & mb.notna()
    b.text(0.03, 0.97, f"Spearman $\\rho$ = {stats.spearmanr(pb[ok], mb[ok]).statistic:.2f}", transform=b.transAxes,
           va="top", fontsize=7.5, color=INK2)
    for ax in (a, b):
        ax.title.set_fontsize(8.5)
    save(p, fig, "experts")


def remedies(p: Paths) -> None:
    if not (p.results / "shift.csv").exists():
        return skip("remedies", "needs artifacts/results/shift.csv (evaluate_all.sh shift)")
    sh = pd.read_csv(p.results / "shift.csv").assign(grp=group)
    if not (sh.grp == "coupled_bd").any():
        return skip("remedies", "needs the [d_base, dip] runs of Appendix E")
    versions = [("", "$[d^{top}, d^{base}]$"), ("_bd", "$[d^{base}$, dip$]$"),
                ("_bd_ca25", "$[d^{base}$, dip$]$\ncorrection-aware")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, v in zip(axes, ("coupled", "bottleneck")):
        for i, (suffix, _) in enumerate(versions):
            g = sh[sh.grp == v + suffix]
            for j, (c, hatch) in enumerate((("oracle", None), ("pf", "////"))):
                gains = []
                for _, run in g.groupby("run"):
                    before = run[run.correction == "none"].set_index("well").rcr
                    after = run[(run.correction == c) & np.isclose(run.p, 0.2)].set_index("well").rcr
                    gains.append((after - before).mean())
                if not gains:
                    continue
                x = i + (j - 0.5) * 0.36
                ax.bar(x, np.mean(gains), 0.32, color="white" if hatch else COLOR[v], edgecolor=COLOR[v], hatch=hatch,
                       lw=0.7, label=("true belief (oracle)" if c == "oracle" else "particle filter") if i == 0 else None)
                ax.errorbar(x, np.mean(gains), yerr=np.std(gains, ddof=1) if len(gains) > 1 else 0, color=INK2,
                            lw=0.7, capsize=2)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xticks(range(3), [lab for _, lab in versions], fontsize=7.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(NAME[v], fontsize=8.5)
    axes[0].set_ylabel("RCR gain of correction, $p$ = 0.2")
    axes[0].legend(loc="upper left", fontsize=7)
    save(p, fig, "remedies")


FIGURES = {"context_loss": context_loss, "trajectories": trajectories, "context_rcr": context_rcr,
           "belief_error": belief_error, "correction": correction, "experts": experts, "remedies": remedies}


def main():
    ap = argparse.ArgumentParser(description="Draw the paper's figures from the training runs and the evaluation "
                                             "results; a figure whose inputs are missing is skipped.")
    ap.add_argument("figures", nargs="*", help=f"the figures to draw (default: all): {', '.join(FIGURES)}")
    ap.add_argument("--runs", default=str(ARTIFACTS / "runs_sim"), help="the training runs")
    ap.add_argument("--results", default=str(ARTIFACTS / "results"), help="the evaluation CSVs")
    ap.add_argument("--npz", default=str(PROCESSED_DIR / "sim.npz"), help="the dataset")
    ap.add_argument("--out", default=str(ARTIFACTS / "figures"), help="where the figures are written")
    args = ap.parse_args()
    unknown = [f for f in args.figures if f not in FIGURES]
    if unknown:
        ap.error(f"unknown figures {unknown}; choose from {', '.join(FIGURES)}")
    import torch
    torch.set_num_threads(1)
    p = Paths(args)
    for name in args.figures or FIGURES:
        FIGURES[name](p)


if __name__ == "__main__":
    main()
