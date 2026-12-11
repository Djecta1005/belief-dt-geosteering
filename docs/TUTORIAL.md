# Tutorial

This tutorial trains a belief-aware Decision Transformer, evaluates it in closed loop against the demonstrator and a
model of the paper, and corrects its belief while it drills. Every command is run from the repository root. The
[user guide](USER_GUIDE.md) describes every option and output.

The numbers below come from one run of this tutorial. Yours will differ somewhat for the model you train; for the
paper's model they are the same on the same type of CPU, and differ slightly on others.

## 0. Install and download

```bash
pip install -e ".[plots]"
python scripts/download_data.py --runs
```

This downloads the simulated wells (`artifacts/processed/sim.npz`), the simulator's files (`data/simulator/`), and the
paper's trained models and results (`artifacts/paper_runs/`, `artifacts/paper_results/`).

## 1. Train a model

Train a Coupled model, the belief-aware variant whose action head reads the predicted belief, for two epochs:

```bash
python scripts/sim/01_train.py --variant coupled --epochs 2 --eval-every 1 --val-wells 20 --name tutorial_coupled --device cuda
```

Use `--device cpu` without a GPU. After each epoch, the model drills 20 validation wells in the simulator, and the
checkpoint with the best validation RCR (reservoir contact ratio: the share of the well inside the layer) is saved:

```
== tutorial_coupled: {'variant': 'coupled', 'seed': 0, 'context': 20, 'heads': 2, 'epochs': 2, ...}
[tutorial_coupled] epoch   1  loss 8.1788  val mse 6.995  val RCR 0.806  best 0.806  (… min)
[tutorial_coupled] epoch   2  loss 7.0511  val mse 6.579  val RCR 0.847  best 0.847  (… min)
```

The run is in `artifacts/runs_sim/tutorial_coupled/`: `best.pt`, `last.pt`, `meta.json` (settings and best validation
RCR) and `history.json` (losses and validation measures per epoch). The paper's models were trained the same way for
200 epochs (80 for the `basedip` variants); `scripts/sim/runs.txt` lists their options.

Other belief variants are chosen with `--variant parallel` or `--variant bottleneck`; `--variant dt` trains a
Decision Transformer without belief.

## 2. Evaluate it

Let the new model, the paper's Coupled model of seed 0 and the demonstrator drill the first 100 test wells:

```bash
python scripts/sim/02_evaluate.py main --runs artifacts/runs_sim/tutorial_coupled artifacts/paper_runs/coupled_K20_h2_s0 --wells 100 --workers 4 --out tutorial_main
```

```
main: 2 runs, 100 test wells, training GR noise 0.009999999776482582
  demonstrator                 {"noise": 0.0099…, "correction": "none", "p": 0.0} RCR 0.866  F 0.070  viol  3.92
  coupled_K20_h2_s0            {"noise": 0.0099…, "correction": "none", "p": 0.0} RCR 0.923  F 0.160  viol  2.41  be_base 1.41 ft
  tutorial_coupled             {"noise": 0.0099…, "correction": "none", "p": 0.0} RCR 0.909  F 0.240  viol  2.90  be_base 2.06 ft
wrote artifacts/results/tutorial_main.csv (300 rows)
```

F is the share of wells drilled entirely inside the layer, `viol` the mean number of decisions after which the bit is
outside it, and `be_base` the mean error of the model's distance to the base. The results file has one row per model and
well; in Python:

```python
import pandas as pd
from geosteering_dt.eval.closed_loop import full_containment

df = pd.read_csv("artifacts/results/tutorial_main.csv")
print(df.groupby("run").agg(rcr=("rcr", "mean"), F=("rcr", full_containment),
                            violations=("violations", "mean"), be_base=("be_base", "mean")).round(3))
```

```
                     rcr     F  violations  be_base
run
coupled_K20_h2_s0  0.923  0.16        2.41    1.405
demonstrator       0.866  0.07        3.92      NaN
tutorial_coupled   0.909  0.24        2.90    2.059
```

After two epochs, the new model already steers better than the demonstrator, but its belief is less accurate than
that of the fully trained model.

## 3. Correct the belief

The belief can be corrected while the model drills: at each decision, with probability p, the belief that the action
head receives is replaced by the true distances (`oracle`) or by the particle filter's estimate (`pf`). This matters
for the Coupled and Strict Bottleneck models, whose actions depend on the belief.

### Over many wells

The `shift` mode evaluates at twice the training noise variance, a shift the models were not trained for, and adds
corrections at p = 0.05, 0.10 and 0.20:

```bash
python scripts/sim/02_evaluate.py shift --runs artifacts/paper_runs/coupled_K20_h2_s0 --wells 100 --workers 4 --out tutorial_shift
```

```python
import pandas as pd

shift = pd.read_csv("artifacts/results/tutorial_shift.csv")
print(shift[shift.run != "demonstrator"].groupby(["correction", "p"]).rcr.mean().round(3))
```

```
correction  p
none        0.00    0.869
oracle      0.05    0.885
            0.10    0.894
            0.20    0.891
pf          0.05    0.873
            0.10    0.871
            0.20    0.885
```

Under the shift, RCR drops from 0.923 to 0.869; correcting a fifth of the decisions recovers part of the loss.

### In one well

`rollout` drills wells with a model and, with `keep=True`, returns the path, the true belief and the model's belief at
every decision. Test well 15 shows what correction does:

```python
import numpy as np
import matplotlib.pyplot as plt

from geosteering_dt.config import PROCESSED_DIR
from geosteering_dt.eval.closed_loop import load_checkpoint, rollout
from geosteering_dt.sim import SimConfig
from geosteering_dt.training.sim_windows import load_sim, splits

arr = load_sim(PROCESSED_DIR / "sim.npz")
well = int(arr["ep_seed"][splits(arr)["test"][15]])
noise = float(arr["gr_noise_rel"]) * np.sqrt(2)

model, norm, ck = load_checkpoint("artifacts/paper_runs/coupled_K20_h2_s0/best.pt")
sim = SimConfig(gr_noise_rel=noise, pf=True)

fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
for ax, (correction, p) in zip(axes, [(None, 0.0), ("pf", 0.2), ("oracle", 0.2)]):
    r = rollout(model, norm, [well], sim, ck["target_return"], correction=correction, p=p, keep=True)[0]
    print(f"{str(correction):6s} p={p:.1f}  RCR {r['rcr']:.3f}  violations {r['violations']:2d}  "
          f"corrected {r['corrected']}  base error {r['be_base']:.2f} ft")
    t, hit = np.arange(len(r["b_true"])), r["corrected_at"]
    ax.plot(t, r["b_true"][:, 1], "k", label="truth")
    ax.plot(t, r["b_pred"][:, 1], label="model's belief")
    ax.plot(t[hit], r["b_true"][hit, 1], "o", ms=4, label="corrected")
    ax.set(title=f"correction: {correction}, p = {p}", xlabel="Decision")
axes[0].set_ylabel("Distance to the base (ft)")
axes[0].legend(fontsize=7)
fig.savefig("artifacts/figures/tutorial_belief.png", dpi=150, bbox_inches="tight")
```

```
None   p=0.0  RCR 0.481  violations 16  corrected 0  base error 12.24 ft
pf     p=0.2  RCR 0.906  violations  3  corrected 8  base error 1.11 ft
oracle p=0.2  RCR 0.917  violations  2  corrected 8  base error 0.58 ft
```

Without correction, the model believes it is still about 10 ft above the base after it has drilled through it, and
the well leaves the layer (a negative distance is below the base). With eight of the 29 decisions corrected, by the
particle filter or by the truth, its belief stays close to the truth and so does the well.

A model can also be trained to expect corrections: `--correction-aware 0.25` gives the action head the true belief at a
quarter of the training positions (with `--belief-vars basedip`, as in the paper's correction-aware runs).

## Next steps

- `scripts/sim/evaluate_all.sh` runs every evaluation of the paper, and `scripts/sim/04_figures.py` draws the figures
  from its results (see the README).
- `scripts/sim/03_evaluate_experts.py` compares models with the players of the Geosteering World Cup 2021
  (`python scripts/download_data.py --experts` first).
- The [user guide](USER_GUIDE.md) lists every option, input and output.
