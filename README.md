# Belief-Aware Decision Transformers for Geosteering: Sequence Modeling under Geological Uncertainty and Offline-to-Online Adaptation

Hibat Errahmen Djecta<sup>1,2</sup>, Sergey Alyaev<sup>1</sup>, Kristian Fossum<sup>1</sup>,
Reidar B. Bratvold<sup>2</sup>, Dan Sui<sup>2</sup>

<sup>1</sup> NORCE Norwegian Research Centre AS, Bergen, Norway<br>
<sup>2</sup> University of Stavanger, Stavanger, Norway

The code of the paper above. Decision Transformers learn to geosteer offline, from wells drilled by a
reinforcement-learning agent with a particle filter, and can carry an explicit **belief**: the predicted distances
from the bit to the top and the base of the reservoir layer. Every model is evaluated **in closed loop**: it drills
unseen wells itself in a 2-D geosteering simulator, and its reservoir contact ratio (RCR) counts the footage it
actually keeps inside the layer.

The repository contains:

- a vectorised port of the 2-D geosteering simulator and its DRL + particle-filter agent (the *demonstrator*),
  verified against the original code;
- the Decision Transformer and its four belief variants;
- the scripts that generate the dataset, train the models and evaluate them, including a comparison with the human
  experts of the Geosteering World Cup 2021.

> **Data.** The data are not included in this repository:
>
> - **DT data** (the simulator files and the offline DDRL dataset):
>   [Hugging Face, `hibatdjecta/geosteering-dt-data`](https://huggingface.co/datasets/hibatdjecta/geosteering-dt-data),
>   available on request
> - **Expert data** (Geosteering World Cup 2021):
>   [Zenodo, doi:10.5281/zenodo.15190744](https://doi.org/10.5281/zenodo.15190744)
>
> See [`data/README.md`](data/README.md) for the files and where to put them.

## Contents

- [Installation](#installation)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [The full workflow](#the-full-workflow)
- [Models](#models)
- [The simulator](#the-simulator)
- [The offline pipeline](#the-offline-pipeline)
- [Tests](#tests)
- [Settings](#settings)
- [Publications](#publications)
- [License](#license)

## Installation

Python 3.10 or newer (the results were produced with Python 3.12). A GPU is recommended for training; evaluation
runs on CPU cores.

```bash
git clone <this repository>
cd belief-dt-geosteering
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[wandb,test]"
```

`pip install -e .` installs only what the code needs (numpy, pandas, scipy, PyTorch). The extras add
[Weights & Biases](https://wandb.ai) for training curves and pytest for the tests. To reproduce the exact
environment of the results instead, use `pip install -r requirements.txt && pip install -e . --no-deps`.

For a PyTorch build that matches your CUDA version, install PyTorch first, following
[pytorch.org](https://pytorch.org/get-started/locally/), then the package.

Then place the data under `data/` (see [`data/README.md`](data/README.md)).

## Repository layout

```
belief-dt-geosteering/
├── src/geosteering_dt/          # the Python package
│   ├── sim/                     #   the 2-D geosteering simulator and the DRL + particle-filter demonstrator
│   ├── models/                  #   the causal transformer, the belief Decision Transformer, the Trajectory Transformer
│   ├── training/                #   losses, training windows on the GPU, the offline trainer
│   ├── eval/                    #   closed-loop evaluation, belief correction, the expert comparison
│   ├── data/                    #   datasets: the simulator dataset and the offline DDRL/expert datasets
│   ├── belief_vars.py           #   which belief the model predicts ([d_top, d_base] or [d_base, dip])
│   └── config.py                #   paths and model/training settings
├── scripts/
│   ├── sim/                     # the closed-loop pipeline (the results)
│   │   ├── 01_build_dataset.py  #   run the demonstrator in the simulator -> artifacts/processed/sim.npz
│   │   ├── 02_train.py          #   train one model, selected by closed-loop RCR on validation wells
│   │   ├── 03_evaluate.py       #   closed-loop and offline evaluation on the test wells
│   │   ├── 04_evaluate_experts.py  # comparison with the Geosteering World Cup 2021 players
│   │   ├── runs.txt             #   every training run of the study, one per line
│   │   ├── train_queue.sh       #   run runs.txt, several runs at a time per GPU
│   │   └── evaluate_all.sh      #   every evaluation, one CSV per mode
│   └── offline/                 # the earlier offline pipeline on the original DDRL dataset
├── tests/                       # the simulator port against the original simulator
├── docs/                        # how the expert data become DT-ready arrays (offline pipeline)
├── data/                        # the data (not tracked; see data/README.md)
└── artifacts/                   # everything the scripts write (not tracked)
```

Run every script from the repository root.

## Quick start

A complete run at a tiny size, a few minutes on a CPU, to check the installation and the data:

```bash
# 1. 30 wells drilled by the demonstrator (2,000 particles instead of 10,000 for speed)
python scripts/sim/01_build_dataset.py --episodes 30 --particles 2000 --workers 4 \
    --out artifacts/processed/sim_small.npz

# 2. train a Coupled model for 2 epochs, checking closed-loop RCR on 3 validation wells after each
python scripts/sim/02_train.py --variant coupled --epochs 2 --eval-every 1 --val-wells 3 \
    --device cpu --no-wandb --npz artifacts/processed/sim_small.npz

# 3. drill the test wells with the model and with the demonstrator
python scripts/sim/03_evaluate.py main --runs 'artifacts/runs_sim/*' --wells 3 --workers 3 \
    --npz artifacts/processed/sim_small.npz
```

The last step prints the RCR of each model and writes `artifacts/results/main.csv`. A model trained for two epochs on
30 wells steers poorly; the point is that every step runs.

## The full workflow

### 1. Generate the dataset

```bash
python scripts/sim/01_build_dataset.py --episodes 12000 --workers 24      # -> artifacts/processed/sim.npz
```

The demonstrator drills 12,000 wells, each with a new random geology, recording at every decision the observation
(gamma ray and drilling state), the action, the reward and the simulator's true distances to the boundaries. To give
the returns a range, it acts ε-greedily with ε = 0, 0.1 and 0.2 in turn. The wells are split 80/10/10 into training,
validation and test wells by a fixed seed, so every model is tested on the same 1,200 wells.

### 2. Train

One model:

```bash
python scripts/sim/02_train.py --variant coupled --seed 0
```

Every 10 epochs the model drills 200 validation wells in the simulator; the checkpoint with the best mean RCR is
kept. Each run writes `artifacts/runs_sim/<run>/`:

| File | Content |
|---|---|
| `best.pt` | the selected checkpoint (model, normaliser, settings) |
| `last.pt` | the last epoch |
| `history.json` | losses and validation metrics per epoch |
| `meta.json` | the run's settings and its best validation RCR |

A run is named `<variant>_K<context>_h<heads>[tags]_s<seed>`, for example `coupled_K20_h2_s0`, with the tags `_bpf`
(belief learned from the particle filter), `_bd` (belief `[d_base, dip]`) and `_ca25` (correction-aware training).
Training curves go to the W&B project `geosteering-dt`; log in once with `wandb login`, or pass `--no-wandb`.

Every run of the study (56 runs, listed in [`scripts/sim/runs.txt`](scripts/sim/runs.txt)):

```bash
scripts/sim/train_queue.sh 4 0            # 4 runs at a time on GPU 0
scripts/sim/train_queue.sh 4 0 0 2        # or split the list over two GPUs:
scripts/sim/train_queue.sh 4 1 1 2        #   every second run on GPU 0, the others on GPU 1
```

Finished runs (those with a `meta.json`) are skipped, so the queue can be restarted. Logs go to `artifacts/logs/`.

### 3. Evaluate

```bash
scripts/sim/evaluate_all.sh                 # every mode below
scripts/sim/evaluate_all.sh main shift      # some of them
```

Each mode writes one CSV to `artifacts/results/`, with one row per run, condition and well:

| Mode | What it measures | Output |
|---|---|---|
| `main` | RCR, distance from the layer centre, layer exits and return on the 1,200 test wells, at the training noise; the demonstrator alongside | `main.csv` |
| `shift` | the same under twice the noise variance, on 500 test wells; the belief models also with their belief corrected at a share p of the steps, by the truth (oracle) or by a particle filter | `shift.csv` |
| `context` | `main` for the Decision Transformers with context lengths 1–29 | `context.csv` |
| `offline` | action error and belief error on the test windows, without drilling | `offline.csv` |
| `ablation` | the Coupled model with its hidden state or its belief replaced by the training mean | `ablation.csv` |
| `experts` | the comparison with the human experts (below) | `experts_*.csv` |

Each mode can also be run on its own with more control, for example:

```bash
python scripts/sim/03_evaluate.py main --runs 'artifacts/runs_sim/*_K20_h2_s*'
python scripts/sim/03_evaluate.py shift --runs 'artifacts/runs_sim/coupled_K20_h2_s*' --wells 500
```

### 4. Compare with human experts

```bash
python scripts/sim/04_evaluate_experts.py --runs 'artifacts/runs_sim/*_K20_h2_s*'
```

The 172 players of round 1 of the Geosteering World Cup 2021 all steered the same well. The round-1 geology is
rebuilt in the simulator: the lateral from a vertical section of 1,000 to 3,146 m is scaled onto the simulator's 29
decisions, and the 17 m target layer onto its 15 units, which does not change whether a point lies inside the layer.
Every model, and the demonstrator, starts from each player's own path and drills the rest; its RCR is compared with
that player's over the same stretch (`experts_steer.csv`). Along the players' own paths, the belief models'
predicted distance to the base is compared with the players' interpretations (`experts_belief.csv`), and the models'
next moves with the players' moves (`experts_action.csv`).

## Models

`BeliefDecisionTransformer` (`src/geosteering_dt/models/belief_dt.py`) reads the last K steps of return-to-go,
observation and action as tokens of a causal transformer (3 layers, hidden size 128, 2 heads by default). The variant
sets how the belief enters:

| `--variant` | Belief head | The action head reads | |
|---|---|---|---|
| `dt` | no | the hidden state `h_t` | Decision Transformer |
| `parallel` | yes, as an auxiliary output | `h_t` | Parallel two-head |
| `coupled` | yes | `h_t` and the belief | Coupled two-head |
| `bottleneck` | yes | the belief only | Strict bottleneck |

The loss is the action error plus `--lambda-belief` times the belief error. Further options of
`scripts/sim/02_train.py`:

| Option | Default | Meaning |
|---|---|---|
| `--context` | 20 | context length K (steps) |
| `--heads` | 2 | attention heads |
| `--belief-vars` | `topbase` | the belief: `topbase` = `[d_top, d_base]`, `basedip` = `[d_base, dip of the base]` |
| `--belief-target` | `truth` | what the belief learns: the simulator's truth, or `pf`, the demonstrator's particle-filter estimate |
| `--correction-aware` | 0 | share of training positions at which the action head reads the true belief, so that it learns to act on a corrected one |
| `--target-quantile` | 0.9 | the return-to-go target: this quantile of the training wells' returns |
| `--epochs`, `--batch`, `--lr` | 200, 64, 1e-4 | training |

## The simulator

`src/geosteering_dt/sim/` is a vectorised port of the 2-D geosteering simulator of Djecta et al. (ICCS 2025),
1 ft per step along the section:

- **geology**: the base of a 15 ft layer, a random walk of its dip drawn from real dip changes, with up to two
  faults; the top lies 15 ft above;
- **well**: every 50 ft the agent sets two target-line control points ahead of the bit, and the well follows them
  with a dogleg-limited curve, 29 decisions over a 1,450 ft lateral;
- **gamma ray**: read at the bit from the type log at the bit's depth below the base, with the original's noise
  model;
- **particle filter**: 10,000 particles, each a boundary hypothesis, weighted by the gamma-ray misfit and resampled
  every 25 ft;
- **demonstrator**: the trained DQN of the original, steering on the filter's 5 most probable particles.

For the same seed the geology, trajectory, gamma ray and rewards are identical to the original's; the filter matches
in distribution (see [Tests](#tests)). One well takes about a second instead of a minute.

## The offline pipeline

`scripts/offline/` is the earlier workflow, on the original DDRL dataset (the demonstrator's recorded transitions,
with the particle-filter state as observation) and on the expert data converted to the same format
([`docs/expert_pipeline.md`](docs/expert_pipeline.md)). It evaluates without a simulator: its RCR is measured on
the recorded trajectories or from the predicted belief, not by drilling. Use the simulator pipeline for closed-loop
results.

```bash
python scripts/offline/01_prepare_data.py --dataset ddrl        # -> artifacts/processed/ddrl.npz
python scripts/offline/01_prepare_data.py --dataset expert      # -> artifacts/processed/expert.npz
python scripts/offline/02_train.py --variant coupled            # one model
python scripts/offline/03_run_experiments.py --seeds 0 1 2 3    # the four variants x seeds
python scripts/offline/04_belief_correction.py                  # belief correction at deployment
python scripts/offline/05_export_table.py artifacts/processed/expert.npz --head 20   # inspect a dataset
```

A quick check on 300 wells: `01_prepare_data.py --dataset ddrl --max-episodes 300 --out
artifacts/processed/ddrl_small.npz`, then `03_run_experiments.py --epochs 1 --seeds 0 --npz
artifacts/processed/ddrl_small.npz --device cpu`.

## Tests

```bash
pytest
```

The tests check the simulator port. Those that compare it with the original simulator run only when
`ICCS_SIM_SRC` points to the original code (`solo-API-1-target_line`); the others need the simulator files in
`data/iccs-sim/`. Tests that cannot run are skipped.

## Settings

| Environment variable | Default | Used by |
|---|---|---|
| `GEOSTEERING_DT_DATA` | `data/` | every script: where the data are |
| `GEOSTEERING_DT_ARTIFACTS` | `artifacts/` | every script: where datasets, runs, results and logs are written |
| `PYTHON` | `python` | `train_queue.sh`, `evaluate_all.sh`: the interpreter |
| `DEVICE` | `cuda` | `evaluate_all.sh`: device of the `offline` and `ablation` modes |
| `GPU` | `0` | `evaluate_all.sh`: GPU of the `offline` and `ablation` modes |

`02_train.py` and `03_evaluate.py` also take `--device` (`cuda` by default) and `--npz` (the dataset).

## Publications

- H. E. Djecta, S. Alyaev, K. Fossum, R. B. Bratvold, D. Sui, *Belief-Aware Decision Transformers for Geosteering:
  Sequence Modeling under Geological Uncertainty and Offline-to-Online Adaptation* (manuscript): the belief
  variants, closed-loop evaluation and the comparison with human experts; this repository.
- H. E. Djecta et al., *Geosteering Through the Lens of Decision Transformers*, NeurIPS 2025 Workshop: the base
  Decision Transformer, context length and attention heads.
- H. E. Djecta et al., *Uncertainty-Aware Well Placement: Simulator-Verified Dual-Network Reinforcement Learning
  Approach Meets Particle Filters*, ICCS 2025 Workshops: the simulator and the DRL + particle-filter demonstrator.

## License

MIT; see [LICENSE](LICENSE). The data are not covered by this license.
