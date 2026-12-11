# Belief-Aware Decision Transformers for Geosteering: Sequence Modeling under Geological Uncertainty and Offline-to-Online Adaptation

[![tests](https://github.com/Djecta1005/belief-dt-geosteering/actions/workflows/tests.yml/badge.svg)](https://github.com/Djecta1005/belief-dt-geosteering/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![python: 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![data: Hugging Face](https://img.shields.io/badge/data-Hugging%20Face-yellow)](https://huggingface.co/datasets/geosteernaut/belief-dt-geosteering-data)
[![data DOI](https://img.shields.io/badge/data%20DOI-10.57967%2Fhf%2F12369-blue)](https://doi.org/10.57967/hf/12369)

Hibat Errahmen Djecta, Sergey Alyaev, Kristian Fossum, Reidar B. Bratvold, Dan Sui

The code of the paper. Decision Transformers learn to geosteer from wells drilled by a reinforcement-learning agent
with a particle filter, with or without an explicit belief about the distances to the top and the base of the
reservoir layer. Every model is evaluated in closed loop: it drills unseen wells in a 2-D geosteering simulator.
The repository holds the simulator and its demonstrator, the Decision Transformer and its three belief-aware variants
(`--variant dt`, `parallel`, `coupled`, `bottleneck`), and the scripts that train, evaluate and compare them with
human experts.

| | |
|---|---|
| Language | Python 3.10 or newer |
| Software | PyTorch ≥ 2.1, NumPy, pandas, SciPy; optional: matplotlib (figures), Weights & Biases (training curves), pytest (tests) |
| Hardware | a GPU for training (the paper's runs were trained on NVIDIA RTX 4090 GPUs); evaluation and tests run on CPU |
| Size | about 4,600 lines of Python (200 kB); 66 MB of data (2 GB with the offline pipeline) |
| Documentation | [user guide](docs/USER_GUIDE.md) (inputs, outputs, every option) and [tutorial](docs/TUTORIAL.md) (training, evaluation and belief correction, step by step) |
| License | MIT |
| Contact | Hibat Errahmen Djecta; questions and bug reports through [GitHub issues](https://github.com/Djecta1005/belief-dt-geosteering/issues) |

## Installation

```bash
git clone https://github.com/Djecta1005/belief-dt-geosteering.git
cd belief-dt-geosteering
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[wandb,plots,test]"
```

For PyTorch on a GPU, install the build for your CUDA version first ([pytorch.org](https://pytorch.org/get-started/locally/)).
`requirements.txt` pins the versions used for the paper.

## Data

```bash
python scripts/download_data.py              # training and evaluation (66 MB)
python scripts/download_data.py --experts    # also the comparison with human experts (210 MB)
python scripts/download_data.py --offline    # also the offline pipeline (2 GB)
python scripts/download_data.py --runs       # also the paper's trained models and per-well results (170 MB)
```

The data are archived on [Hugging Face](https://huggingface.co/datasets/geosteernaut/belief-dt-geosteering-data)
(MIT, [doi:10.57967/hf/12369](https://doi.org/10.57967/hf/12369)), and the Geosteering World Cup 2021 expert data
on [Zenodo](https://doi.org/10.5281/zenodo.15190744) (CC-BY-4.0). The script places them as follows:

| Files | Location | Used for |
|---|---|---|
| `sim.npz` (12,000 simulated wells) | `artifacts/processed/` | training and evaluation |
| `gr1.csv`, `distribution.json`, `dqn_best5.pth` | `data/simulator/` | the simulator's type log and dip changes, and the demonstrator |
| Geosteering World Cup 2021, rounds 1 and 2 | `data/expert-data/` | the comparison with human experts (round 1), the offline pipeline |
| DDRL dataset, `kde_dynamics.npz` | `data/ddrl-data/`, `artifacts/processed/` | the offline pipeline |
| the paper's 56 trained models and per-well results | `artifacts/paper_runs/`, `artifacts/paper_results/` | re-evaluating the paper's models; comparing with its results |

`GEOSTEERING_DT_DATA` and `GEOSTEERING_DT_ARTIFACTS` move the `data/` and `artifacts/` folders elsewhere.

## Tests

```bash
pytest
```

The tests need no download: they build a small synthetic dataset, type log and a dummy demonstrator model in the
format of the real data, and run the simulator, the models, training, evaluation and the offline pipeline on them
(about a minute on a CPU). The simulator is compared with outputs saved from the original simulator
(`tests/data/original_sim.npz`). With the real data in place, the tests also check the real files. With the paper's
models in place (`--runs`), the demonstrator must reproduce its published wells exactly. On every push, GitHub
downloads the data and the models and runs all the tests on Python 3.10 and 3.12.

## Quick run

```bash
python scripts/sim/01_train.py --variant coupled --epochs 1 --eval-every 1 --val-wells 3 --device cpu
python scripts/sim/02_evaluate.py main --runs 'artifacts/runs_sim/*' --wells 3 --workers 3
```

One epoch of training, then three test wells drilled by the model and by the demonstrator; the RCR of each is
printed and written to `artifacts/results/main.csv`.

## Reproducing the paper

```bash
python scripts/download_data.py --experts
scripts/sim/train_queue.sh 4 0          # the 56 runs of the paper
scripts/sim/evaluate_all.sh             # the results behind the paper's tables
python scripts/sim/04_figures.py        # the paper's figures
```

Without retraining, from the paper's models:

```bash
python scripts/download_data.py --experts --runs
RUNS=artifacts/paper_runs scripts/sim/evaluate_all.sh
python scripts/sim/04_figures.py --runs artifacts/paper_runs
```

The evaluation writes its CSVs to `artifacts/results/`, and the figures are drawn from them; the CSVs can be compared
with the published ones in `artifacts/paper_results/`. The evaluation is seeded: on the same type of CPU, a model
gives the same per-well results each time. On other CPUs, floating-point rounding changes the path of some wells, but
the averages in Tables 4 and 5 agree with the published ones to within the spread between training seeds. The steps
are described below.

## Training

```bash
python scripts/sim/01_train.py --variant coupled --seed 0    # one model
scripts/sim/train_queue.sh 4 0                               # all 56 runs of the paper, 4 at a time on GPU 0
```

Each run is saved in `artifacts/runs_sim/<run>/`: `best.pt` (the checkpoint with the best closed-loop RCR on the
validation wells), `last.pt`, `history.json` and `meta.json`. Main options: `--context` (default 20), `--heads` (2),
`--epochs` (200), `--device`; `--wandb` logs to Weights & Biases (`TRAIN_ARGS=--wandb` for the queue). The paper's
runs are listed in [`scripts/sim/runs.txt`](scripts/sim/runs.txt). The Python scripts list their options with `--help`.

## Evaluation

```bash
scripts/sim/evaluate_all.sh             # every mode below
scripts/sim/evaluate_all.sh main        # one mode
python scripts/sim/04_figures.py        # the figures, from the results
```

Each mode writes `artifacts/results/<mode>.csv`, one row per run and test well; the figures go to
`artifacts/figures/`. Every model drills the same test wells, and the simulator is seeded, so on a given type of CPU a
checkpoint gives the same results each time it is evaluated.

| Mode | In the paper |
|---|---|
| `main` | RCR and belief error on the test wells (Tables 4, 5) |
| `offline` | action MSE (Table 4) |
| `context` | the Decision Transformers of each context length |
| `shift` | doubled sensor noise and belief correction (Table 6, Table E.1) |
| `experts` | comparison with the human experts (Table 7) |
| `ablation` | action-input ablation (Table C.1) |

## Offline pipeline

```bash
python scripts/offline/01_prepare_data.py --dataset ddrl
python scripts/offline/03_run_experiments.py --seeds 0 1 2 3
python scripts/offline/04_belief_correction.py
```

An earlier workflow on the original DDRL dataset and the expert data, evaluated without the simulator.

## License

The code is under the MIT license ([LICENSE](LICENSE)). The data on Hugging Face are MIT-licensed, and the
Geosteering World Cup 2021 data on Zenodo are CC-BY-4.0.
