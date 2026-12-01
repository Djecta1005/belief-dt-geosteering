# Data

The data are not included in this repository. They come from two places:

| Data | Where | Goes in |
|---|---|---|
| DT data: the training dataset, the simulator files and the offline DDRL dataset | [Hugging Face, `hibatdjecta/geosteering-dt-data`](https://huggingface.co/datasets/hibatdjecta/geosteering-dt-data) (available on request) | `artifacts/processed/sim.npz`, `data/iccs-sim/`, `data/ddrl-data/` |
| Expert data: Geosteering World Cup 2021 | [Zenodo, doi:10.5281/zenodo.15190744](https://doi.org/10.5281/zenodo.15190744) | `data/expert-data/` |

The training dataset `sim.npz` (12,000 simulated wells) goes in `artifacts/processed/`, where the scripts look for it;
elsewhere, pass `--npz /path/to/sim.npz`. Place the other files under `data/` as shown below, or keep them anywhere
and point the code to them with `export GEOSTEERING_DT_DATA=/path/to/data`. Nothing in `data/` (except this file) is
tracked by git.

```
data/
├── iccs-sim/                      # needed by every script in scripts/sim/
│   ├── gr1.csv                    # the type log: gamma ray (GR) against depth (md)
│   ├── distribution.json          # kernel density of real dip changes, from which the simulator draws its geology
│   └── dqn_best5.pth              # the trained DRL agent with its particle filter (the demonstrator)
├── expert-data/                   # needed by scripts/sim/04_evaluate_experts.py and the offline expert dataset
│   └── geosteering-no-10000-geosteering-interpretations-and-decisions-47134fd/
│       └── round1/
│           ├── json/Player*.json             # each player's drilled path and interpretation snapshots
│           └── interpretations_csv/*.csv     # the snapshots' interpretations and answer_round_1.csv (the truth)
└── ddrl-data/                     # needed only by the offline pipeline (scripts/offline/)
    └── decision_transformer_dataset_cleaned.pkl
```

## What each pipeline needs

| Pipeline | Files |
|---|---|
| Simulator pipeline: train, evaluate (`scripts/sim/02_train.py`, `03_evaluate.py`) | `sim.npz` and `iccs-sim/` |
| Comparison with human experts (`scripts/sim/04_evaluate_experts.py`) | `iccs-sim/` and `expert-data/` |
| Offline pipeline on the original DDRL dataset (`scripts/offline/`) | `ddrl-data/`, and `expert-data/` for `--dataset expert` |

## The expert data

The expert data are the recorded decisions and interpretations of the participants in round 1 of the Geosteering
World Cup 2021 (Alyaev et al., 2025, *10,000 Interpretations and Decisions from the Geosteering World Cup 2021*,
[doi:10.5281/zenodo.15190744](https://doi.org/10.5281/zenodo.15190744)). Please cite that publication if you use
them.

## Particle-filter dynamics for the offline expert dataset

The offline expert dataset with a particle-filter belief (`scripts/offline/01_prepare_data.py --dataset expert
--expert-belief pf`) needs `artifacts/processed/kde_dynamics.npz`, extracted once from `distribution.json`:

```python
import json
import numpy as np
import scipy.stats as st

d = json.load(open("data/iccs-sim/distribution.json"))
kde = st.gaussian_kde(d["dataset"], bw_method=d["bw_method_factor"])
np.savez_compressed("artifacts/processed/kde_dynamics.npz",
                    delta=kde.resample(60000)[0].astype("float32"),
                    zero_frac=np.float32(d["total_zeros"] / d["total_samples"]))
```
