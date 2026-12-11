# User guide

This guide describes the inputs the code reads, the outputs it writes, every option of every script, and what each
run should produce. For a first walk-through, see the [tutorial](TUTORIAL.md).

- [Workflow](#workflow)
- [Folders and settings](#folders-and-settings)
- [Inputs](#inputs)
- [Scripts](#scripts)
- [Outputs](#outputs)
- [Measures](#measures)
- [Messages and errors](#messages-and-errors)

## Workflow

| Step | Script | Reads | Writes |
|---|---|---|---|
| Download the data | `scripts/download_data.py` | Hugging Face, Zenodo | `data/`, `artifacts/processed/`, `artifacts/paper_runs/`, `artifacts/paper_results/` |
| Train one model | `scripts/sim/01_train.py` | `artifacts/processed/sim.npz`, `data/simulator/` | `artifacts/runs_sim/<run>/` |
| Train the paper's runs | `scripts/sim/train_queue.sh` | `scripts/sim/runs.txt` | `artifacts/runs_sim/`, `artifacts/logs/` |
| Evaluate in closed loop | `scripts/sim/02_evaluate.py` | runs, `sim.npz`, `data/simulator/` | `artifacts/results/<mode>.csv` |
| Compare with human experts | `scripts/sim/03_evaluate_experts.py` | runs, `data/expert-data/` | `artifacts/results/experts_*.csv` |
| Run all evaluations | `scripts/sim/evaluate_all.sh` | runs | `artifacts/results/`, `artifacts/logs/` |
| Draw the figures | `scripts/sim/04_figures.py` | runs, results, `sim.npz` | `artifacts/figures/` |
| Offline pipeline | `scripts/offline/01`–`05` | `data/ddrl-data/`, `data/expert-data/` | `artifacts/processed/`, `artifacts/runs/`, `artifacts/results/` |

All commands are run from the repository root. Every Python script lists its options with `--help`.

## Folders and settings

| Folder | Contents |
|---|---|
| `data/simulator/` | the simulator's type log, dip-change distribution and demonstrator network |
| `data/expert-data/` | Geosteering World Cup 2021, rounds 1 and 2 |
| `data/ddrl-data/` | the DDRL dataset of the offline pipeline |
| `artifacts/processed/` | `sim.npz` and the datasets prepared by the offline pipeline |
| `artifacts/runs_sim/` | models trained with `01_train.py` |
| `artifacts/paper_runs/` | the paper's 56 trained models (`download_data.py --runs`) |
| `artifacts/results/` | evaluation results |
| `artifacts/paper_results/` | the paper's evaluation results (`download_data.py --runs`) |
| `artifacts/runs/` | models trained by the offline pipeline |
| `artifacts/figures/` | figures |
| `artifacts/logs/` | logs of `train_queue.sh` and `evaluate_all.sh` |

| Environment variable | Default | Effect |
|---|---|---|
| `GEOSTEERING_DT_DATA` | `data` | moves the `data/` folder |
| `GEOSTEERING_DT_ARTIFACTS` | `artifacts` | moves the `artifacts/` folder |
| `PYTHON` | `python` | the interpreter used by the shell scripts |
| `DEVICE` | `cuda` | device of the `offline` and `ablation` evaluations in `evaluate_all.sh` |
| `GPU` | `0` | GPU used by `evaluate_all.sh` |
| `RUNS` | `artifacts/runs_sim` | the models evaluated by `evaluate_all.sh` |
| `TRAIN_ARGS` | empty | extra options passed by `train_queue.sh` to every training run, e.g. `--wandb` |

## Inputs

### `artifacts/processed/sim.npz`

12,000 simulated wells of 29 decisions each (348,000 rows), drilled by the demonstrator. Rows of a well are
consecutive. The wells are split by a fixed seed into 9,600 training, 1,200 validation and 1,200 test wells.

| Field | Shape | Meaning |
|---|---|---|
| `states` | (rows, 28) | observation: 26 gamma-ray samples over the last 50 ft, the inclination, and the vertical change since the start of the well (in layer thicknesses) |
| `actions_ct` | (rows, 2) | action: vertical changes (ft) over the first and the second half of the next 50-ft step, each in [−4, 4] |
| `actions` | (rows,) | index of the action in the demonstrator's 17 × 17 grid |
| `greedy_actions` | (rows,) | the demonstrator's greedy action |
| `rewards`, `rtg` | (rows,) | reward of the step, and return-to-go |
| `belief` | (rows, 2) | true distances (ft) from the bit to the top and to the base of the layer |
| `dip` | (rows,) | true dip of the base |
| `pf_mean`, `pf_map`, `pf_std` | (rows, 2), (rows, 2), (rows,) | the demonstrator's particle-filter estimate of `belief`: mean, most likely value, spread |
| `in_res` | (rows,) | whether the bit is inside the layer |
| `ep_start`, `ep_len` | (wells,) | first row and number of rows of each well |
| `ep_id` | (rows,) | well of each row |
| `ep_seed` | (wells,) | simulator seed of the well; the `well` column of the results |
| `ep_eps` | (wells,) | the demonstrator's exploration rate in that well (0, 0.1 or 0.2) |
| `ep_rcr`, `ep_reward` | (wells,) | RCR and return of the demonstrator in that well |
| `gr_noise_rel` | () | gamma-ray noise level of the dataset |

`load_sim` checks the fields and shapes when the file is read and names any that are missing or wrong.

### `data/simulator/`

| File | Meaning |
|---|---|
| `gr1.csv` | the type log: gamma ray against depth |
| `distribution.json` | the distribution of dip changes from which the geology of each well is drawn |
| `dqn_best5.pth` | the demonstrator's Q-network; the demonstrator steers with it and a particle filter |

### Other inputs

- `data/expert-data/`: the Geosteering World Cup 2021. Round 1 is needed by `03_evaluate_experts.py` and by panel (a)
  of the trajectories figure; both rounds by the offline pipeline.
- `data/ddrl-data/decision_transformer_dataset_cleaned.pkl` and `artifacts/processed/kde_dynamics.npz`: the offline
  pipeline's data.
- `artifacts/paper_runs/` and `artifacts/paper_results/`: the paper's models and results, in the formats described
  under [Outputs](#outputs).

## Scripts

### `scripts/download_data.py`

Downloads the data into the folders above. Files already in place are kept, and partial downloads are written as
`.part` files first, so an interrupted download can be restarted. No account is needed.

| Option | Downloads |
|---|---|
| (none) | `sim.npz` and `data/simulator/` (66 MB) |
| `--experts` | also round 1 of the World Cup (210 MB) |
| `--offline` | also the offline pipeline's data and both World Cup rounds (1.7 GB) |
| `--runs` | also the paper's 56 trained models and per-well results (170 MB) |

It prints `get <file>` or `have <file>` for each file, then `done`.

### `scripts/sim/01_train.py`

Trains one model on `sim.npz`. Every `--eval-every` epochs, it computes validation losses and drills validation wells in
closed loop; the checkpoint with the best validation RCR is kept as `best.pt`.

| Option | Default | Meaning |
|---|---|---|
| `--variant` | `coupled` | `dt`: Decision Transformer without belief; `parallel`: belief predicted alongside the action; `coupled`: the action reads the encoder state and the belief; `bottleneck` (Strict Bottleneck): the action reads only the belief |
| `--seed` | `0` | random seed |
| `--context` | `20` | context length K (decisions) |
| `--heads` | `2` | attention heads |
| `--epochs` | `200` | training epochs |
| `--batch` | `64` | batch size |
| `--lr` | `1e-4` | learning rate (Adam) |
| `--lambda-belief` | `1.0` | weight of the belief loss |
| `--eval-every` | `10` | epochs between validations |
| `--val-wells` | `200` | validation wells drilled at each validation |
| `--target-quantile` | `0.9` | return-to-go target: this quantile of the training wells' returns |
| `--belief-vars` | `topbase` | belief: `topbase` = distances to top and base; `basedip` = distance to the base and dip |
| `--correction-aware` | `0` | share of training positions at which the action head receives the true belief, so that it learns to act on a corrected belief |
| `--belief-target` | `truth` | what the belief head learns: `truth`, or `pf`, the demonstrator's particle-filter mean |
| `--npz` | `artifacts/processed/sim.npz` | dataset |
| `--name` | automatic | name of the run folder |
| `--device` | `cuda` | `cuda` or `cpu` |
| `--wandb` | off | log the curves to Weights & Biases |
| `--wandb-project` | `geosteering-dt` | W&B project |
| `--wandb-entity` | your account | W&B user or team |

The run is named `<variant>_K<context>_h<heads>[_bpf][_bd][_ca<percent>]_s<seed>`, where `_bpf` marks
`--belief-target pf`, `_bd` marks `--belief-vars basedip` and `_ca25` marks `--correction-aware 0.25`.

**What a run produces.** It prints `== <run>: {settings}` and then one line per validation:

```
[coupled_K20_h2_s0] epoch  10  loss <training loss>  val mse <…>  val RCR <…>  best <best val RCR>  (… min)
```

It writes `artifacts/runs_sim/<run>/` with `best.pt`, `last.pt`, `history.json` and `meta.json` (see
[Outputs](#outputs)), and a `wandb/` folder with `--wandb`.

### `scripts/sim/train_queue.sh`

Trains the runs listed in `scripts/sim/runs.txt` (one line of `01_train.py` options per run; the paper's 56 runs),
several at a time on one GPU.

```bash
scripts/sim/train_queue.sh [N] [GPU] [SHARD] [NSHARDS]
```

| Argument | Default | Meaning |
|---|---|---|
| `N` | `4` | runs trained at the same time |
| `GPU` | `0` | GPU index |
| `SHARD`, `NSHARDS` | `0`, `1` | train only every `NSHARDS`-th run, starting at `SHARD`; to share the list between GPUs |

Runs whose `meta.json` exists are skipped, so the queue can be restarted. Each run logs to `artifacts/logs/<run>.log`;
the queue prints `HH:MM done <run>: best <RCR>` when a run ends, or `failed <run> (exit N)` and a non-zero exit status
when a run fails.

### `scripts/sim/02_evaluate.py`

Drills test wells in closed loop with trained models (and the demonstrator), or computes offline measures.

```bash
python scripts/sim/02_evaluate.py MODE --runs RUN [RUN ...] [options]
```

| Mode | What it does |
|---|---|
| `main` | every run, and the demonstrator, drills the test wells at the training noise level |
| `shift` | the same at twice the gamma-ray noise variance, with the particle filter running; for `coupled` and `bottleneck` runs, also with the belief replaced at a share p = 0.05, 0.10, 0.20 of the decisions by the truth (`oracle`) or by the particle filter (`pf`) |
| `offline` | action error and belief error on the test windows, without drilling (teacher forcing) |
| `ablation` | `coupled` runs only: drills with the encoder state h_t, or the belief b_t, replaced by its training mean |

| Option | Default | Meaning |
|---|---|---|
| `--runs` | required | run folders or glob patterns (quoted); folders without `best.pt` and `meta.json` are ignored |
| `--wells` | all (1,200) | only the first N test wells |
| `--no-demonstrator` | off | `main` and `shift`: leave out the demonstrator |
| `--workers` | `24` | parallel processes for drilling |
| `--npz` | `artifacts/processed/sim.npz` | dataset |
| `--out` | the mode | name of the output file, `artifacts/results/<out>.csv` |
| `--device` | `cuda` | `offline` and `ablation`: device |

It prints the number of runs and wells, then one line per run and condition with the mean RCR, the share F of wells
fully in the layer, the mean number of violations and, for belief models, the belief error of the base:

```
main: 1 runs, 1200 test wells, training GR noise 0.009999999776482582
  demonstrator                 {"noise": …, "correction": "none", "p": 0.0}   RCR 0.845  F 0.062  viol  4.57
  coupled_K20_h2_s0            {"noise": …, "correction": "none", "p": 0.0}   RCR …  F …  viol …  be_base … ft
wrote artifacts/results/main.csv (2400 rows)
```

### `scripts/sim/03_evaluate_experts.py`

Starts each model, and the demonstrator, from the path of each World Cup round-1 player, lets it steer the stretch
that the player drilled, and compares its RCR and belief error with the player's.

| Option | Default | Meaning |
|---|---|---|
| `--runs` | `artifacts/runs_sim/*_K20_h2_s*` | run folders or glob patterns |
| `--noise` | `0.01` | gamma-ray noise level |
| `--workers` | `24` | parallel processes |

It writes `experts_steer.csv`, `experts_belief.csv` and `experts_action.csv` to `artifacts/results/`, and prints the
mean and median RCR and belief error per group.

### `scripts/sim/evaluate_all.sh`

Runs every evaluation behind the paper's tables: `scripts/sim/evaluate_all.sh [MODE ...]`, with the modes `main`,
`offline`, `ablation`, `shift` (500 test wells), `context` (the Decision Transformers of every context length, written
to `context.csv`) and `experts`; all of them by default. `RUNS=artifacts/paper_runs` evaluates the paper's models.
Each mode logs to `artifacts/logs/eval_<mode>.log`; the script stops with a non-zero status if a mode fails.

### `scripts/sim/04_figures.py`

```bash
python scripts/sim/04_figures.py [FIGURE ...] [--runs DIR] [--results DIR] [--npz FILE] [--out DIR]
```

| Option | Default |
|---|---|
| `--runs` | `artifacts/runs_sim` |
| `--results` | `artifacts/results` |
| `--npz` | `artifacts/processed/sim.npz` |
| `--out` | `artifacts/figures` |

| Figure | Needs |
|---|---|
| `context_loss`: training loss for each context length | `dt_K*_h2_s*` runs with `history.json` |
| `trajectories`: wells drilled by Decision Transformers with K = 1, 10 and 20 | runs `dt_K1_h2_s0`, `dt_K10_h2_s0`, `dt_K20_h2_s0`; panel (a) also round 1 of the World Cup |
| `context_rcr`: RCR and F against the context length | `context.csv` |
| `belief_error`: belief error and consistency | `main.csv` (and `offline.csv`) |
| `correction`: RCR against the belief-correction rate | `shift.csv` |
| `experts`: models against the World Cup players | `experts_steer.csv`, `experts_belief.csv` |
| `remedies`: gain from belief correction for the belief variants | `shift.csv` |

Each figure is written as PDF and PNG. A figure whose inputs are missing is skipped with a message saying what it needs.

### Offline pipeline: `scripts/offline/`

The offline pipeline trains on the DDRL dataset or on the expert data and evaluates without the simulator
(`python scripts/download_data.py --offline` first).

**`01_prepare_data.py`** builds a dataset for the pipeline.

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | required | `ddrl` or `expert` |
| `--max-episodes` | all | only the first N episodes |
| `--expert-belief` | `point` | expert belief: `point`, or `pf` (particle filter; needs `kde_dynamics.npz`) |
| `--out` | `artifacts/processed/<dataset>.npz` | output file |

It prints the numbers of rows and episodes, the state size and the share of steps inside the layer.

**`02_train.py`** trains one model.

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | `ddrl` | `ddrl` or `expert` |
| `--model` | `belief_dt` | `belief_dt` or `trajectory_transformer` |
| `--variant` | `coupled` | `dt`, `parallel`, `coupled` or `bottleneck` |
| `--action` | `continuous` | `continuous` or `discrete` |
| `--belief-mode` | `point` | `point`, or `gaussian` (mean and variance, trained by likelihood) |
| `--epochs` | `200` | training epochs |
| `--seed` | `0` | random seed |
| `--lambda-belief` | `1.0` | weight of the belief loss |
| `--max-episodes` | all | only the first N episodes |
| `--npz` | `artifacts/processed/<dataset>.npz` | dataset |
| `--device` | automatic | `cuda` if available, else `cpu` |
| `--out` | automatic | name of the run folder |
| `--quality-key` | `ep_rcr` | episode quality used for filtering: `ep_rcr`, `ep_reward` or `ep_offdist` |
| `--min-quality` | off | keep the episodes with quality at least this |
| `--top-frac` | off | keep only this best share of the episodes |
| `--wandb`, `--wandb-project`, `--wandb-entity` | off | as for `01_train.py` |

It writes `artifacts/runs/<dataset>_<model>_<variant>_<action>_s<seed>/` with `best.pt`, `last.pt`, `history.json`,
`test_metrics.json` and `config.json`.

**`03_run_experiments.py`** trains and tests every variant for several seeds: options `--dataset`, `--action`,
`--epochs`, `--seeds` (default `0 1 2 3`), `--lambda-belief`, `--variants` (default all four), `--npz`, `--device` and
the W&B options, as above. It writes the runs to `artifacts/runs/` and the summary over seeds to
`artifacts/results/<dataset>_<action>_summary.json`.

**`04_belief_correction.py`** trains every variant, adds gamma-ray noise to the test set, and measures RCR when the
belief is replaced by the truth at a share p = 0, 0.05, 0.10, 0.20 of the steps. Options as for `03_run_experiments.py`
(without `--lambda-belief`), plus `--gr-sigma` (default `1.0`), the spread of the added noise. It writes
`artifacts/results/<dataset>_belief_correction.json` (mean and spread of RCR over seeds for each variant and p).

**`05_export_table.py`** exports a prepared dataset as a table: `python scripts/offline/05_export_table.py FILE.npz
[--csv OUT.csv] [--parquet OUT.parquet] [--head N] [--no-state]`. It prints the first N rows (default 10); `--no-state`
leaves out the observation columns.

## Outputs

### Run folders: `artifacts/runs_sim/<run>/` and `artifacts/paper_runs/<run>/`

| File | Contents |
|---|---|
| `best.pt` | the checkpoint with the best validation RCR: network weights, model and action settings, input normalisation, return-to-go target, settings of the run, epoch and validation RCR |
| `last.pt` | the checkpoint after the last epoch, in the same format |
| `meta.json` | settings of the run, number of training windows and parameters, best validation RCR |
| `history.json` | one entry per epoch: training losses `train/action`, `train/belief` (belief models), `train/total`; at validation epochs also `val/action_mse`, `val/rcr`, `val/violations`, `val/return` and, for belief models, `val/be_top`, `val/be_base`, `val/sum_sd` |

`load_checkpoint(path)` in `geosteering_dt.eval.closed_loop` returns the model, the normalisation and the checkpoint.

### Results: `artifacts/results/` and `artifacts/paper_results/`

One row per run, condition and test well.

| File | Columns |
|---|---|
| `main.csv`, `shift.csv`, `context.csv` | `run`, `variant`, `seed`, `context`, `heads`, `noise`, `correction` (`none`, `oracle`, `pf`), `p`, `well`, `rcr`, `centre_ft`, `violations`, `return`, `corrected`, `be_top`, `be_base` (or `be_base`, `be_dip`), and in `shift.csv` `pf_be_base` |
| `offline.csv` | one row per run: `run`, `variant`, `seed`, `context`, `heads`, `action_mse`, `be_top`, `be_base`, `sum_sd`, `best_epoch`, `val_rcr` |
| `ablation.csv` | `run`, `variant`, `seed`, `context`, `heads`, `noise`, `ablation` (`none`, `h_t -> mean`, `b_t -> mean`), `well`, `rcr`, `violations`, `return`, `corrected`, `be_top`, `be_base` |
| `experts_steer.csv` | per model and player: `rcr`, `inside_at_start`, `vs_end`; the players themselves under `model = player` |
| `experts_belief.csv` | per model and player: `err_m`, the mean error (m) of the distance to the base, and `n`, the number of estimates |
| `experts_action.csv` | per model: agreement of its actions with the players' (`corr_dz1`, `corr_net`, `sign_agree_net`, `mae_net_ft`) |

The `well` column is the simulator seed of the test well, so the same well can be found in every file. The published
`main.csv` has no `centre_ft` column.

## Measures

| Measure | Definition |
|---|---|
| RCR (`rcr`) | reservoir contact ratio: share of the drilled lateral inside the layer |
| F | share of wells with RCR = 1 (`full_containment` in `geosteering_dt.eval.closed_loop`) |
| `violations` | number of the 29 decisions after which the bit is outside the layer |
| `return` | sum of the rewards of the well |
| `centre_ft` | mean distance (ft) of the well from the centre of the layer |
| `be_top`, `be_base`, `be_dip` | mean absolute error of the model's belief against the truth (ft; degrees for the dip) |
| `pf_be_base` | the same for the particle filter's distance to the base |
| `corrected` | number of decisions at which the belief was replaced |
| `action_mse` | mean squared error of the predicted action (ft²), teacher forcing |
| `sum_sd` | spread of the predicted top + base distance; 0 for a belief consistent with the 15-ft thickness |

The evaluation is seeded: on the same type of CPU, a model gives the same per-well results each time. On other CPUs,
floating-point rounding changes the path of some wells, but the averages agree to within the spread between training
seeds.

## Messages and errors

| Message | Cause |
|---|---|
| `no simulator dataset at …: download the data with python scripts/download_data.py` | `sim.npz` is missing; download it or pass `--npz` |
| `… lacks the fields …` or `wrong shapes` | `sim.npz` is incomplete or from another source; download it again |
| `no valid runs matched --runs; each run needs best.pt and meta.json` | the `--runs` pattern matched no run folder; check the path and quote glob patterns |
| `pf correction needs SimConfig(pf=True)` | particle-filter correction asked for without the particle filter |
| `skipped <figure>: needs …` | the inputs of that figure are missing |
| `failed <run> (exit N); see artifacts/logs/<run>.log` | a training run failed; its log has the error |
