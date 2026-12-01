#!/usr/bin/env bash
# Every evaluation of the trained runs, one CSV per mode in artifacts/results/ (or $GEOSTEERING_DT_ARTIFACTS/results);
# rerun safely: each step overwrites its CSV.
#   scripts/sim/evaluate_all.sh            # all modes
#   scripts/sim/evaluate_all.sh main shift # some modes
# The Python interpreter is $PYTHON (default: python). The offline and ablation modes run their model on $DEVICE
# (default cuda; GPU number $GPU, default 0); the others drill on the CPU.
set -e
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
DEV=${DEVICE:-cuda}
ART=${GEOSTEERING_DT_ARTIFACTS:-artifacts}
export OMP_NUM_THREADS=1
mkdir -p "$ART/logs"
modes=${*:-"main offline ablation shift context experts"}
for m in $modes; do
  case $m in
    main)     $PY scripts/sim/03_evaluate.py main --runs "$ART"/runs_sim/'*_K20_h2*_s?' ;;
    offline)  CUDA_VISIBLE_DEVICES=${GPU:-0} $PY scripts/sim/03_evaluate.py offline --runs "$ART"/runs_sim/'*_K20_h2*_s?' --device "$DEV" ;;
    ablation) CUDA_VISIBLE_DEVICES=${GPU:-0} $PY scripts/sim/03_evaluate.py ablation --runs "$ART"/runs_sim/'coupled_K20_h2_s*' --device "$DEV" ;;
    shift)    $PY scripts/sim/03_evaluate.py shift --runs "$ART"/runs_sim/'*_K20_h2*_s?' --wells 500 ;;
    context)  $PY scripts/sim/03_evaluate.py main --runs "$ART"/runs_sim/'dt_K*_s*' --out context ;;
    experts)  $PY scripts/sim/04_evaluate_experts.py --runs "$ART"/runs_sim/'*_K20_h2*_s?' ;;
    *)        echo "unknown mode: $m (main offline ablation shift context experts)"; exit 1 ;;
  esac 2>&1 | grep -v Warn | tee "$ART/logs/eval_$m.log"
done
