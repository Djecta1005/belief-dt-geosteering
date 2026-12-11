#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
DEV=${DEVICE:-cuda}
ART=${GEOSTEERING_DT_ARTIFACTS:-artifacts}
RUNS=${RUNS:-$ART/runs_sim}
export OMP_NUM_THREADS=1
mkdir -p "$ART/logs"
modes=${*:-"main offline ablation shift context experts"}
for m in $modes; do
  case $m in
    main)     $PY scripts/sim/02_evaluate.py main --runs "$RUNS"/'*_K20_h2*_s?' ;;
    offline)  CUDA_VISIBLE_DEVICES=${GPU:-0} $PY scripts/sim/02_evaluate.py offline --runs "$RUNS"/'*_K20_h2*_s?' --device "$DEV" ;;
    ablation) CUDA_VISIBLE_DEVICES=${GPU:-0} $PY scripts/sim/02_evaluate.py ablation --runs "$RUNS"/'coupled_K20_h2_s*' --device "$DEV" ;;
    shift)    $PY scripts/sim/02_evaluate.py shift --runs "$RUNS"/'*_K20_h2*_s?' --wells 500 ;;
    context)  $PY scripts/sim/02_evaluate.py main --runs "$RUNS"/'dt_K*_s*' --out context ;;
    experts)  $PY scripts/sim/03_evaluate_experts.py --runs "$RUNS"/'*_K20_h2*_s?' ;;
    *)        echo "unknown mode: $m (main offline ablation shift context experts)"; exit 1 ;;
  esac 2>&1 | sed '/Warn/d' | tee "$ART/logs/eval_$m.log"
done
