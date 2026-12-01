#!/usr/bin/env bash
# Run the training queue (scripts/sim/runs.txt), N runs at a time on one GPU, taking every NSHARDS-th run from
# SHARD on (so one queue per GPU splits the list); a run with a meta.json is skipped (finished).
# Logs: artifacts/logs/<run>.log (or $GEOSTEERING_DT_ARTIFACTS/logs).
# usage: scripts/sim/train_queue.sh N GPU [SHARD NSHARDS]
# The Python interpreter is $PYTHON (default: python, e.g. the activated virtual environment).
cd "$(dirname "$0")/../.."
N=${1:-4}; GPU=${2:-0}; SHARD=${3:-0}; NSHARDS=${4:-1}
export PY=${PYTHON:-python} GPU ART=${GEOSTEERING_DT_ARTIFACTS:-artifacts}
mkdir -p "$ART/logs"
grep -v '^#' scripts/sim/runs.txt | grep -v '^$' | awk -v s="$SHARD" -v n="$NSHARDS" '(NR - 1) % n == s' |
while read -r line; do
  set -- $line
  v=dt; k=20; h=2; s=0; bpf=; bd=; ca=
  while [ $# -gt 0 ]; do case $1 in
    --variant) v=$2;; --context) k=$2;; --heads) h=$2;; --seed) s=$2;;
    --belief-target) [ "$2" = pf ] && bpf=_bpf;;
    --belief-vars) [ "$2" = basedip ] && bd=_bd;;
    --correction-aware) ca=$(awk -v x="$2" 'BEGIN { if (x > 0) printf "_ca%d", x * 100 + 0.5 }');;
  esac; shift; done
  name="${v}_K${k}_h${h}${bpf}${bd}${ca}_s${s}"          # as scripts/sim/02_train.py names its run
  [ -f "$ART/runs_sim/$name/meta.json" ] && continue
  echo "$name|$line"
done | xargs -P "$N" -I{} bash -c 'name="${1%%|*}"; args="${1#*|}"
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 $PY scripts/sim/02_train.py $args > "$ART/logs/$name.log" 2>&1
  echo "$(date +%H:%M) done $name: $(grep -o "best [0-9.]*" "$ART/logs/$name.log" | tail -1)"' _ {}
