#!/usr/bin/env bash
set -o pipefail
cd "$(dirname "$0")/../.." || exit 1
N=${1:-4}; GPU=${2:-0}; SHARD=${3:-0}; NSHARDS=${4:-1}
export PY=${PYTHON:-python} GPU ART=${GEOSTEERING_DT_ARTIFACTS:-artifacts} TRAIN_ARGS=${TRAIN_ARGS:-}
mkdir -p "$ART/logs" || exit 1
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
  name="${v}_K${k}_h${h}${bpf}${bd}${ca}_s${s}"
  [ -f "$ART/runs_sim/$name/meta.json" ] && continue
  echo "$name|$line"
done | xargs -P "$N" -I{} bash -c 'name="${1%%|*}"; args="${1#*|}"
  [ -n "$name" ] || exit 0
  if CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 "$PY" scripts/sim/01_train.py $args $TRAIN_ARGS > "$ART/logs/$name.log" 2>&1; then
    :
  else
    status=$?
    echo "failed $name (exit $status); see $ART/logs/$name.log" >&2
    exit "$status"
  fi
  echo "$(date +%H:%M) done $name: $(grep -o "best [0-9.]*" "$ART/logs/$name.log" | tail -1)"' _ {}
