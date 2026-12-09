#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
GPUS=(${GPUS:-7})
PROBE="$REPO/results/pi05_probe"
OUT="$PROBE/transplant"
PY="$REPO/third_party/libero-cf/openpi-cf/.venv/bin/python"
n=${#GPUS[@]}
mkdir -p "$OUT/logs"
export PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src" XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1

shards() {
  action="$1"; shift
  for s in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES="${GPUS[$s]}" "$PY" "$REPO/probes/probe_transplant.py" "$action" --shard "$s/$n" "$@" \
      > "$OUT/logs/${action}_$s.log" 2>&1 &
  done
  wait
}

if [ ! -f "$OUT/maps.npz" ]; then
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" "$REPO/probes/probe_transplant.py" fit > "$OUT/logs/fit.log" 2>&1
fi
echo "$(date '+%F %T') maps: $(ls "$OUT"/maps.npz 2>/dev/null | wc -l)" >> "$OUT/logs/progress.txt"
shards bind
echo "$(date '+%F %T') bind: $(ls "$OUT/bind" | wc -l) files" >> "$OUT/logs/progress.txt"
shards swap "$@"
echo "$(date '+%F %T') swap: $(ls "$OUT/swap" | wc -l) files" >> "$OUT/logs/progress.txt"
CUDA_VISIBLE_DEVICES= "$PY" "$REPO/probes/probe_transplant_report.py" > "$OUT/report.md" 2> "$OUT/logs/report.log"
echo "$(date '+%F %T') TRANSPLANT DONE" >> "$OUT/logs/progress.txt"
