#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
LOGS="$REPO/results/local_logs"
GPUS="${GPUS:-0 1 2 3 4 5 6 7}"
OPENPI="$REPO/third_party/libero-cf/openpi-cf"
mkdir -p "$LOGS"

note() { echo "$(date '+%F %T') $*" >> "$LOGS/vast_progress.txt"; }

if [ "${SKIP_CHECK:-0}" != 1 ]; then
  CUDA_VISIBLE_DEVICES="${GPUS%% *}" PYTHONPATH="$OPENPI/src" XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_FLAGS=--xla_gpu_autotune_level=0 HF_HUB_OFFLINE=1 "$OPENPI/.venv/bin/python" probes/verify_tier3.py \
    > "$LOGS/verify_tier2.log" 2>&1
  if ! grep -q "TIER2 OK" "$LOGS/verify_tier2.log"; then
    note "model check failed: $(tail -1 "$LOGS/verify_tier2.log")"
    exit 1
  fi
  note "model check ok"
fi

for g in $GPUS; do
  GPU="$g" PORT_BASE=$((8000 + 100 * g)) NAME="gpu$g" nohup setsid "$REPO/experiments/runners/queue_worker.sh" \
    > "$LOGS/worker_gpu$g.out" 2>&1 < /dev/null &
done
note "started workers on gpus $GPUS"
