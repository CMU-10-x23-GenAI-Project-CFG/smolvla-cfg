#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
OUT="$REPO/results/b0"
PY="$REPO/third_party/libero-cf/openpi-cf/.venv/bin/python"
SUMMARY="$OUT/summary.txt"
VA_GPU="${VA_GPU:-1}"
TEST_GPU="${TEST_GPU:-0}"
mkdir -p "$OUT"
export SERVER=serve_multi.py

while [ -n "${VA_WAIT_LOG:-}" ] && ! grep -q VA_DONE "$VA_WAIT_LOG"; do
  sleep 20
done
(
  cd policy_server
  export CUDA_VISIBLE_DEVICES="$TEST_GPU" PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src"
  "$PY" -m pytest -q -p no:cacheprovider tests/test_pi05_multi_model.py -k va_mix > "$OUT/test_pi05_va.log" 2>&1
  echo "test_pi05_va exit $? : $(tail -1 "$OUT/test_pi05_va.log")" >> "$SUMMARY"
)
: > "$OUT/vram_va.log"
(
  while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$VA_GPU" >> "$OUT/vram_va.log"
    sleep 5
  done
) &
sampler=$!
GPUS="$VA_GPU" SLOTS=1 TASKS=0 TRIALS=2 PORT_BASE=8600 experiments/runners/run_pi05_cells.sh b0/smoke_va va_w1.5
kill "$sampler" 2>/dev/null
echo "  va_w1.5 peak GPU memory (MiB): $(sort -n "$OUT/vram_va.log" | tail -1)" >> "$SUMMARY"
echo "smoke_va: ok=$(grep -c ' ok ' "$OUT/smoke_va/cells.log") failed=$(grep -cE 'exited|exception' "$OUT/smoke_va/cells.log")" >> "$SUMMARY"
echo "B0 VA DONE $(date '+%F %T')" >> "$SUMMARY"
