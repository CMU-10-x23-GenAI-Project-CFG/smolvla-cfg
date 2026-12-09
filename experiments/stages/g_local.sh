#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
LOG="$REPO/results/local_logs/g_progress.txt"
RUN="$REPO/experiments/runners/run_pool_cells.sh"
export WORKERS="${WORKERS:-6}" SERVER=serve_combo.py TRIALS=10 SUITE=libero_cf_object
WAIT_FOR="${WAIT_FOR:-}"

note() { echo "$(date '+%F %T') $*" >> "$LOG"; }

if [ -n "$WAIT_FOR" ]; then
  until grep -q "$WAIT_FOR" "$REPO/results/local_logs/f_progress.txt" 2>/dev/null; do sleep 60; done
fi
OPENPI="$REPO/third_party/libero-cf/openpi-cf"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$OPENPI/src" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_autotune_level=0 \
  HF_HUB_OFFLINE=1 "$OPENPI/.venv/bin/python" probes/verify_fast.py > results/local_logs/verify_fast.log 2>&1
if grep -q "FAST OK" results/local_logs/verify_fast.log; then export STEER_FAST=1; fi
note "fast path: ${STEER_FAST:-0} ($(tail -2 results/local_logs/verify_fast.log | head -1))"
free="$(cut -d, -f1 results/local_logs/f_chosen.txt)"
scale="${free##*_w}"
gen="s.gen.L11.gate"

for stage in "$@"; do
  case "$stage" in
    1) configs="s.neg.L11.gate_w2,s.neg.L11.gate.hyb125_w2,s.neg.L11.gate.hyb150_w2,s.neg.L11.gate.hyb200_w2,s.self.L11.gate_w2,s.adapt.L11.gate_w1" ;;
    2) configs="s.neg.L11.rel15_w2,s.neg.L11.rel10_w2,s.neg.L11.first6_w2,s.neg.L11.first9_w2" ;;
    3) configs="s.neg.L11.gate.hybpp75_w2,s.neg.L11.gate.hybpp100_w2,s.neg.L11.gate.hybint200_w2,s.neg.L11.gate.hybint300_w2" ;;
    4) configs="$gen.hyb150.vplain_w$scale,$gen.hyb200.vplain_w$scale,$gen.hyb150.vgen_w$scale,s.neg.L11.gate.hyb150.vplain_w2" ;;
    *) continue ;;
  esac
  "$RUN" pi05_g_screen "$configs"
  note "$stage: $(tail -1 results/pi05_g_screen/cells.log)"
done
note "DONE $*"
