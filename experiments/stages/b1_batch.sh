#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
SLOTS="${SLOTS:-3}"
TRIALS="${TRIALS:-50}"
CF_GPUS="${CF_GPUS:-0 1 2 3 4}"
STD_GPUS="${STD_GPUS:-5 6 7}"
ALL_GPUS="$CF_GPUS $STD_GPUS"
CF_ROOT="${CF_ROOT:-pi05_b1_cf_object}"
STD_ROOT="${STD_ROOT:-pi05_b1_libero_object}"
export SERVER=serve_multi.py TRIALS

GPUS="$CF_GPUS" SLOTS="$SLOTS" PORT_BASE=8000 SUITE=libero_cf_object experiments/runners/run_pi05_cells.sh "$CF_ROOT" \
  baseline,negative-step_w2,absentsame1-step_w2,absentsame2-step_w2,absentother1-step_w2,absentother2-step_w2,oov-step_w2,negation_w1,baseline20_w1,negative-gate_w3,opgmask_w2 &
GPUS="$STD_GPUS" SLOTS="$SLOTS" PORT_BASE=8100 SUITE=libero_object experiments/runners/run_pi05_cells.sh "$STD_ROOT" \
  baseline,swapsame1_w1,swapsame2_w1,swapother1_w1,swapother2_w1,negative-gate_w3,opgmask_w2 &
wait
echo "$(date '+%F %T') B1 PHASE 1 DONE" >> "$REPO/results/$CF_ROOT/cells.log"
first="${CF_GPUS%% *}"
VA_GPU="$first" TEST_GPU="$first" experiments/stages/b0_va.sh
if grep -q "test_pi05_va exit 0" "$REPO/results/b0/summary.txt" && grep -q "smoke_va: ok=1 failed=0" "$REPO/results/b0/summary.txt"; then
  GPUS="$ALL_GPUS" SLOTS=1 PORT_BASE=8200 SUITE=libero_cf_object experiments/runners/run_pi05_cells.sh "$CF_ROOT" va_w1.5
else
  echo "$(date '+%F %T') VA checks failed, va_w1.5 not run" >> "$REPO/results/$CF_ROOT/cells.log"
fi
echo "$(date '+%F %T') B1 DONE" >> "$REPO/results/$CF_ROOT/cells.log"
