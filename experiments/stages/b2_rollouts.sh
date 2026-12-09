#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export GPUS="${GPUS:-0 1 2 3 4 5}"
SLOTS="${SLOTS:-3}"
SPATIAL="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14"

SLOTS="$SLOTS" TASKS="$SPATIAL" TRIALS=50 PORT_BASE=8300 SUITE=libero_cf_spatial experiments/runners/run_cells_v2.sh pi05_b2_cf_spatial \
  baseline,negative-step_w2
SLOTS="$SLOTS" TRIALS=50 PORT_BASE=8300 SUITE=libero_spatial experiments/runners/run_cells_v2.sh pi05_b2_libero_spatial baseline
SERVER=serve_multi.py SLOTS=2 TRIALS=50 PORT_BASE=8300 SUITE=libero_object experiments/runners/run_pi05_cells.sh pi05_b1_libero_object va_w1.5
echo "$(date '+%F %T') B2 ROLLOUTS DONE" >> "$REPO/results/pi05_b2_cf_spatial/cells.log"
