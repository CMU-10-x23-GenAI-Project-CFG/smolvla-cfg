#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export GPUS="${GPUS:-0 1 2 3 4 5}" SLOTS="${SLOTS:-2}" TRIALS="${TRIALS:-20}" PORT_BASE="${PORT_BASE:-8000}"
ROOT="${ROOT:-pi05_d_place}"
experiments/runners/run_place_cells.sh "$ROOT" baseline,negative-step_w2
echo "$(date '+%F %T') PLACE DONE" >> "$REPO/results/$ROOT/cells.log"
