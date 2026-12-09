#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
GPUS="${GPUS:-0 1 2 3 4 5 6 7}"
SLOTS="${SLOTS:-3}"
PAIRS="$(python3 - <<'PY'
import json
matrix = json.load(open("policy_server/pi05_cf/controls_v2.json"))["matrix"]
print(" ".join(f"{m['task_id']}:{m['object'].replace(' ', '_')}" for m in matrix if not m["existing"]))
PY
)"
export PAIRS GPUS SLOTS
TRIALS=20 PORT_BASE=8000 experiments/runners/run_cells_v2.sh pi05_b3_matrix baseline,negative-step_w2
FIRST_TRIAL=20 TRIALS=30 PORT_BASE=8000 experiments/runners/run_cells_v2.sh pi05_b3_support baseline
echo "$(date '+%F %T') B3 DONE" >> "$REPO/results/pi05_b3_matrix/cells.log"
