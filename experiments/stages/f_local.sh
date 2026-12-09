#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
LOG="$REPO/results/local_logs/f_progress.txt"
RUN="$REPO/experiments/runners/run_pool_cells.sh"
SPATIAL="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14"
export WORKERS="${WORKERS:-6}"
mkdir -p "$REPO/results/local_logs"

note() { echo "$(date '+%F %T') $*" >> "$LOG"; }

for stage in "$@"; do
  case "$stage" in
    a)
      TRIALS=10 SUITE=libero_cf_object "$RUN" pi05_f_screen \
        s.gen.L11.gate_w2,s.gen.L11.gate_w4,s.gen.L11.gate_w6,s.neg.L11.gate_w1.5,s.neg.L11.gate_w3,s.neg.L5.gate_w2,s.neg.L8.gate_w2
      note "a: $(tail -1 results/pi05_f_screen/cells.log)" ;;
    b)
      chosen="$(python3 analysis/pi05/select_f.py 2>> "$LOG")"
      note "b: chosen $chosen"
      [ -z "$chosen" ] && { note "b: nothing chosen, stopping"; exit 1; }
      echo "$chosen" > results/local_logs/f_chosen.txt
      FIRST_TRIAL=10 TRIALS=50 SUITE=libero_cf_object "$RUN" pi05_f_cf "$chosen"
      note "b cf: $(tail -1 results/pi05_f_cf/cells.log)"
      TRIALS=50 SUITE=libero_object "$RUN" pi05_f_std "$chosen"
      note "b std: $(tail -1 results/pi05_f_std/cells.log)" ;;
    c)
      free="$(cut -d, -f1 results/local_logs/f_chosen.txt)"
      TRIALS=20 SUITE=libero_cf_spatial TASKS="$SPATIAL" "$RUN" pi05_f_spatial "s.neg.L11.gate_w2,$free"
      note "c cf: $(tail -1 results/pi05_f_spatial/cells.log)"
      TRIALS=20 SUITE=libero_spatial "$RUN" pi05_f_spatial_std "s.neg.L11.gate_w2,$free"
      note "c std: $(tail -1 results/pi05_f_spatial_std/cells.log)" ;;
    c2)
      free="$(cut -d, -f1 results/local_logs/f_chosen.txt)"
      FIRST_TRIAL=20 TRIALS=50 SUITE=libero_cf_spatial TASKS="$SPATIAL" "$RUN" pi05_f_spatial_rest "s.neg.L11.gate_w2,$free"
      note "c2: $(tail -1 results/pi05_f_spatial_rest/cells.log)" ;;
    d)
      TRIALS=10 SUITE=libero_cf_object "$RUN" pi05_f_screen spotmean-step_w2,spotcentroid-step_w2
      note "d: $(tail -1 results/pi05_f_screen/cells.log)" ;;
  esac
done
note "DONE $*"
