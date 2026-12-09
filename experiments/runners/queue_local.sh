#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
LOGS="$REPO/results/local_logs"
QUEUE="$LOGS/queue.txt"
FINISHED="$LOGS/queue_done.txt"
LOG="$LOGS/queue_progress.txt"
WAIT_FOR="${WAIT_FOR:-}"
WAIT_IN="${WAIT_IN:-$LOGS/g_progress.txt}"
mkdir -p "$LOGS"
touch "$QUEUE" "$FINISHED"

note() { echo "$(date '+%F %T') $*" >> "$LOG"; }

if [ -n "$WAIT_FOR" ]; then
  until grep -q "$WAIT_FOR" "$WAIT_IN" 2>/dev/null; do sleep 60; done
fi
note "queue runner up"

while true; do
  line="$(grep -v '^#' "$QUEUE" | grep -v '^[[:space:]]*$' | head -1)"
  if [ -z "$line" ]; then sleep 60; continue; fi
  if [ "$line" = STOP ]; then note "STOP"; break; fi
  if [ "${line:0:1}" = "!" ]; then
    IFS='|' read -r label command <<< "${line:1}"
    note "start $label"
    if bash -c "$command" >> "$LOGS/$label.log" 2>&1; then status=ok; else status=failed; fi
    note "$label: $status"
    awk -v l="$line" '!d && $0 == l {d = 1; next} 1' "$QUEUE" > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
    echo "$(date '+%F %T')|$status|$line" >> "$FINISHED"
    [ "$status" = ok ] || { note "STOP after a failed step"; break; }
    continue
  fi
  IFS='|' read -r label root configs suite first trials tasks client <<< "$line"
  note "start $label"
  SERVER="${SERVER:-serve_tier2.py}" SUITE="$suite" FIRST_TRIAL="$first" TRIALS="$trials" \
    TASKS="${tasks:-0 1 2 3 4 5 6 7 8 9}" CLIENT_ARGS="$client" WORKERS="${WORKERS:-6}" \
    "$REPO/experiments/runners/run_pool_cells_args.sh" "$root" "$configs"
  note "$label: $(tail -1 "results/$root/cells.log")"
  awk -v l="$line" '!d && $0 == l {d = 1; next} 1' "$QUEUE" > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
  echo "$(date '+%F %T')|$line" >> "$FINISHED"
done
