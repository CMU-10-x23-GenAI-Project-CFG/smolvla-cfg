#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
LOGS="$REPO/results/local_logs"
QUEUE="${QUEUE:-$LOGS/queue_vast.txt}"
NAME="${NAME:-w0}"
LOG="$LOGS/queue_workers.txt"
FINISHED="$LOGS/queue_vast_done.txt"
mkdir -p "$LOGS"
touch "$QUEUE" "$FINISHED"

note() { echo "$(date '+%F %T') $NAME $*" >> "$LOG"; }

take() {
  (
    flock 9
    line="$(grep -v '^#' "$QUEUE" | grep -v '^[[:space:]]*$' | head -1)"
    [ -z "$line" ] && exit 0
    if [ "$line" != STOP ]; then
      awk -v l="$line" '!d && $0 == l {d = 1; next} 1' "$QUEUE" > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
    fi
    echo "$line"
  ) 9> "$QUEUE.lock"
}

note "up on gpu ${GPU:-0} ports ${PORT_BASE:-8000}"
while true; do
  line="$(take)"
  if [ -z "$line" ]; then sleep 30; continue; fi
  if [ "$line" = STOP ]; then note "STOP"; break; fi
  IFS='|' read -r label root configs suite first trials tasks client extra <<< "$line"
  note "start $label $configs ${extra:-}"
  env ${extra:-} SERVER="${SERVER:-serve_tier3.py}" SUITE="$suite" FIRST_TRIAL="$first" TRIALS="$trials" \
    TASKS="${tasks:-0 1 2 3 4 5 6 7 8 9}" CLIENT_ARGS="$client" WORKERS="${WORKERS:-6}" \
    "$REPO/experiments/runners/run_pool_cells_args.sh" "$root" "$configs"
  note "done $label $configs: $(grep -c ' ok ' "results/$root/cells.log") ok in root"
  echo "$(date '+%F %T')|$NAME|$line" >> "$FINISHED"
done
