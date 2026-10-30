#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

NAME="${NAME:?set NAME}"
SUITE="${SUITE:-libero_cf_object}"
TRIALS="${TRIALS:-50}"
MODE="${MODE:-none}"
SCALE="${SCALE:-1.0}"
NULL="${NULL:-mask}"
SEED="${SEED:-7}"
JOBS="${JOBS:-6}"
SERVERS="${SERVERS:-3}"
PORT="${PORT:-8100}"

OUT="$REPO/results/$NAME"
[ -e "$OUT" ] && { echo "$OUT already exists"; exit 1; }
mkdir -p "$OUT"
echo "{\"suite\": \"$SUITE\", \"trials\": $TRIALS, \"mode\": \"$MODE\", \"scale\": $SCALE, \"null\": \"$NULL\", \"seed\": $SEED, \"commit\": \"$(git -C "$REPO" rev-parse HEAD)\"}" > "$OUT/run.json"

trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
for i in $(seq 0 $((SERVERS - 1))); do
  "$POLICY_PY" -m smolvla_cf.serve --port $((PORT + i)) --seed "$SEED" \
    --mode "$MODE" --scale "$SCALE" --null "$NULL" > "$OUT/server_$i.log" 2>&1 &
  until curl -sf "http://127.0.0.1:$((PORT + i))/healthz" >/dev/null; do sleep 2; done
done

NUM_TASKS=$("$SIM_PY" -c "from libero.libero import benchmark; print(benchmark.get_benchmark_dict()['$SUITE']().n_tasks)" | tail -1)
for task in $(seq 0 $((NUM_TASKS - 1))); do
  while [ "$(jobs -rp | wc -l)" -ge $((SERVERS + JOBS)) ]; do wait -n; done
  mkdir -p "$OUT/task_$task"
  (cd "$OUT/task_$task" && "$SIM_PY" "$REPO/scripts/main_cf_one_task.py" "$task" \
    --args.task_suite_name "$SUITE" --args.port $((PORT + task % SERVERS)) --args.resize_size 256 \
    --args.num_trials_per_task "$TRIALS" --args.seed "$SEED" > client.log 2>&1) &
done

while [ "$(jobs -rp | wc -l)" -gt "$SERVERS" ]; do wait -n; done
python3 "$REPO/scripts/summarize_run.py" "$OUT"
