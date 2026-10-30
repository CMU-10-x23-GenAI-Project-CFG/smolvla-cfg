#!/usr/bin/env bash
# End-to-end check: SmolVLA server + unmodified libero-cf evaluator, one episode of one task.
# CPU-only by default (no GPU use):  scripts/smoke_test.sh
# On GPU:                            DEVICE=cuda MUJOCO_GL=egl scripts/smoke_test.sh
set -euo pipefail
DEVICE="${DEVICE:-cpu}"
if [ "$DEVICE" = cpu ]; then export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa; fi
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

PORT="${PORT:-8765}"
SUITE="${SUITE:-libero_cf_object}"
TASK="${TASK:-0}"
MODE="${MODE:-none}"
SCALE="${SCALE:-1.0}"
OUT="$REPO/results/smoke/$(date +%Y%m%d-%H%M%S)-$SUITE-t$TASK-$MODE-w$SCALE"
mkdir -p "$OUT"

"$POLICY_PY" -m smolvla_cf.serve --port "$PORT" --device "$DEVICE" --mode "$MODE" --scale "$SCALE" \
  > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -20 "$OUT/server.log"; exit 1; }
  sleep 2
done

# main_cf.py runs tasks starting_task_id..end; one trial of the chosen task is enough for a smoke test,
# so stop after the first episode summary is printed.
cd "$OUT"
"$SIM_PY" "$CF/eval/main_cf.py" --args.task_suite_name "$SUITE" --args.port "$PORT" \
  --args.resize_size 256 --args.num_trials_per_task 1 --args.starting_task_id "$TASK" \
  > client.log 2>&1 &
CLIENT=$!
trap 'kill $SERVER $CLIENT 2>/dev/null || true' EXIT
until grep -q "Final results for task" client.log 2>/dev/null; do
  kill -0 $CLIENT 2>/dev/null || break
  sleep 5
done
kill $CLIENT 2>/dev/null || true
grep -E "Task description|Success:|touch rate|success rate|Caught exception" client.log | sed -E "s/.*INFO - //"
echo "logs: $OUT"
