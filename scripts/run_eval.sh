#!/usr/bin/env bash
# Serve SmolVLA and run the unmodified libero-cf evaluator (eval/main_cf.py) on a whole suite.
#   NAME=b0_cf_object SUITE=libero_cf_object scripts/run_eval.sh
#   NAME=cag_w2_cf_object SUITE=libero_cf_object MODE=cag-action SCALE=2.0 scripts/run_eval.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

NAME="${NAME:?set NAME}"
SUITE="${SUITE:-libero_cf_object}"
TRIALS="${TRIALS:-50}"            # upstream default
MODE="${MODE:-none}"
SCALE="${SCALE:-1.0}"
NULL="${NULL:-mask}"
PORT="${PORT:-8000}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-7}"                 # upstream main_cf.py default; also seeds the server's noise stream
OUT="$REPO/results/$NAME"
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"

cat > "$OUT/run.json" <<JSON
{"name": "$NAME", "suite": "$SUITE", "trials_per_task": $TRIALS, "mode": "$MODE", "scale": $SCALE,
 "null": "$NULL", "seed": $SEED, "device": "$DEVICE", "started": "$(date -Is)",
 "repo_sha": "$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo none)",
 "libero_cf_sha": "$(git -C "$CF" rev-parse HEAD)"}
JSON

"$POLICY_PY" -m smolvla_cf.serve --port "$PORT" --device "$DEVICE" --seed "$SEED" \
  --mode "$MODE" --scale "$SCALE" --null "$NULL" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -20 "$OUT/server.log"; exit 1; }
  sleep 2
done

cd "$OUT"
"$SIM_PY" "$CF/eval/main_cf.py" --args.task_suite_name "$SUITE" --args.port "$PORT" \
  --args.resize_size 256 --args.num_trials_per_task "$TRIALS" --args.seed "$SEED" > client.log 2>&1
grep -E "Total (success|touch)" client.log | sed -E "s/.*INFO - //" || true
echo "done: $OUT"
