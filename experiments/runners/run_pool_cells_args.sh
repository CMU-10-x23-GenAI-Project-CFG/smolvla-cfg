#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CF="$REPO/third_party/libero-cf"
OPENPI="$CF/openpi-cf"
SIM_PY="$REPO/envs/sim/.venv/bin/python"
SERVER="$REPO/policy_server/pi05_cf/${SERVER:-serve_pool.py}"
ROOT="$1"
CONFIGS="$2"
GPU="${GPU:-0}"
WORKERS="${WORKERS:-4}"
TRIALS="${TRIALS:-10}"
FIRST_TRIAL="${FIRST_TRIAL:-0}"
TASKS="${TASKS:-0 1 2 3 4 5 6 7 8 9}"
SUITE="${SUITE:-libero_cf_object}"
PORT_BASE="${PORT_BASE:-8000}"
MIN_FREE_MB="${MIN_FREE_MB:-4000}"
OUT="$REPO/results/$ROOT"
mkdir -p "$OUT"

configs=(${CONFIGS//,/ })
declare -A port_of
jobs=()
for i in "${!configs[@]}"; do
  config="${configs[$i]}"
  null="${config%_w*}"; scale="${config##*_w}"
  [ "$config" = baseline ] && null=none && scale=1
  port_of[$config]=$((PORT_BASE + i))
  jobs+=("$((PORT_BASE + i)):$null:$scale")
done

pending=0
cell_name() {
  local id="${1%%:*}" object=""
  [ "$id" != "$1" ] && object="${1#*:}"
  echo "attempt_t$(printf '%02d' "$id")${object:+_$object}"
}

for task in $TASKS; do
  for config in "${configs[@]}"; do
    log="$OUT/$config/$(cell_name "$task")/client.log"
    { [ -f "$log" ] && grep -q "Final results for task" "$log"; } || pending=$((pending + 1))
  done
done
if [ "$pending" = 0 ]; then
  echo "$(date '+%F %T') NOTHING TO DO configs=$CONFIGS suite=$SUITE" >> "$OUT/cells.log"
  exit 0
fi

(cd "$OUT" && CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$OPENPI/src" XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_FLAGS=--xla_gpu_autotune_level=0 HF_HUB_OFFLINE=1 exec "$OPENPI/.venv/bin/python" "$SERVER" \
  --jobs "${jobs[@]}") >> "$OUT/server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null; pkill -P $$ 2>/dev/null' EXIT

cell() {
  config="$1"; task="${2%%:*}"
  name="$(cell_name "$2")"
  instruct=()
  [ "$task" != "$2" ] && instruct=(--instruct "${2#*:}")
  out="$OUT/$config/$name"
  log="$out/client.log"
  if [ -f "$log" ] && grep -q "Final results for task" "$log"; then
    return 0
  fi
  kill -0 "$server" 2>/dev/null || return 1
  while [ "$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)" -lt "$MIN_FREE_MB" ]; do
    echo "$(date '+%F %T') waiting for memory before $config $name" >> "$OUT/cells.log"
    sleep 60
  done
  rm -rf "$out"; mkdir -p "$out"
  echo "$(date '+%F %T') gpu=$GPU config=$config task=$task trials=$FIRST_TRIAL-$TRIALS suite=$SUITE pool=$WORKERS" > "$out/cell.txt"
  (cd "$out" && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$GPU" \
    PYTHONPATH="$CF" LIBERO_CONFIG_PATH="$REPO/.libero" exec "$SIM_PY" -X faulthandler "$REPO/eval/cf_client.py" \
    --suite "$SUITE" --port "${port_of[$config]}" --resize 256 --trials "$TRIALS" --first-trial "$FIRST_TRIAL" \
    --task-id "$task" "${instruct[@]}" ${CLIENT_ARGS:-}) > "$log" 2>&1 &
  client=$!
  start=$(date +%s)
  status=""
  while [ -z "$status" ]; do
    sleep 10
    if grep -q "Final results for task" "$log"; then sleep 3; status=ok
    elif ! kill -0 "$server" 2>/dev/null; then status="server exited"
    elif ! kill -0 "$client" 2>/dev/null; then
      grep -q "Final results for task" "$log" && status=ok || status="client exited"
    fi
  done
  kill "$client" 2>/dev/null; sleep 2; kill -9 "$client" 2>/dev/null
  wait "$client" 2>/dev/null
  minutes=$(( ($(date +%s) - start) / 60 ))
  echo "$(date '+%F %T') $status after ${minutes} min" >> "$out/cell.txt"
  echo "$(date '+%F %T') $config ${name#attempt_} $status ${minutes}min" >> "$OUT/cells.log"
}

cells=()
for task in $TASKS; do
  for config in "${configs[@]}"; do
    cells+=("$config $task")
  done
done
echo "$(date '+%F %T') START ${#cells[@]} cells ($pending pending) configs=$CONFIGS tasks=$TASKS trials=$FIRST_TRIAL-$TRIALS suite=$SUITE workers=$WORKERS" >> "$OUT/cells.log"

for w in $(seq 0 $((WORKERS - 1))); do
  (
    for i in $(seq "$w" "$WORKERS" $((${#cells[@]} - 1))); do
      set -- ${cells[$i]}
      cell "$1" "$2"
    done
  ) &
done
wait $(jobs -p | grep -v "^$server$")
kill -0 "$server" 2>/dev/null && ending=FINISHED || ending="SERVER EXITED"
kill "$server" 2>/dev/null; sleep 3; kill -9 "$server" 2>/dev/null
echo "$(date '+%F %T') $ending" >> "$OUT/cells.log"
