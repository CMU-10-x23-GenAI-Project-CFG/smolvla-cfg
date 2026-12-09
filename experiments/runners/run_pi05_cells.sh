#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CF="$REPO/third_party/libero-cf"
OPENPI="$CF/openpi-cf"
SIM_PY="$REPO/envs/sim/.venv/bin/python"
SERVER="$REPO/policy_server/pi05_cf/${SERVER:-serve_cfgpp.py}"
ROOT="$1"
CONFIGS="$2"
GPUS="${GPUS:-0}"
SLOTS="${SLOTS:-2}"
TRIALS="${TRIALS:-10}"
TASKS="${TASKS:-0 1 2 3 4 5 6 7 8 9}"
SUITE="${SUITE:-libero_cf_object}"
OUT="$REPO/results/$ROOT"
JOB_PORTS=0
if [ -n "${SLURM_JOB_ID:-}" ]; then
  JOB_PORTS=$((2000 + (SLURM_JOB_ID % 1000) * 50))
  sleep $(( (${PORT_BASE:-8000} - 8000) * 2 ))
fi
mkdir -p "$OUT"

cell() {
  config="$1"; task="$2"; gpu="$3"; port="$4"
  out="$OUT/$config/attempt_t$(printf '%02d' "$task")"
  log="$out/client.log"
  if [ -f "$log" ] && grep -q "Final results for task" "$log"; then
    return 0
  fi
  rm -rf "$out"; mkdir -p "$out"
  null="${config%_w*}"; scale="${config##*_w}"
  [ "$config" = baseline ] && null=none && scale=1
  echo "$(date '+%F %T') gpu=$gpu config=$config null=$null scale=$scale task=$task trials=$TRIALS suite=$SUITE" > "$out/cell.txt"
  (cd "$out" && CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$OPENPI/src" XLA_PYTHON_CLIENT_PREALLOCATE=false \
    HF_HUB_OFFLINE=1 exec "$OPENPI/.venv/bin/python" "$SERVER" --jobs "$port:$null:$scale") > "$out/server.log" 2>&1 &
  server=$!
  (cd "$out" && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${EGL_ID:-$gpu}" \
    PYTHONPATH="$CF" LIBERO_CONFIG_PATH="$REPO/.libero" exec "$SIM_PY" -X faulthandler "$CF/eval/main_cf.py" \
    --args.task_suite_name "$SUITE" --args.port "$port" --args.resize_size 256 \
    --args.num_trials_per_task "$TRIALS" --args.starting_task_id "$task") > "$log" 2>&1 &
  client=$!
  start=$(date +%s)
  status=""
  while [ -z "$status" ]; do
    sleep 10
    if grep -q "Final results for task" "$log"; then sleep 3; status=ok
    elif ! kill -0 "$server" 2>/dev/null; then status="server exited"
    elif ! kill -0 "$client" 2>/dev/null; then status="client exited"
    elif grep -q "Caught exception" "$log"; then status="caught exception"
    fi
  done
  kill "$client" "$server" 2>/dev/null; sleep 2; kill -9 "$client" "$server" 2>/dev/null
  wait "$client" "$server" 2>/dev/null
  minutes=$(( ($(date +%s) - start) / 60 ))
  echo "$(date '+%F %T') $status after ${minutes} min" >> "$out/cell.txt"
  echo "$(date '+%F %T') $config t$(printf '%02d' "$task") gpu=$gpu $status ${minutes}min" >> "$OUT/cells.log"
}

cells=()
for task in $TASKS; do
  for config in ${CONFIGS//,/ }; do
    cells+=("$config $task")
  done
done

workers=()
for gpu in $GPUS; do
  for slot in $(seq 1 "$SLOTS"); do
    workers+=("$gpu")
  done
done
n=${#workers[@]}
echo "$(date '+%F %T') START ${#cells[@]} cells configs=$CONFIGS tasks=$TASKS trials=$TRIALS suite=$SUITE workers=$n" >> "$OUT/cells.log"

for w in $(seq 0 $((n - 1))); do
  (
    for i in $(seq "$w" "$n" $((${#cells[@]} - 1))); do
      set -- ${cells[$i]}
      cell "$1" "$2" "${workers[$w]}" $((${PORT_BASE:-8000} + JOB_PORTS + w))
    done
  ) &
done
wait
echo "$(date '+%F %T') FINISHED" >> "$OUT/cells.log"
