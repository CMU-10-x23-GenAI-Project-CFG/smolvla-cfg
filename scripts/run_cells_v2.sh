#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CF="$REPO/third_party/libero-cf"
OPENPI="$CF/openpi-cf"
SIM_PY="$REPO/envs/sim/.venv/bin/python"
SERVER="$REPO/policy_server/pi05_cf/${SERVER:-serve_multi.py}"
ROOT="$1"
CONFIGS="$2"
GPUS="${GPUS:-0}"
SLOTS="${SLOTS:-2}"
TRIALS="${TRIALS:-10}"
FIRST_TRIAL="${FIRST_TRIAL:-0}"
TASKS="${TASKS:-0 1 2 3 4 5 6 7 8 9}"
PAIRS="${PAIRS:-$TASKS}"
SUITE="${SUITE:-libero_cf_object}"
PORT_BASE="${PORT_BASE:-8000}"
OUT="$REPO/results/$ROOT"
mkdir -p "$OUT"

cell() {
  config="$1"; pair="$2"; gpu="$3"; port="$4"
  task="${pair%%:*}"; object=""
  [ "$pair" != "$task" ] && object="${pair#*:}"
  name="attempt_t$(printf '%02d' "$task")${object:+_$object}"
  out="$OUT/$config/$name"
  log="$out/client.log"
  if [ -f "$log" ] && grep -q "Final results for task" "$log"; then
    return 0
  fi
  rm -rf "$out"; mkdir -p "$out"
  null="${config%_w*}"; scale="${config##*_w}"
  [ "$config" = baseline ] && null=none && scale=1
  extra=()
  [ -n "$object" ] && extra+=(--instruct "$object")
  case "$null" in
    did-step|objev-step) extra+=(--empty-render) ;;
    segmask-step) extra+=(--patches) ;;
  esac
  echo "$(date '+%F %T') gpu=$gpu config=$config null=$null scale=$scale task=$task object=${object:-default} trials=$FIRST_TRIAL-$TRIALS suite=$SUITE" > "$out/cell.txt"
  (cd "$out" && CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$OPENPI/src" XLA_PYTHON_CLIENT_PREALLOCATE=false \
    HF_HUB_OFFLINE=1 exec "$OPENPI/.venv/bin/python" "$SERVER" --jobs "$port:$null:$scale") > "$out/server.log" 2>&1 &
  server=$!
  (cd "$out" && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${EGL_ID:-$gpu}" \
    PYTHONPATH="$CF" LIBERO_CONFIG_PATH="$REPO/.libero" exec "$SIM_PY" -X faulthandler "$REPO/eval/cf_client.py" \
    --suite "$SUITE" --port "$port" --resize 256 --trials "$TRIALS" --first-trial "$FIRST_TRIAL" \
    --task-id "$task" "${extra[@]}") > "$log" 2>&1 &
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
  vram=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | grep "^$server," | cut -d' ' -f2-)
  kill "$client" "$server" 2>/dev/null; sleep 2; kill -9 "$client" "$server" 2>/dev/null
  wait "$client" "$server" 2>/dev/null
  minutes=$(( ($(date +%s) - start) / 60 ))
  echo "$(date '+%F %T') $status after ${minutes} min, vram ${vram:-unknown}" >> "$out/cell.txt"
  echo "$(date '+%F %T') $config ${name#attempt_} gpu=$gpu $status ${minutes}min" >> "$OUT/cells.log"
}

cells=()
for pair in $PAIRS; do
  for config in ${CONFIGS//,/ }; do
    cells+=("$config $pair")
  done
done

workers=()
for gpu in $GPUS; do
  for slot in $(seq 1 "$SLOTS"); do
    workers+=("$gpu")
  done
done
n=${#workers[@]}
echo "$(date '+%F %T') START ${#cells[@]} cells configs=$CONFIGS pairs=$PAIRS trials=$FIRST_TRIAL-$TRIALS suite=$SUITE workers=$n" >> "$OUT/cells.log"

for w in $(seq 0 $((n - 1))); do
  (
    for i in $(seq "$w" "$n" $((${#cells[@]} - 1))); do
      set -- ${cells[$i]}
      cell "$1" "$2" "${workers[$w]}" $((PORT_BASE + w))
    done
  ) &
done
wait
echo "$(date '+%F %T') FINISHED" >> "$OUT/cells.log"
