#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CF="$REPO/third_party/libero-cf"
OPENPI="$CF/openpi-cf"
SIM_PY="$REPO/envs/sim/.venv/bin/python"
SERVER="$REPO/policy_server/pi05_cf/${SERVER:-serve_multi.py}"
ROOT="$1"
CONFIGS="$2"
SPEC="${SPEC:-$REPO/policy_server/pi05_cf/place_v1.json}"
KINDS="${KINDS:-sweep swap}"
GPUS="${GPUS:-0}"
SLOTS="${SLOTS:-3}"
TRIALS="${TRIALS:-20}"
FIRST_TRIAL="${FIRST_TRIAL:-0}"
SUITE="${SUITE:-libero_cf_object}"
PORT_BASE="${PORT_BASE:-8000}"
OUT="$REPO/results/$ROOT"
mkdir -p "$OUT"

mapfile -t SPECS < <(KINDS="$KINDS" python3 - "$SPEC" <<'PY'
import json, os, sys
kinds = os.environ["KINDS"].split()
for cell in json.load(open(sys.argv[1]))["cells"]:
    if cell["kind"] not in kinds:
        continue
    args = [f"--place {name}:{xy[0]},{xy[1]}" for name, xy in cell["place"].items()]
    args += [f"--swap {a}:{b}" for a, b in cell["swap"]]
    print(cell["task_id"], cell["object"].replace(" ", "_"), cell["tag"], *args)
PY
)

cell() {
  config="$1"; gpu="$2"; port="$3"; task="$4"; object="$5"; tag="$6"; shift 6
  name="attempt_t$(printf '%02d' "$task")_${object}@${tag}"
  out="$OUT/$config/$name"
  log="$out/client.log"
  if [ -f "$log" ] && grep -q "Final results for task" "$log"; then
    return 0
  fi
  rm -rf "$out"; mkdir -p "$out"
  null="${config%_w*}"; scale="${config##*_w}"
  [ "$config" = baseline ] && null=none && scale=1
  echo "$(date '+%F %T') gpu=$gpu config=$config null=$null scale=$scale task=$task object=$object tag=$tag place=$* trials=$FIRST_TRIAL-$TRIALS" > "$out/cell.txt"
  (cd "$out" && CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$OPENPI/src" XLA_PYTHON_CLIENT_PREALLOCATE=false \
    HF_HUB_OFFLINE=1 exec "$OPENPI/.venv/bin/python" "$SERVER" --jobs "$port:$null:$scale") > "$out/server.log" 2>&1 &
  server=$!
  (cd "$out" && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${EGL_ID:-$gpu}" \
    PYTHONPATH="$CF" LIBERO_CONFIG_PATH="$REPO/.libero" exec "$SIM_PY" -X faulthandler "$REPO/eval/cf_client_place.py" \
    --suite "$SUITE" --port "$port" --resize 256 --trials "$TRIALS" --first-trial "$FIRST_TRIAL" \
    --task-id "$task" --instruct "$object" "$@") > "$log" 2>&1 &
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
  kill "$client" "$server" 2>/dev/null; sleep 2; kill -9 "$client" "$server" 2>/dev/null
  wait "$client" "$server" 2>/dev/null
  minutes=$(( ($(date +%s) - start) / 60 ))
  echo "$(date '+%F %T') $status after ${minutes} min" >> "$out/cell.txt"
  echo "$(date '+%F %T') $config ${name#attempt_} gpu=$gpu $status ${minutes}min" >> "$OUT/cells.log"
}

cells=()
for spec in "${SPECS[@]}"; do
  for config in ${CONFIGS//,/ }; do
    cells+=("$config $spec")
  done
done

workers=()
for gpu in $GPUS; do
  for slot in $(seq 1 "$SLOTS"); do
    workers+=("$gpu")
  done
done
n=${#workers[@]}
echo "$(date '+%F %T') START ${#cells[@]} cells configs=$CONFIGS kinds=$KINDS trials=$FIRST_TRIAL-$TRIALS workers=$n" >> "$OUT/cells.log"

for w in $(seq 0 $((n - 1))); do
  (
    for i in $(seq "$w" "$n" $((${#cells[@]} - 1))); do
      set -- ${cells[$i]}
      config="$1"; shift
      cell "$config" "${workers[$w]}" $((PORT_BASE + w)) "$@"
    done
  ) &
done
wait
echo "$(date '+%F %T') FINISHED" >> "$OUT/cells.log"
