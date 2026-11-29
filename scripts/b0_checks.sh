#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
OUT="$REPO/results/b0"
PY="$REPO/third_party/libero-cf/openpi-cf/.venv/bin/python"
SUMMARY="$OUT/summary.txt"
mkdir -p "$OUT"
: > "$SUMMARY"
export SERVER=serve_multi.py

(
  while true; do
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sed "s/^/$(date '+%T') /" >> "$OUT/vram.log"
    sleep 5
  done
) &
sampler=$!

model_test() {
  (
    cd policy_server
    export CUDA_VISIBLE_DEVICES="${GPUS[0]}" PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src"
    "$PY" -m pytest -q -p no:cacheprovider "tests/$1.py" "${@:3}" > "$OUT/$2.log" 2>&1
    echo "$2 exit $? : $(tail -1 "$OUT/$2.log")" >> "$SUMMARY"
  )
}

peak() {
  awk -F'[ ,]+' -v g="$1" '$2 == g && $3 > m {m = $3} END {print m}' "$2"
}

(
  for file in test_controls_v2 test_pi05_multi_math test_kv_tools test_pi05_cfgpp test_pi05_absent; do
    model_test "$file" "$file"
  done
  model_test test_pi05_multi_model test_pi05_multi_model -k "not va_mix"
) &
tests=$!

aa() {
  GPUS="${GPUS[1]}" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8100 scripts/run_pi05_cells.sh "b0/aa$1_1" baseline,negative-step_w2 &
  first=$!
  GPUS="${GPUS[2]}" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8200 scripts/run_pi05_cells.sh "b0/aa$1_2" baseline,negative-step_w2 &
  wait "$first" $!
  python3 scripts/aa_check.py "results/b0/aa$1_1" "results/b0/aa$1_2" > "$OUT/aa$1.txt" 2>&1
  code=$?
  echo "A/A$1 exit $code : $(tail -1 "$OUT/aa$1.txt")" >> "$SUMMARY"
  return $code
}

VRAM_CONFIGS=(baseline negative-step_w2 did-step_w2 spotmean-step_w2 selfneg-step_w2)
: > "$OUT/vram_map.txt"
cells=()
for i in 0 1 2 3 4; do
  gpu="${GPUS[$((i + 3))]}"
  echo "$gpu ${VRAM_CONFIGS[$i]}" >> "$OUT/vram_map.txt"
  GPUS="$gpu" SLOTS=1 PAIRS=0 TRIALS=1 PORT_BASE=$((8900 + 10 * i)) scripts/run_cells_v2.sh b0/vram "${VRAM_CONFIGS[$i]}" &
  cells+=($!)
done

if ! aa ""; then
  export XLA_FLAGS=--xla_gpu_autotune_level=0
  aa _noautotune
  echo "XLA_FLAGS=$XLA_FLAGS for the smoke runs" >> "$SUMMARY"
fi
wait "${cells[@]}"
cp "$OUT/vram.log" "$OUT/vram_single.log"
echo "peak GPU memory with one server and one client per GPU (MiB):" >> "$SUMMARY"
while read -r gpu config; do
  echo "  $config: $(peak "$gpu" "$OUT/vram_single.log")" >> "$SUMMARY"
done < "$OUT/vram_map.txt"

rest="${GPUS[*]:3}"
smoke=()
GPUS="$rest" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8300 scripts/run_pi05_cells.sh b0/smoke_cf_object \
  absentsame1-step_w2,absentsame2-step_w2,absentother1-step_w2,absentother2-step_w2,oov-step_w2,negation_w1,baseline20_w1,negative-gate_w3,opgmask_w2 &
smoke+=($!)
GPUS="${GPUS[1]}" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8400 SUITE=libero_object scripts/run_pi05_cells.sh b0/smoke_libero_object \
  swapsame1_w1,swapsame2_w1,swapother1_w1,swapother2_w1 &
smoke+=($!)
GPUS="${GPUS[2]}" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8500 SUITE=libero_object scripts/run_pi05_cells.sh b0/smoke_libero_object_guided \
  negative-gate_w3,opgmask_w2 &
smoke+=($!)
wait "${smoke[@]}"
smoke=()
GPUS="$rest" SLOTS=2 PAIRS="0 0:salad_dressing" TRIALS=2 PORT_BASE=8700 scripts/run_cells_v2.sh b0/smoke_v2 \
  baseline,negative-step_w2,selfneg-step_w2,did-step_w2,objev-step_w2,routeimg-step_w2,routetxt-step_w2,bindmask-step_w2,segmask-step_w2,spotmean-step_w2,spotcentroid-step_w2 &
smoke+=($!)
GPUS="${GPUS[1]}" SLOTS=2 PAIRS="0" TRIALS=2 PORT_BASE=8800 SUITE=libero_cf_spatial scripts/run_cells_v2.sh b0/smoke_v2_spatial \
  baseline,negative-step_w2 &
smoke+=($!)
wait "${smoke[@]}"
wait "$tests"

while [ -n "${VA_WAIT_LOG:-}" ] && ! grep -q VA_DONE "$VA_WAIT_LOG"; do
  sleep 20
done
: > "$OUT/vram.log"
model_test test_pi05_multi_model test_pi05_va -k va_mix
GPUS="${GPUS[1]}" SLOTS=1 TASKS=0 TRIALS=2 PORT_BASE=8600 scripts/run_pi05_cells.sh b0/smoke_va va_w1.5
echo "  va_w1.5: $(peak "${GPUS[1]}" "$OUT/vram.log")" >> "$SUMMARY"
kill "$sampler" 2>/dev/null

for log in "$OUT"/smoke*/cells.log "$OUT"/vram/cells.log; do
  echo "$(basename "$(dirname "$log")"): ok=$(grep -c ' ok ' "$log") failed=$(grep -cE 'exited|exception' "$log")" >> "$SUMMARY"
done
grep -h "episode .* starts" "$OUT"/smoke*/negative-gate_w3/attempt_t00/server.log | sort | uniq -c >> "$SUMMARY"
echo "B0 DONE $(date '+%F %T')" >> "$SUMMARY"
