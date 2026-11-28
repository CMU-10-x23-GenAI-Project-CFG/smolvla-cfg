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
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while IFS=, read -r pid mem; do
      job=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -o -- '--jobs [^ ]*' | cut -d: -f2)
      [ -n "$job" ] && echo "$(date '+%T') $job$mem"
    done >> "$OUT/vram.log"
    sleep 15
  done
) &
sampler=$!

(
  cd policy_server
  export CUDA_VISIBLE_DEVICES="${GPUS[0]}" PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src"
  "$PY" -m pytest -q -p no:cacheprovider tests/test_controls_v2.py tests/test_pi05_multi_math.py \
    tests/test_pi05_multi_model.py tests/test_kv_tools.py tests/test_pi05_cfgpp.py tests/test_pi05_absent.py
) > "$OUT/model_tests.log" 2>&1
echo "model tests exit $? : $(tail -1 "$OUT/model_tests.log")" >> "$SUMMARY"

aa() {
  GPUS="${GPUS[1]}" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8100 scripts/run_pi05_cells.sh "b0/aa$1_1" baseline,negative-step_w2 &
  GPUS="${GPUS[2]}" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8200 scripts/run_pi05_cells.sh "b0/aa$1_2" baseline,negative-step_w2 &
  wait
  python3 scripts/aa_check.py "results/b0/aa$1_1" "results/b0/aa$1_2" > "$OUT/aa$1.txt" 2>&1
  code=$?
  echo "A/A$1 exit $code : $(tail -1 "$OUT/aa$1.txt")" >> "$SUMMARY"
  return $code
}
if ! aa ""; then
  export XLA_FLAGS=--xla_gpu_autotune_level=0
  aa _noautotune
  echo "XLA_FLAGS=$XLA_FLAGS for the smoke runs" >> "$SUMMARY"
fi

rest="${GPUS[*]:3}"
GPUS="$rest" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8300 scripts/run_pi05_cells.sh b0/smoke_cf_object \
  absentsame1-step_w2,absentsame2-step_w2,absentother1-step_w2,absentother2-step_w2,oov-step_w2,negation_w1,baseline20_w1,negative-gate_w3,opgmask_w2 &
GPUS="${GPUS[1]}" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8400 SUITE=libero_object scripts/run_pi05_cells.sh b0/smoke_libero_object \
  swapsame1_w1,swapsame2_w1,swapother1_w1,swapother2_w1 &
GPUS="${GPUS[2]}" SLOTS=2 TASKS=0 TRIALS=2 PORT_BASE=8500 SUITE=libero_object scripts/run_pi05_cells.sh b0/smoke_libero_object_guided \
  negative-gate_w3,opgmask_w2 &
wait
GPUS="${GPUS[0]}" SLOTS=1 TASKS=0 TRIALS=2 PORT_BASE=8600 scripts/run_pi05_cells.sh b0/smoke_va va_w1.5 &
GPUS="$rest" SLOTS=2 PAIRS="0 0:salad_dressing" TRIALS=2 PORT_BASE=8700 scripts/run_cells_v2.sh b0/smoke_v2 \
  baseline,negative-step_w2,selfneg-step_w2,did-step_w2,objev-step_w2,routeimg-step_w2,routetxt-step_w2,bindmask-step_w2,segmask-step_w2,spotmean-step_w2,spotcentroid-step_w2 &
GPUS="${GPUS[1]}" SLOTS=2 PAIRS="0" TRIALS=2 PORT_BASE=8800 SUITE=libero_cf_spatial scripts/run_cells_v2.sh b0/smoke_v2_spatial \
  baseline,negative-step_w2 &
wait
kill "$sampler" 2>/dev/null

for log in "$OUT"/smoke*/cells.log; do
  echo "$(basename "$(dirname "$log")"): ok=$(grep -c ' ok ' "$log") failed=$(grep -cE 'exited|exception' "$log")" >> "$SUMMARY"
done
grep -h "episode .* starts" "$OUT"/smoke*/negative-gate_w3/attempt_t00/server.log | sort | uniq -c >> "$SUMMARY"
echo "peak VRAM per job (MiB):" >> "$SUMMARY"
awk '{m[$2] = ($3 > m[$2]) ? $3 : m[$2]} END {for (j in m) print "  " j, m[j]}' "$OUT/vram.log" | sort >> "$SUMMARY"
echo "B0 DONE $(date '+%F %T')" >> "$SUMMARY"
