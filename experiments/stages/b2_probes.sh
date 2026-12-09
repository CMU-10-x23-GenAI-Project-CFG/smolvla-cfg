#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
CF_ROOT="${CF_ROOT:-pi05_b1_cf_object}"
STD_ROOT="${STD_ROOT:-pi05_b1_libero_object}"
INITS="${INITS:-50}"
SEEDS="${SEEDS:-4}"
PROBE="$REPO/results/pi05_probe"
PY="$REPO/third_party/libero-cf/openpi-cf/.venv/bin/python"
SIM_PY="$REPO/envs/sim/.venv/bin/python"
n=${#GPUS[@]}
mkdir -p "$PROBE/logs"

i=0
for suite in libero_cf_object libero_object; do
  root="$CF_ROOT"; [ "$suite" = libero_object ] && root="$STD_ROOT"
  for task in 0 1 2 3 4 5 6 7 8 9; do
    gpu="${GPUS[$((i % n))]}"
    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$gpu" OMP_NUM_THREADS=2 PYTHONPATH="$REPO/third_party/libero-cf" \
      LIBERO_CONFIG_PATH="$REPO/.libero" "$SIM_PY" "$REPO/probes/dump_obs.py" --suite "$suite" --tasks "$task-$task" \
      --inits "$INITS" --replay-root "$REPO/results/$root/baseline" > "$PROBE/logs/dump_${suite}_$task.log" 2>&1 &
    i=$((i + 1))
  done
done
wait
echo "$(date '+%F %T') dumps: $(ls "$PROBE/obs" | wc -l) files" >> "$PROBE/logs/progress.txt"
[ -n "${DUMP_ONLY:-}" ] && exit 0

export PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src" XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1
for s in $(seq 0 $((n - 1))); do
  CUDA_VISIBLE_DEVICES="${GPUS[$s]}" "$PY" "$REPO/probes/probe.py" --seeds "$SEEDS" --shard "$s/$n" > "$PROBE/logs/probe_$s.log" 2>&1 &
done
wait
echo "$(date '+%F %T') chunks: $(ls "$PROBE/chunks" | wc -l) files" >> "$PROBE/logs/progress.txt"
for s in $(seq 0 $((n - 1))); do
  CUDA_VISIBLE_DEVICES="${GPUS[$s]}" "$PY" "$REPO/probes/probe_kv.py" routes --shard "$s/$n" > "$PROBE/logs/routes_$s.log" 2>&1 &
done
wait
CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" "$REPO/probes/probe_kv.py" features --checkpoint libero > "$PROBE/logs/features_libero.log" 2>&1 &
CUDA_VISIBLE_DEVICES="${GPUS[1]}" "$PY" "$REPO/probes/probe_kv.py" features --checkpoint base > "$PROBE/logs/features_base.log" 2>&1 &
wait
"$PY" "$REPO/probes/probe_report.py" > "$PROBE/report.md" 2> "$PROBE/logs/report.log"
echo "$(date '+%F %T') PROBES DONE" >> "$PROBE/logs/progress.txt"
