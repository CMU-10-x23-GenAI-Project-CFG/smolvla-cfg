#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
GPUS=(${GPUS:-6 7})
JOBS="${JOBS:-8}"
INITS="${INITS:-10}"
PROBE="$REPO/results/pi05_probe"
OUT="$PROBE/resid"
PY="$REPO/third_party/libero-cf/openpi-cf/.venv/bin/python"
SIM_PY="$REPO/envs/sim/.venv/bin/python"
n=${#GPUS[@]}
mkdir -p "$OUT/logs" "$PROBE/logs"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

note() { echo "$(date '+%F %T') $*" >> "$OUT/logs/progress.txt"; }

sim() {
  MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${GPUS[0]}" OMP_NUM_THREADS=2 PYTHONPATH="$REPO/third_party/libero-cf" \
    LIBERO_CONFIG_PATH="$REPO/.libero" HF_HUB_OFFLINE=1 "$SIM_PY" "$@"
}

model() {
  gpu="$1"; shift
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src" HF_HUB_OFFLINE=1 "$PY" "$@"
}

shards() {
  name="$1"; shift
  for s in $(seq 0 $((n - 1))); do
    model "${GPUS[$s]}" "$@" --shard "$s/$n" > "$OUT/logs/${name}_$s.log" 2>&1 &
  done
  wait
}

for stage in "$@"; do
  case "$stage" in
    fetch)
      CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=0 PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src" "$PY" \
        "$REPO/probes/probe_resid.py" fetch --per-task "${PER_TASK:-15}" > "$OUT/logs/fetch.log" 2>&1
      note "fetch: $(tail -1 "$OUT/logs/fetch.log")" ;;
    dump)
      for s in $(seq 0 $((JOBS - 1))); do
        sim "$REPO/probes/dump_place.py" --inits "$INITS" --shard "$s/$JOBS" > "$PROBE/logs/dump_place_$s.log" 2>&1 &
      done
      for task in 0 1 2 3 4 5 6 7 8 9; do
        sim "$REPO/probes/dump_obs.py" --suite libero_object --tasks "$task-$task" --inits "$INITS" --replay-inits 0 \
          > "$PROBE/logs/dump_std_$task.log" 2>&1 &
      done
      wait
      note "dump: $(ls "$PROBE/obs_place" | wc -l) placed scenes, $(ls "$PROBE/obs" | wc -l) standard" ;;
    bind)
      mkdir -p "$PROBE/bind"
      for s in $(seq 0 $((n - 1))); do
        model "${GPUS[$s]}" "$REPO/probes/probe_bind.py" --shard "$s/$n" > "$PROBE/logs/bind_$s.log" 2>&1 &
      done
      wait
      "$PY" "$REPO/probes/probe_bind_report.py" > "$PROBE/bind/report.md" 2> "$PROBE/logs/bind_report.log"
      note "bind: $(ls "$PROBE/bind" | wc -l) files" ;;
    verify)
      model "${GPUS[0]}" "$REPO/probes/probe_resid.py" verify > "$OUT/logs/verify.log" 2>&1
      note "verify: exit $? $(grep -a passed "$OUT/logs/verify.log" | tail -1)" ;;
    names)
      shards names "$REPO/probes/probe_resid.py" names
      note "names: $(ls "$OUT/names" 2>/dev/null | wc -l) files" ;;
    data)
      shards data "$REPO/probes/probe_resid.py" data ${FRAMES:+--frames "$FRAMES"}
      note "data: $(ls "$OUT/data" 2>/dev/null | wc -l) shards" ;;
    sae)
      i=0
      for kind in pooled patch; do
        for layer in 5 11; do
          model "${GPUS[$((i % n))]}" "$REPO/probes/sae.py" "$kind" --layer "$layer" > "$OUT/logs/sae_${kind}_$layer.log" 2>&1 &
          i=$((i + 1))
          [ $((i % n)) -eq 0 ] && wait
        done
      done
      wait
      note "sae: $(ls "$OUT"/sae_*.npz 2>/dev/null | wc -l) models" ;;
    directions)
      model "${GPUS[0]}" "$REPO/probes/probe_resid.py" directions > "$OUT/logs/directions.log" 2>&1
      note "directions: exit $?" ;;
    steer)
      shards steer "$REPO/probes/probe_resid.py" steer
      note "steer: $(ls "$OUT/steer" 2>/dev/null | wc -l) files" ;;
    report)
      "$PY" "$REPO/probes/probe_resid_report.py" > "$OUT/report.md" 2> "$OUT/logs/report.log"
      note "report: exit $?" ;;
  esac
done
note "DONE $*"
