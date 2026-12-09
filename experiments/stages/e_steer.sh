#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
GPUS=(${GPUS:-0 1})
PROBE="$REPO/results/pi05_probe"
OUT="$PROBE/steer2"
PY="$REPO/third_party/libero-cf/openpi-cf/.venv/bin/python"
n=${#GPUS[@]}
mkdir -p "$OUT/logs"
export XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src"

note() { echo "$(date '+%F %T') $*" >> "$OUT/logs/progress.txt"; }

for stage in "$@"; do
  case "$stage" in
    tests)
      (cd policy_server && CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" -m pytest -q -p no:cacheprovider tests/test_conceptor.py \
        tests/test_serve_steer.py > "$OUT/logs/tests.log" 2>&1)
      note "tests: exit $? $(tail -1 "$OUT/logs/tests.log")" ;;
    collect)
      CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" "$REPO/probes/probe_conceptor.py" collect > "$OUT/logs/collect.log" 2>&1
      note "collect: exit $?" ;;
    fit)
      CUDA_VISIBLE_DEVICES= "$PY" "$REPO/probes/probe_conceptor.py" fit > "$OUT/logs/fit.log" 2>&1
      note "fit: exit $? $(tail -1 "$OUT/logs/fit.log")" ;;
    screen)
      for s in $(seq 0 $((n - 1))); do
        CUDA_VISIBLE_DEVICES="${GPUS[$s]}" "$PY" "$REPO/probes/probe_steer2.py" screen --shard "$s/$n" > "$OUT/logs/screen_$s.log" 2>&1 &
      done
      wait
      CUDA_VISIBLE_DEVICES= "$PY" "$REPO/probes/probe_steer2.py" report > "$OUT/screen.md" 2> "$OUT/logs/screen_report.log"
      note "screen: $(ls "$OUT/screen" 2>/dev/null | wc -l) files" ;;
  esac
done
note "DONE $*"
