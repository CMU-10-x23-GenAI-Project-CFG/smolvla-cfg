#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="$REPO/third_party/libero-cf/openpi-cf/.venv/bin/python"
SIM_PY="$REPO/envs/sim/.venv/bin/python"
OUT="$REPO/results/d_checks"
GPU="${GPU:-7}"
mkdir -p "$OUT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1

(PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$GPU" PYTHONPATH="$REPO/third_party/libero-cf" LIBERO_CONFIG_PATH="$REPO/.libero" \
  "$SIM_PY" -m pytest -q -p no:cacheprovider eval/tests/test_cf_client_place.py > "$OUT/test_place.log" 2>&1
 echo "test_place exit $? : $(tail -1 "$OUT/test_place.log")" >> "$OUT/summary.txt") &
(cd results/pi05_probe && CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src" \
  "$PY" -m pytest -q -p no:cacheprovider tests/test_sae.py > "$OUT/test_sae.log" 2>&1
 echo "test_sae exit $? : $(tail -1 "$OUT/test_sae.log")" >> "$OUT/summary.txt"
 cd "$REPO/policy_server" && CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$REPO/third_party/libero-cf/openpi-cf/src" \
  "$PY" -m pytest -q -p no:cacheprovider tests/test_resid.py > "$OUT/test_resid.log" 2>&1
 echo "test_resid exit $? : $(tail -1 "$OUT/test_resid.log")" >> "$OUT/summary.txt") &
wait
echo "$(date '+%F %T') CHECKS DONE" >> "$OUT/summary.txt"
