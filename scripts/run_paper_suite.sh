#!/usr/bin/env bash
set -uo pipefail
NAME=$1
SUITE=$2
PORT=$3
REPO=/home/orio/GenAI
CF=$REPO/third_party/libero-cf
OUT=$REPO/results/paper_pi05/$NAME
export PYTHONPATH=$CF LIBERO_CONFIG_PATH=$REPO/.libero MUJOCO_GL=egl
mkdir -p "$OUT"

foreign_gpu_jobs() {
  local own
  own=$(pgrep -f "[s]erve_policy" | tr '\n' '|')
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -vE "^(${own%|})$" | wc -l
}

NUM_TASKS=$("$REPO/envs/sim/.venv/bin/python" -c "from libero.libero import benchmark; print(benchmark.get_benchmark_dict()['$SUITE']().n_tasks)" 2>/dev/null | tail -1)
for attempt in 1 2 3 4 5 6; do
  while [ "$(foreign_gpu_jobs)" -gt 0 ]; do echo "$(date -Is) paused: foreign GPU job" >> "$OUT/status.txt"; sleep 60; done
  DONE=$(cat "$OUT"/attempt_*/client.log 2>/dev/null | grep -c "Final results for task")
  [ "$DONE" -ge "$NUM_TASKS" ] && break
  DIR=$OUT/attempt_$attempt
  mkdir -p "$DIR"
  echo "$(date -Is) start attempt $attempt suite=$SUITE from task $DONE" >> "$OUT/status.txt"
  (cd "$DIR" && "$REPO/envs/sim/.venv/bin/python" "$CF/eval/main_cf.py" --args.task_suite_name "$SUITE" \
    --args.port "$PORT" --args.starting_task_id "$DONE" > client.log 2>&1)
  echo "$(date -Is) attempt $attempt exit=$?" >> "$OUT/status.txt"
done
echo "$(date -Is) finished tasks=$(cat "$OUT"/attempt_*/client.log | grep -c 'Final results for task')/$NUM_TASKS" >> "$OUT/status.txt"
