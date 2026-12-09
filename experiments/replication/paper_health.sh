#!/usr/bin/env bash
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/results/paper_pi05"
date -Is
for p in 8000 8001; do printf "server %s: %s\n" "$p" "$(curl -s -m 5 http://127.0.0.1:$p/healthz || echo DOWN)"; done
echo "evaluator processes: $(pgrep -f '^[^ ]*python .*[m]ain_cf.py --args' | wc -l)"
echo "queue processes: $(pgrep -f 'bash.*[p]aper_queue.sh' | wc -l)"
pgrep -af '^[^ ]*python .*[m]ain_cf.py --args' | sed -E 's/.*task_suite_name ([a-z_]+) --args.port ([0-9]+).*/  running \1 port \2/'
for d in "$R"/*/; do
  n=$(basename "$d")
  [ "$n" = queue ] && continue
  logs=$(find "$d" -name client.log)
  [ -z "$logs" ] && continue
  eps=$(find "$d" -path '*trajectories/*.json' | wc -l)
  tasks=$(cat $logs | grep -c "Final results for task")
  attempts=$(echo "$logs" | wc -l)
  errs=$(cat $logs | grep -cE "Caught exception|Traceback|Fatal Python error")
  newest=$(find "$d" -name client.log -printf '%T@\n' | sort -n | tail -1)
  age=$(( $(date +%s) - ${newest%.*} ))
  state=ok
  [ "$age" -gt 300 ] && state=IDLE_OR_DEAD
  echo "$n: eps=$eps tasks_done=$tasks attempts=$attempts errors=$errs log_age=${age}s $state"
done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
free -g | sed -n 2p
df -h /home | tail -1
