#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
LOGS="$REPO/results/local_logs"
LOG="$LOGS/resume.log"
CPUS="${CPUS:-0-7,14-31}"
export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"

note() { echo "$(date '+%F %T') $*" >> "$LOG"; }

sleep "${DELAY:-180}"
note "resume check after boot"

foreign="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')"
if [ -n "$foreign" ]; then
  note "GPU already in use by pid(s) $(echo $foreign | tr '\n' ' '), not resuming"
  exit 0
fi

launch() {
  local name="$1"; shift
  if pgrep -f "/$name" > /dev/null; then
    note "$name already running"
    return
  fi
  nohup setsid env "$@" >> "$LOGS/${name%.sh}_resume.out" 2>&1 < /dev/null &
  note "started $name"
}

f_done=0; g_done=0
grep -q "DONE a b c d" "$LOGS/f_progress.txt" 2>/dev/null && f_done=1
grep -q "DONE 1 2 3 4" "$LOGS/g_progress.txt" 2>/dev/null && g_done=1

[ "$f_done" = 1 ] || launch f_local.sh taskset -c "$CPUS" experiments/stages/f_local.sh a b c d
[ "$g_done" = 1 ] || launch g_local.sh WAIT_FOR="DONE a b c d" taskset -c "$CPUS" experiments/stages/g_local.sh 1 2 3 4

if tail -1 "$LOGS/queue_progress.txt" 2>/dev/null | grep -q "STOP"; then
  note "queue was stopped on purpose, not resuming it"
elif [ "$g_done" = 1 ]; then
  launch queue_local.sh taskset -c "$CPUS" experiments/runners/queue_local.sh
else
  launch queue_local.sh WAIT_FOR="DONE 1 2 3 4" taskset -c "$CPUS" experiments/runners/queue_local.sh
fi
