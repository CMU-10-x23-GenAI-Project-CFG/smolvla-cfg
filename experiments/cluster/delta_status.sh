#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")/../../results"
echo "$(date '+%F %T') jobs: $(squeue -u "$USER" -h -o '%T' | sort | uniq -c | tr '\n' ' ')"
for root in "$@"; do
  [ -d "$root" ] || continue
  total=$(cut -d' ' -f2- "$root/slurm/jobs.txt" 2>/dev/null | tr ' ' '\n' | sort -u | grep -c '|')
  ok=$(grep -l "Final results for task" "$root"/*/attempt_t*/client.log 2>/dev/null | wc -l)
  running=$(ls -d "$root"/*/attempt_t* 2>/dev/null | wc -l)
  bad=$(grep -h -E "server exited|client exited|caught exception" "$root/cells.log" 2>/dev/null | wc -l)
  episodes=$(cat "$root"/*/attempt_t*/client.log 2>/dev/null | grep -c "Wrote episode trajectory")
  echo "$root: cells ok=$ok started=$running of $total, failed lines=$bad, episodes=$episodes"
  grep -h -E "server exited|client exited|caught exception" "$root/cells.log" 2>/dev/null | tail -3
done
sacct -u "$USER" -S today -X -n -o state | sort | uniq -c | tr '\n' ' '; echo
