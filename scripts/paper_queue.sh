#!/usr/bin/env bash
set -uo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
wait_for_client() { while pgrep -f "^[^ ]*python .*[m]ain_cf.py --args.task_suite_name libero_cf_object --args.port $1" >/dev/null; do sleep 30; done; }
lane_a() { "$D/run_paper_suite.sh" "$1_spatial" libero_cf_spatial "$2"; "$D/run_paper_suite.sh" "$1_long" libero_cf_long "$2"; }
lane_b() { wait_for_client "$2"; "$D/run_paper_suite.sh" "$1_object" libero_cf_object "$2"; "$D/run_paper_suite.sh" "$1_ood" libero_cf_ood "$2"; }
lane_a b0 8000 &
lane_a tf 8001 &
lane_b b0 8000 &
lane_b tf 8001 &
wait
echo "$(date -Is) queue finished"
