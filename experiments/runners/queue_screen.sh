#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
flock results/.sweep.lock true
mkdir -p results/screen_baselines
echo "$(date '+%F %T') queue: object sweep finished, starting screen" >> results/screen_baselines/queue.log
python3 experiments/runners/run_sweep.py --root results/screen_baselines --suites libero_cf_spatial libero_object libero_spatial --configs baseline --trials 10 > results/screen_baselines/run_sweep.out 2>&1 &
sleep 10
python3 experiments/runners/sweep_watchdog.py --log results/screen_baselines/watchdog.log --min-gb 8 --max-gpu-temp 80 --max-cpu-temp 98 > /dev/null 2>&1 &
wait
echo "$(date '+%F %T') queue: screen finished" >> results/screen_baselines/queue.log
