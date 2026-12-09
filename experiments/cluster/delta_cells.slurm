#!/bin/bash
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=03:00:00

source "$HOME/GenAI/delta_env.sh"
cd "$REPO"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
i=0
for spec in "$@"; do
  IFS='|' read -r root suite trials config task <<< "$spec"
  PORT_BASE=$((8000 + 10 * i)) SUITE="$suite" TRIALS="$trials" TASKS="$task" GPUS=0 SLOTS=1 EGL_ID=0 \
    SERVER=serve_all.py experiments/runners/run_pi05_cells.sh "$root" "$config" &
  i=$((i + 1))
done
wait
