#!/usr/bin/env bash
# Fine-tune SmolVLA's action expert (VLM frozen: train_expert_only=True in the checkpoint config) from the LIBERO
# checkpoint. Treatment and control use identical settings; only the dataset differs.
#   training/train_smolvla.sh <dataset_root> <output_dir> [steps]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT=$1; OUT=$2; STEPS=${3:-8000}
"$REPO/envs/policy/.venv/bin/python" -m lerobot.scripts.train \
  --policy.path=k1000dai/smolvla_libero_finetune \
  --dataset.repo_id=local/$(basename "$ROOT") --dataset.root="$ROOT" \
  --batch_size=64 --steps="$STEPS" --save_freq=2000 --log_freq=100 --num_workers=8 --seed=1000 \
  --output_dir="$OUT" --job_name="$(basename "$OUT")" --wandb.enable=false --policy.push_to_hub=false \
  --policy.optimizer_lr=5e-5 --policy.scheduler_warmup_steps=500 \
  --policy.scheduler_decay_steps="$STEPS" --policy.scheduler_decay_lr=2.5e-6
