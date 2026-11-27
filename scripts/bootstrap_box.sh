#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 22.04 GPU box (AWS Deep Learning Base AMI).
# Builds three environments: sim (py3.8, LIBERO-CF), policy (py3.10, LeRobot/SmolVLA), openpi (py3.11, pi0.5).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libglu1-mesa libosmesa6-dev libglew-dev ffmpeg git-lfs cmake build-essential tmux htop rsync patchelf >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
cd "$REPO"
scripts/fetch_third_party.sh
scripts/setup_sim.sh > /tmp/setup_sim.log 2>&1 &
scripts/setup_policy.sh > /tmp/setup_policy.log 2>&1 &
( cd third_party/libero-cf/openpi-cf && GIT_LFS_SKIP_SMUDGE=1 UV_PYTHON_PREFERENCE=only-managed uv sync --locked --no-install-project ) > /tmp/setup_openpi.log 2>&1 &
wait
echo BOOTSTRAP_DONE
