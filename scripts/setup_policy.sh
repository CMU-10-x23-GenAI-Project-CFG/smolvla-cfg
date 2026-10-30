#!/usr/bin/env bash
# Policy-server env (Python 3.10, LeRobot 0.3.3 pinned via policy_server/uv.lock).
# Usage: scripts/setup_policy.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
[ -f "$REPO/third_party/libero-cf/setup.py" ] || git -C "$REPO" submodule update --init --recursive

cd "$REPO/policy_server"
UV_PROJECT_ENVIRONMENT="$REPO/envs/policy/.venv" uv sync --locked --python 3.10

# Pre-download the checkpoint and its VLM backbone config/tokenizer.
"$REPO/envs/policy/.venv/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["k1000dai/smolvla_libero_finetune", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"]:
    snapshot_download(repo)
PY
echo "policy env ready: $REPO/envs/policy/.venv"
