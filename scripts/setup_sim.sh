#!/usr/bin/env bash
# Simulator / evaluation env (Python 3.8), mirrors the upstream libero-cf install.
# Usage: scripts/setup_sim.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CF="$REPO/third_party/libero-cf"
VENV="$REPO/envs/sim/.venv"

command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
[ -f "$CF/setup.py" ] || git -C "$REPO" submodule update --init --recursive

mkdir -p "$(dirname "$VENV")"
uv venv --python 3.8 --prompt cf_sim "$VENV"
export VIRTUAL_ENV="$VENV"
uv pip sync "$CF/requirements.txt" "$CF/requirements_libero.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy=unsafe-best-match
uv pip install -e "$CF/packages/openpi-client"
uv pip install -e "$CF"

# Write the LIBERO config non-interactively (libero/__init__.py prompts otherwise).
CFG="$REPO/.libero"
mkdir -p "$CFG" "$CF/libero/datasets"
BENCH="$CF/libero/libero"
cat > "$CFG/config.yaml" <<YAML
assets: $BENCH/assets
bddl_files: $BENCH/bddl_files
benchmark_root: $BENCH
conditions: $BENCH/conditions
datasets: $CF/libero/datasets
init_states: $BENCH/init_files
YAML

echo "sim env ready: source $VENV/bin/activate"
