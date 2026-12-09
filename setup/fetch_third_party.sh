#!/usr/bin/env bash
# Clone the pinned upstream code (formerly git submodules) into third_party/.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$REPO/third_party" && cd "$REPO/third_party"
if [ ! -d libero-cf/.git ]; then rm -rf libero-cf; GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/yuffish/libero-cf.git; fi
git -C libero-cf checkout -q 8460457bfca6e0ef2e856bc104e2c60b023ef2a7
if [ ! -d lerobot/.git ]; then rm -rf lerobot; git clone -q https://github.com/huggingface/lerobot.git; fi
git -C lerobot checkout -q b883328e6c95681ca90a18b102e4ae5e1f91e2bf
