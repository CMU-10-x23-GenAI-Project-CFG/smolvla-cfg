#!/usr/bin/env bash
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE="${QUEUE:-$REPO/results/local_logs/queue_vast.txt}"
touch "$QUEUE"
(
  flock 9
  { printf '%s\n' "$@"; cat "$QUEUE"; } > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
) 9> "$QUEUE.lock"
head -n "$#" "$QUEUE"
