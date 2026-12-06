#!/usr/bin/env bash
# Long job: build slice manifests and cache their audio, in the background, logging to
# logs/data_build_<first argument>.log. Resumable: cached audio is skipped on a rerun.
# Arguments go to `asr-eval data build`, e.g.
#   scripts/data_build.sh common_voice
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
log="logs/data_build_${1:-all}.log"
echo "=== $(date '+%Y-%m-%d %H:%M:%S') asr-eval data build $*" >> "$log"
exec uv run --locked asr-eval data build "$@" >> "$log" 2>&1
