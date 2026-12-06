#!/usr/bin/env bash
# Long job: download and verify raw data in the background, logging to
# logs/data_download_<first argument>.log. Resumable: rerun the same command to continue.
# Arguments go to `asr-eval data download`, e.g.
#   scripts/data_download.sh common_voice --locale es
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
log="logs/data_download_${1:-all}.log"
echo "=== $(date '+%Y-%m-%d %H:%M:%S') asr-eval data download $*" >> "$log"
exec uv run --locked asr-eval data download "$@" >> "$log" 2>&1
