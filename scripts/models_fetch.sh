#!/usr/bin/env bash
# Long job: download and verify the pinned model files of configs/models.yaml, logging to
# logs/models_fetch.log. Resumable: verified files are skipped on a rerun, and a partial
# file continues where it stopped. Arguments go to `asr-eval models fetch`, e.g.
#   scripts/models_fetch.sh whisper-small
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
log="logs/models_fetch.log"
echo "=== $(date '+%Y-%m-%d %H:%M:%S') asr-eval models fetch $*" >> "$log"
exec uv run --locked asr-eval models fetch "$@" >> "$log" 2>&1
