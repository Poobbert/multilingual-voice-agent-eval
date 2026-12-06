#!/usr/bin/env bash
# Long job: transcribe with `asr-eval run`, logging to logs/run_<job>.log. Resumable: the
# same command finds its own run and goes on where it stopped. The first argument names
# the log; the rest go to `asr-eval run`, e.g.
#   scripts/run_asr.sh whisper-small-dev --model whisper-small --slices '*' --split dev
# Time a --limit run first, and run nothing else on the GPU meanwhile: the
# run checks the GPU's memory and load before it loads the model, and stops if it is busy.
set -euo pipefail
cd "$(dirname "$0")/.."
job="${1:?usage: scripts/run_asr.sh <job-name> <asr-eval run arguments>}"
shift
mkdir -p logs
log="logs/run_${job}.log"
echo "=== $(date '+%Y-%m-%d %H:%M:%S') asr-eval run $*" >> "$log"
exec uv run --locked asr-eval run "$@" >> "$log" 2>&1
