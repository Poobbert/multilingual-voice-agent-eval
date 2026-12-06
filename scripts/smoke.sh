#!/usr/bin/env bash
# `make smoke`: whisper-tiny on 10 utterances of every dev slice, end to end.
# doctor, then run (which checks the GPU's memory and load again and stops if it is busy),
# then score, then a check that the score file is what scoring gives. About a minute.
# The run is a scratch run (results/scratch/, gitignored) and is transcribed anew each time.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --locked asr-eval doctor
# The run's output goes to the terminal or the log as it comes, and to a temp file for its
# run ID. (Not `tee /dev/stderr`: when stderr is a log file, that truncates the log.)
out="$(mktemp)"
trap 'rm -f "$out"' EXIT
uv run --locked asr-eval run --model whisper-tiny --slices '*' --split dev --limit 10 --fresh 2>&1 | tee "$out"
run_id="$(sed -n 's/^run_id: //p' "$out")"
uv run --locked asr-eval score "$run_id"
uv run --locked asr-eval score "$run_id" --check
echo "smoke run: $run_id"
