# Run `make` or `make help` to list targets.
.DEFAULT_GOAL := help
.PHONY: help check format smoke report

help:  ## List targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-8s %s\n", $$1, $$2}'

check:  ## Format check, lint and tests (CPU only, no network). Must pass before every commit.
	uv run --locked ruff format --check .
	uv run --locked ruff check .
	uv run --locked pytest

format:  ## Apply ruff formatting and lint autofixes
	uv run --locked ruff format .
	uv run --locked ruff check --fix .

smoke:  ## whisper-tiny on 10 utterances per dev slice, end to end (GPU; about a minute)
	scripts/smoke.sh

report:  ## Rebuild docs/REPORT.md and docs/figures/ from results/
	uv run --locked asr-eval report
