"""Does the same audio give the same transcripts twice, and after a kill and a resume?

Three scratch runs of one model on the same dev clips:

  A  straight through
  B  straight through again
  C  killed with SIGKILL after a few batches, then resumed by the same command

It reports how many transcripts differ between A and B, and between A and C, and exits 0
only if none do. Run it before a full run:

    uv run python scripts/determinism_check.py --model whisper-small

By default it takes 10 clips from each of five dev slices in five languages: 50 clips, and
one batch per language, so the kill lands between batches. Each run checks the GPU first,
as every `asr-eval run` does.
"""

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from asr_eval import settings
from asr_eval.cli import STALL_ENV
from asr_eval.runs import HYPS_FILE, find_run, read_hyps, read_record

SLICES = ("ja/cv", "es/cv/mexico", "ko/fleurs", "fr/fleurs", "en/fleurs")
STALLED = "stalling after"  # what a run logs once it has written the batches asked for
NEEDS_OPERATOR = 2


class CheckError(RuntimeError):
    """The check itself could not be carried out."""


def differing(first: dict[str, str], second: dict[str, str]) -> list[str]:
    """The recordings whose text differs, or that only one run has."""
    return sorted(
        utt_id for utt_id in first.keys() | second.keys() if first.get(utt_id) != second.get(utt_id)
    )


def texts_of(results_dir: Path, run_id: str) -> dict[str, str]:
    hyps = read_hyps(find_run(results_dir, run_id) / HYPS_FILE)
    return {utt_id: line.text for utt_id, line in hyps.items()}


def command(args: argparse.Namespace, tag: str, *, fresh: bool) -> list[str]:
    run = [sys.executable, "-c", "from asr_eval.cli import app; app()", "run"]
    run += ["--model", args.model, "--split", "dev", "--limit", str(args.limit), "--tag", tag]
    for pattern in args.slices:
        run += ["--slices", pattern]
    run += ["--data-dir", str(args.data_dir), "--manifests-dir", str(args.manifests_dir)]
    run += ["--results-dir", str(args.results_dir)]
    return [*run, "--fresh"] if fresh else run


def run_id_in(output: str) -> str:
    for line in output.splitlines():
        if line.startswith("run_id: "):
            return line.removeprefix("run_id: ").strip()
    raise CheckError(f"the run printed no run ID:\n{output}")


def straight(args: argparse.Namespace, tag: str, *, fresh: bool = True) -> str:
    """One run to the end; returns its run ID."""
    done = subprocess.run(
        command(args, tag, fresh=fresh), capture_output=True, text=True, check=False
    )
    sys.stderr.write(done.stdout + done.stderr)
    if done.returncode == NEEDS_OPERATOR:
        raise CheckError("the run stopped for the operator: see its last line above")
    if done.returncode != 0:
        raise CheckError(f"the run failed with exit code {done.returncode}")
    return run_id_in(done.stdout)


def killed(args: argparse.Namespace, tag: str) -> None:
    """Start a run that blocks after `--kill-after-batches` batches, and SIGKILL it there."""
    env = {**os.environ, STALL_ENV: str(args.kill_after_batches)}
    process = subprocess.Popen(
        command(args, tag, fresh=True),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.monotonic() + args.timeout_s
    try:
        while True:
            try:
                line = lines.get(timeout=max(deadline - time.monotonic(), 0.01))
            except queue.Empty:
                raise CheckError(
                    f"the run did not reach the kill point in {args.timeout_s:g} s"
                ) from None
            if line is None:
                code = process.wait()
                if code == NEEDS_OPERATOR:
                    raise CheckError("the run stopped for the operator: see its last line above")
                raise CheckError(
                    f"the run ended (exit code {code}) before {args.kill_after_batches} batches"
                    " were written: nothing was left to kill. Use more clips or a smaller"
                    " --kill-after-batches"
                )
            sys.stderr.write(line)
            if STALLED in line:
                break
        process.send_signal(signal.SIGKILL)
        code = process.wait(30)
        if code != -signal.SIGKILL:
            raise CheckError(f"the run was not killed as planned (exit code {code})")
    finally:
        process.kill()


def check(args: argparse.Namespace) -> dict[str, object]:
    def say(message: str) -> None:
        sys.stderr.write(f"--- determinism check: {message}\n")

    say("run A, straight through")
    run_a = straight(args, "det-a")
    say("run B, straight through again")
    run_b = straight(args, "det-b")
    say(f"run C, killed after {args.kill_after_batches} batches")
    killed(args, "det-c")
    say("run C, resumed")
    run_c = straight(args, "det-c", fresh=False)
    record = read_record(find_run(args.results_dir, run_c))
    outcomes = [session.outcome for session in record.sessions]
    if outcomes != ["interrupted", "complete"]:
        raise CheckError(f"run C's sessions are {outcomes}, not one killed and one that finished")
    text_a, text_b, text_c = (texts_of(args.results_dir, run) for run in (run_a, run_b, run_c))
    resumed = record.sessions[1]
    return {
        "model": args.model,
        "slices": list(args.slices),
        "limit": args.limit,
        "recordings": len(text_a),
        "runs": {"a": run_a, "b": run_b, "c": run_c},
        "differ_a_b": differing(text_a, text_b),
        "differ_a_c": differing(text_a, text_c),
        "c_done_before_the_kill": resumed.done_before,
        "c_decoded_again_after_it": resumed.redecoded,
        "c_decoded_again_and_differing": resumed.redecoded_differing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--slices", nargs="+", default=list(SLICES))
    parser.add_argument("--limit", type=int, default=10, help="clips per slice")
    parser.add_argument("--kill-after-batches", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=900.0)
    parser.add_argument("--data-dir", type=Path, default=settings.DATA_DIR)
    parser.add_argument("--manifests-dir", type=Path, default=settings.MANIFESTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=settings.RESULTS_DIR)
    args = parser.parse_args()
    try:
        result = check(args)
    except CheckError as exc:
        sys.stderr.write(f"--- determinism check: could not be carried out: {exc}\n")
        return NEEDS_OPERATOR
    print(json.dumps(result, indent=2, ensure_ascii=False))
    a_b, a_c = len(result["differ_a_b"]), len(result["differ_a_c"])  # type: ignore[arg-type]
    n = result["recordings"]
    print(f"{a_b} of {n} transcripts differ between two straight runs (A and B)")
    print(
        f"{a_c} of {n} transcripts differ between a straight run and a killed, resumed one"
        " (A and C)"
    )
    return 1 if a_b or a_c else 0


if __name__ == "__main__":
    sys.exit(main())
