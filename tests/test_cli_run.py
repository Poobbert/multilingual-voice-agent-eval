"""`asr-eval run` and `asr-eval score`, end to end on CPU with the mock.

The last test is the resume check with a real process: it is killed with
SIGKILL in the middle of a run, and the same command then finishes the run with no
duplicates.
"""

import dataclasses
import json
import os
import re
import signal
import subprocess
import sys
import time

import pytest
from run_fixture import SLICES, make_world
from typer.testing import CliRunner

from asr_eval import models
from asr_eval.cli import STALL_ENV, app
from asr_eval.config import load_models_config
from asr_eval.runner import gather, plan_batches, recordings_of
from asr_eval.runs import HYPS_FILE, read_hyps, read_record

runner = CliRunner()


def dirs(world):
    return ["--data-dir", str(world.data_dir), "--manifests-dir", str(world.manifests_dir),
            "--results-dir", str(world.results_dir)]  # fmt: skip


def run(world, *args, env=None):
    command = ["run", "--model", "mock", "--slices", "*", *args, *dirs(world)]
    return runner.invoke(app, command, env={"COLUMNS": "200", **(env or {})})


def run_id_of(result):
    return next(line for line in result.output.splitlines() if line.startswith("run_id: "))[8:]


@pytest.fixture
def world(tmp_path):
    return make_world(tmp_path, SLICES)


def test_run_then_score_end_to_end(world):
    result = run(world)
    assert result.exit_code == 0, result.output
    run_id = run_id_of(result)
    assert "-mock-dev-forced-" in run_id
    run_dir = world.results_dir / "scratch" / run_id  # the mock never lands in results/runs/
    assert sorted(path.name for path in run_dir.iterdir()) == ["hyps.jsonl", "run.json"]
    assert "7 slices, 14 recordings" in result.output
    assert "complete. 14 recordings" in result.output

    scored = runner.invoke(app, ["score", run_id, *dirs(world)], env={"COLUMNS": "200"})
    assert scored.exit_code == 0, scored.output
    scores = json.loads((run_dir / "scores.json").read_text())
    # The mock repeats each reference, so every rate is zero.
    assert {row["rate"] for entry in scores["slices"].values() for row in entry["rows"]} == {0}
    assert sorted(scores["slices"]) == sorted(SLICES)
    table = scored.output
    assert "reading_cer" in table  # beside Japanese CER, in every table
    assert "wer_no_number_step" not in table  # sensitivity rows stay in the file
    assert "decoded as zh" in table  # the English-tagged ASCEND slice
    assert "low-n" in table

    check = runner.invoke(app, ["score", run_id, "--check", *dirs(world)])
    assert check.exit_code == 0, check.output
    assert "is up to date" in check.output


def test_score_check_catches_a_score_file_that_scoring_would_not_write(world):
    run_id = run_id_of(run(world))
    path = world.results_dir / "scratch" / run_id / "scores.json"
    missing = runner.invoke(app, ["score", run_id, "--check", *dirs(world)])
    assert missing.exit_code == 1
    runner.invoke(app, ["score", run_id, *dirs(world)])
    before = path.read_bytes()
    path.write_text(path.read_text().replace('"hits": 22', '"hits": 23'))  # a typed number
    edited = runner.invoke(app, ["score", run_id, "--check", *dirs(world)])
    assert edited.exit_code == 1
    assert "is not what scoring gives now" in edited.output
    runner.invoke(app, ["score", run_id, *dirs(world)])
    assert path.read_bytes() == before


def test_the_same_command_twice_does_the_work_once(world):
    first = run(world)
    hyps = world.results_dir / "scratch" / run_id_of(first) / HYPS_FILE
    before = hyps.read_bytes()
    second = run(world)
    assert second.exit_code == 0
    assert "already complete" in second.output
    assert run_id_of(second) == run_id_of(first)
    assert hyps.read_bytes() == before


def test_fresh_transcribes_a_scratch_run_again(world):
    first = run(world)
    hyps = world.results_dir / "scratch" / run_id_of(first) / HYPS_FILE
    stamp = hyps.stat().st_mtime_ns
    again = run(world, "--fresh")
    assert again.exit_code == 0, again.output
    assert "--fresh: removed the scratch run" in again.output
    assert "already complete" not in again.output
    assert run_id_of(again) == run_id_of(first)
    assert hyps.stat().st_mtime_ns != stamp
    assert len(read_hyps(hyps)) == 14


def test_a_limit_a_tag_and_auto_each_make_another_run(world):
    ids = {
        run_id_of(run(world)),
        run_id_of(run(world, "--limit", "1")),
        run_id_of(run(world, "--tag", "again")),
        run_id_of(run(world, "--lang", "auto")),
    }
    assert len(ids) == 4
    assert sum("-mock-dev-auto-" in run_id for run_id in ids) == 1
    limited = run(world, "--limit", "1")
    # One per slice, drawn slice by slice: a shared recording may or may not be drawn twice.
    assert re.search(r"7 slices, [5-7] recordings", limited.output)


@pytest.mark.usefixtures("no_rule_frozen")
def test_test_audio_is_refused_until_the_rules_are_frozen(tmp_path):
    world = make_world(tmp_path, SLICES, split="test")
    result = run(world, "--split", "test")
    assert result.exit_code == 2
    assert "STOPPED" in result.output
    assert "not frozen for en, es, ja, zh-en" in result.output
    assert not world.results_dir.exists()  # nothing was transcribed, nothing was created


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        (["--model", "mock", "--slices", "ja/fleur"], 1, "no slice matches 'ja/fleur'"),
        (["--model", "mock", "--slices", "*", "--decoding", "beam9"], 1, "no decoding variant"),
        (["--model", "mock", "--slices", "*", "--lang", "detect"], 1, "--lang is forced or auto"),
        (["--model", "whisper-huge", "--slices", "*"], 2, "no model 'whisper-huge'"),
        (["--model", "mock", "--slices", "*", "--split", "train"], 2, "split is dev or test"),
    ],
)
def test_mistakes_stop_before_anything_is_written(world, args, code, message):
    result = runner.invoke(app, ["run", *args, *dirs(world)], env={"COLUMNS": "200"})
    assert result.exit_code == code, result.output
    assert message in result.output
    assert not world.results_dir.exists()


def test_scoring_an_unknown_run_fails(world):
    result = runner.invoke(app, ["score", "20261114-nope", *dirs(world)])
    assert result.exit_code == 1
    assert "no run '20261114-nope'" in result.output


def test_scoring_a_run_whose_hypotheses_are_not_here_says_why(world):
    # Every fresh clone is in this state: run.json and scores.json are committed, hyps.jsonl is not.
    run_id = run_id_of(run(world))
    (world.results_dir / "scratch" / run_id / HYPS_FILE).unlink()
    result = runner.invoke(app, ["score", run_id, *dirs(world)])
    assert result.exit_code == 1
    assert "is not on this machine" in result.output
    assert "Traceback" not in result.output
    again = run(world)
    assert again.exit_code == 0
    assert "is not on this machine" in again.output


def test_no_api_key_reaches_the_code_that_decodes(world, monkeypatch):
    seen = {}
    real = models.build_model

    def spy(*args, **kwargs):
        seen.update({name: os.environ.get(name) for name in ("HF_TOKEN", "ANTHROPIC_API_KEY")})
        seen["offline"] = (os.environ.get("HF_HUB_OFFLINE"), os.environ.get("TRANSFORMERS_OFFLINE"))
        return real(*args, **kwargs)

    monkeypatch.setattr(models, "build_model", spy)
    # The test session itself runs offline. Here the command has to be what sets it.
    result = run(world, env={"HF_TOKEN": "hf_SENTINEL", "ANTHROPIC_API_KEY": "sk-SENTINEL",
                             "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"})  # fmt: skip
    assert result.exit_code == 0, result.output
    assert seen == {"HF_TOKEN": None, "ANTHROPIC_API_KEY": None, "offline": ("1", "1")}
    assert "SENTINEL" not in result.output


# --- The acceptance check: kill a real process midway, restart, no duplicates ------------


def cli(world, *, stall=None):
    command = [sys.executable, "-c", "from asr_eval.cli import app; app()",
               "run", "--model", "mock", "--slices", "*", *dirs(world)]  # fmt: skip
    env = {**os.environ, **({STALL_ENV: str(stall)} if stall else {})}
    return subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def wait_for_lines(path, count, timeout_s=60.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file() and path.read_bytes().count(b"\n") >= count:
            return
        time.sleep(0.02)
    raise AssertionError(f"{path} never reached {count} lines")


def test_a_run_killed_midway_restarts_with_no_duplicates(tmp_path):
    started = []
    try:
        _killed_midway(tmp_path, started)
    finally:
        for process in started:  # whatever happened above, no process outlives the test
            process.kill()
            process.wait()


def _killed_midway(tmp_path, started):
    reference = make_world(tmp_path / "reference", SLICES)
    whole = cli(reference)
    started.append(whole)
    assert whole.wait(60) == 0, whole.stdout.read().decode()
    (reference_dir,) = (reference.results_dir / "scratch").iterdir()
    expected = {utt_id: hyp.text for utt_id, hyp in read_hyps(reference_dir / HYPS_FILE).items()}
    assert len(expected) == 14

    world = make_world(tmp_path / "killed", SLICES)
    works = gather(world.config, ["*"], "dev", limit=None, report=world.report,
                   data_dir=world.data_dir, manifests_dir=world.manifests_dir)  # fmt: skip
    batch_size = load_models_config().model("mock").batch_size
    batches = plan_batches(recordings_of(works, world.data_dir, max_audio_s=None), batch_size)
    assert len(batches) == 5
    after_three = sum(len(batch.recordings) for batch in batches[:3])

    # The process blocks once it has written three of the five batches, and is killed there.
    victim = cli(world, stall=3)
    started.append(victim)
    (run_dir,) = wait_for_dirs(world.results_dir / "scratch")
    wait_for_lines(run_dir / HYPS_FILE, after_three)
    victim.send_signal(signal.SIGKILL)
    assert victim.wait(30) == -signal.SIGKILL
    assert len(read_hyps(run_dir / HYPS_FILE)) == after_three < 14
    killed = read_record(run_dir)
    assert killed.status == "running"
    assert [session.outcome for session in killed.sessions] == ["running"]  # it never said goodbye

    again = cli(world)
    started.append(again)
    assert again.wait(60) == 0, again.stdout.read().decode()
    hyps = read_hyps(run_dir / HYPS_FILE)  # raises on a duplicate ID
    assert (run_dir / HYPS_FILE).read_bytes().count(b"\n") == 14
    assert {utt_id: hyp.text for utt_id, hyp in hyps.items()} == expected
    record = read_record(run_dir)
    assert record.status == "complete"
    assert [session.outcome for session in record.sessions] == ["interrupted", "complete"]
    assert (record.sessions[1].done_before, record.sessions[1].done_after) == (after_three, 14)
    assert record.totals.recordings == 14


def wait_for_dirs(path, timeout_s=60.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_dir() and any(path.iterdir()):
            return list(path.iterdir())
        time.sleep(0.02)
    raise AssertionError(f"nothing appeared under {path}")


# --- A real backend: the two GPU checks, as the command wires them ---------------------------


@pytest.fixture
def real_backend(world, monkeypatch):
    """`run --model whisper-tiny` with the model swapped for the mock and the GPU faked: the
    command's own path for a real backend, with nothing loaded."""
    from asr_eval import doctor
    from asr_eval.models.mock import MockModel

    card = doctor.GpuInfo(index=0, name="RTX 4090", total_mib=24564, used_mib=300,
                          free_mib=24000, driver="621.14", compute_cap="8.9")  # fmt: skip
    state = {"loads": [[3, 4, 2], [1, 2, 1]], "used": [300, 11_000], "calls": 0}

    def preflight():
        n = state["calls"]
        state["calls"] += 1
        gpu = dataclasses.replace(card, used_mib=state["used"][min(n, 1)])
        load = doctor.GpuLoad({0: tuple(state["loads"][min(n, 1)])}, 2.9)
        return gpu, load, [doctor.check_vram(gpu), doctor.check_load(0, load)]

    monkeypatch.setattr(doctor, "gpu_preflight", preflight)
    monkeypatch.setattr(models, "build_model", lambda name, *a, **kw: MockModel(name, kw["texts"]))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    def invoke(*args):
        command = ["run", "--model", "whisper-tiny", "--slices", "*", *args, *dirs(world)]
        return runner.invoke(app, command, env={"COLUMNS": "200"})

    return state, invoke


def test_a_real_backend_records_the_gpu_before_and_at_the_end(world, real_backend):
    state, invoke = real_backend
    result = invoke()
    assert result.exit_code == 0, result.output
    assert state["calls"] == 2  # once before the model, once after the last batch
    record = read_record(world.results_dir / "scratch" / run_id_of(result))
    session = record.sessions[0]
    assert session.gpu_before.utilization_pct == [3, 4, 2]
    assert session.gpu_after.utilization_pct == [1, 2, 1]
    # At the end the memory in use is this run's own model: it is recorded, and it is no
    # reason to call the GPU busy.
    assert (session.gpu_before.used_mib, session.gpu_after.used_mib) == (300, 11_000)
    assert session.busy_gpu == []
    assert record.totals.speed_caveats == []
    assert "not for quoting" not in result.output


def test_a_busy_gpu_stops_a_real_backend_with_exit_code_2(world, real_backend):
    state, invoke = real_backend
    state["loads"][0] = [100, 99, 100]  # another GPU job: all the compute, almost no memory
    result = invoke()
    assert result.exit_code == 2
    assert "STOPPED: GPU load (GPU 0): mean 100%" in result.output
    (run_dir,) = (world.results_dir / "scratch").iterdir()
    assert not (run_dir / HYPS_FILE).exists()  # nothing was transcribed beside it
    # What the check saw is in the run's record, not only on the screen.
    assert "What the GPU check saw is in its run.json" in result.output
    (refused,) = read_record(run_dir).sessions
    assert refused.outcome == "refused"
    assert refused.gpu_before.utilization_pct == [100, 99, 100]
    assert refused.busy_gpu[0].startswith("GPU load (GPU 0): mean 100%")
    state["calls"], state["loads"][0], state["used"][0] = 0, [3, 4, 2], 3_000
    held = invoke()
    assert held.exit_code == 2  # memory another app holds stops it as well
    assert "STOPPED: VRAM in use (GPU 0)" in held.output
    first, second = read_record(run_dir).sessions
    assert (first, second.outcome, second.gpu_before.used_mib) == (refused, "refused", 3_000)
    assert second.busy_gpu[0].startswith("VRAM in use (GPU 0)")


def test_a_load_that_arrived_during_a_run_marks_it_and_the_command_says_so(world, real_backend):
    state, invoke = real_backend
    state["loads"][1] = [98, 100, 99]
    result = invoke()
    assert result.exit_code == 0, result.output  # the transcripts are fine
    assert "speed figures of this run are not for quoting: session 1: at the end" in result.output
    record = read_record(world.results_dir / "scratch" / run_id_of(result))
    assert len(record.totals.speed_caveats) == 1


def test_allow_busy_gpu_marks_a_scratch_run_and_is_refused_for_one_that_is_kept(
    world, real_backend, monkeypatch
):
    state, invoke = real_backend
    state["loads"][0] = [100, 99, 100]
    allowed = invoke("--allow-busy-gpu")  # whisper-tiny is always a scratch run
    assert allowed.exit_code == 0, allowed.output
    assert "going ahead on a busy GPU" in allowed.output
    assert "not for quoting: session 1: GPU load" in allowed.output
    # whisper-small would be kept in results/runs/. The tree's own state is not the point here.
    from asr_eval import runner as runner_module

    monkeypatch.setattr(
        runner_module, "git_state", lambda repo: runner_module.GitState("f" * 40, False)
    )
    kept = runner.invoke(
        app,
        ["run", "--model", "whisper-small", "--slices", "*", "--allow-busy-gpu", *dirs(world)],
    )
    assert kept.exit_code == 1
    assert "--allow-busy-gpu is for scratch runs only" in kept.output


def test_two_gpu_runs_cannot_overlap(world, real_backend):
    import fcntl

    _, invoke = real_backend
    world.data_dir.mkdir(parents=True, exist_ok=True)
    with (world.data_dir / ".gpu.lock").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)  # another run holds the GPU
        result = invoke()
    assert result.exit_code == 2
    assert "another asr-eval GPU run is in progress" in result.output
    # It never reached the GPU check, so it has seen nothing and leaves nothing: no run
    # folder with an empty record to be committed, or to stand in another run's way.
    assert not world.results_dir.exists()
    assert invoke().exit_code == 0  # free again
