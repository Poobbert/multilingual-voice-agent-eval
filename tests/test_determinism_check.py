"""scripts/determinism_check.py, on CPU with the mock: three runs, one of them killed and
resumed, and a count of the transcripts that differ."""

import importlib.util
import json
import subprocess
import sys

from run_fixture import SLICES, make_world

from asr_eval import settings

SCRIPT = settings.PROJECT_ROOT / "scripts" / "determinism_check.py"


def load_script():
    spec = importlib.util.spec_from_file_location("determinism_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(world, *args):
    command = [
        sys.executable, str(SCRIPT), "--model", "mock", "--slices", "*", "--limit", "99",
        "--data-dir", str(world.data_dir), "--manifests-dir", str(world.manifests_dir),
        "--results-dir", str(world.results_dir), "--timeout-s", "60", *args,
    ]  # fmt: skip
    return subprocess.run(command, capture_output=True, text=True, check=False)


def test_three_runs_agree_and_one_of_them_was_really_killed_and_resumed(tmp_path):
    world = make_world(tmp_path, SLICES)
    done = run_script(world, "--kill-after-batches", "2")
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout[: done.stdout.rindex("}") + 1])
    assert report["recordings"] == 14
    assert (report["differ_a_b"], report["differ_a_c"]) == ([], [])
    # The mock's batches hold four recordings: two batches were on disk when it was killed.
    assert report["c_done_before_the_kill"] == 8
    assert len(set(report["runs"].values())) == 3  # three runs, not one found three times
    assert "0 of 14 transcripts differ between two straight runs (A and B)" in done.stdout
    assert (
        "0 of 14 transcripts differ between a straight run and a killed, resumed one" in done.stdout
    )
    assert "stalling after 2 batches" in done.stderr
    runs = sorted(path.name for path in (world.results_dir / "scratch").iterdir())
    assert len(runs) == 3  # all three are scratch runs: nothing lands in results/runs/


def test_a_run_too_short_to_kill_is_reported_not_passed(tmp_path):
    world = make_world(tmp_path, SLICES)
    done = run_script(world, "--kill-after-batches", "50")  # there are only five batches
    assert done.returncode == 2
    assert "nothing was left to kill" in done.stderr
    assert "transcripts differ" not in done.stdout


def test_a_differing_or_missing_transcript_is_counted():
    script = load_script()
    first = {"x/a": "uno", "x/b": "dos", "x/c": "tres"}
    assert script.differing(first, dict(first)) == []
    assert script.differing(first, {**first, "x/b": "dos "}) == ["x/b"]  # a space counts
    assert script.differing(first, {"x/a": "uno", "x/c": "three", "x/d": ""}) == [
        "x/b",
        "x/c",
        "x/d",
    ]


def test_the_default_clips_are_fifty_in_five_languages():
    from asr_eval.config import load_slices_config

    script = load_script()
    by_name = {spec.name: spec for spec in load_slices_config().slices}
    assert len(script.SLICES) == 5
    # One batch per language, so a kill after two batches lands between batches.
    assert len({by_name[name].forced_language for name in script.SLICES}) == 5
