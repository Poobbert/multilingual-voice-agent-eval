"""The run loop: sessions, crashes and resumes, on CPU with the mock.

The run loop's acceptance check: a run killed midway restarts with no duplicates. Here the
kill is a fault injected in-process and hand-made file states; tests/test_cli_run.py kills
a real process.
"""

import subprocess
from datetime import date

import pytest
from run_fixture import SLICES, make_world

from asr_eval.config import DecodingConfig, MockModelSpec
from asr_eval.models.base import Hypothesis
from asr_eval.models.mock import MockFailure, MockModel
from asr_eval.runner import (
    GitState,
    gather,
    git_state,
    identity_for,
    open_run,
    plan_batches,
    recordings_of,
    transcribe,
)
from asr_eval.runs import HYPS_FILE, RunError, read_hyps, read_record, write_record

GREEDY = DecodingConfig(num_beams=1, max_new_tokens=440)
GIT = GitState(sha="f" * 40, dirty=False)
TODAY = date(2026, 11, 14)
BATCH_SIZE = 2


class Setup:
    def __init__(self, world, *, lang="forced", batch_size=BATCH_SIZE, **identity):
        self.world = world
        works = gather(
            world.config,
            ["*"],
            "dev",
            limit=None,
            report=world.report,
            data_dir=world.data_dir,
            manifests_dir=world.manifests_dir,
        )
        self.recordings = recordings_of(works, world.data_dir, max_audio_s=None)
        self.batches = plan_batches(self.recordings, batch_size)
        self.texts = {utt.id: utt.ref_text for work in works for utt in work.utterances}
        self.identity = identity_for(
            "mock",
            MockModelSpec(backend="mock", batch_size=batch_size),
            works,
            split="dev",
            lang=lang,
            decoding=GREEDY,
            variant=None,
            versions={},
            seed=world.config.seed,
            **identity,
        )
        self.logs: list[str] = []

    def model(self, **options):
        return MockModel("mock", self.texts, mark_batches=True, **options)

    def open(self, day=TODAY):
        return open_run(self.world.results_dir, self.identity, today=day, log=self.logs.append)

    def run(self, model=None, **options):
        run_dir, record = self.open()
        model = model or self.model()
        done = transcribe(
            run_dir, record, model, self.batches, git=GIT, gpu_before=None,
            log=self.logs.append, **options,
        )  # fmt: skip
        return run_dir, done, model


@pytest.fixture
def setup(tmp_path):
    return Setup(make_world(tmp_path, SLICES))


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """An uninterrupted run of the same world: what every resumed run has to equal."""
    run_dir, _, _ = Setup(make_world(tmp_path_factory.mktemp("reference"), SLICES)).run()
    return {utt_id: hyp.text for utt_id, hyp in read_hyps(run_dir / HYPS_FILE).items()}


def texts_of(run_dir):
    return {utt_id: hyp.text for utt_id, hyp in read_hyps(run_dir / HYPS_FILE).items()}


# --- An uninterrupted run ----------------------------------------------------------------


def test_a_run_transcribes_every_recording_once_and_is_marked_complete(setup):
    run_dir, record, model = setup.run()
    assert run_dir.parent.name == "scratch"  # the mock never lands in results/runs/
    hyps = read_hyps(run_dir / HYPS_FILE)
    assert sorted(hyps) == [recording.id for recording in setup.recordings]
    assert len(hyps) == 14
    decoded = [utt_id for ids, _ in model.calls for utt_id in ids]
    assert sorted(decoded) == sorted(hyps)  # a recording in two slices: one call
    # Batches of two: es 6 recordings (3 batches), en 4 (2), ja 2 (1), zh 2 (1).
    assert len(model.calls) == len(setup.batches) == 7
    assert record.status == "complete"
    assert read_record(run_dir) == record
    assert [session.outcome for session in record.sessions] == ["complete"]
    session = record.sessions[0]
    assert (session.done_before, session.done_after) == (0, 14)
    assert (session.git_sha, session.git_dirty) == ("f" * 40, False)
    assert session.loaded.backend == "mock"
    assert record.totals.recordings == 14


def test_forced_runs_pass_each_batch_its_language_and_store_it(setup):
    run_dir, _, model = setup.run()
    assert {language for _, language in model.calls} == {"en", "es", "ja", "zh"}
    hyps = read_hyps(run_dir / HYPS_FILE)
    assert hyps["ascend/ses9_spk1_L1_0.1_0.5"].language == "zh"  # the English-tagged clip
    assert hyps["common_voice/ja/c1"].language == "ja"
    assert {hyp.detected for hyp in hyps.values()} == {None}


def test_auto_runs_pass_no_language_and_store_what_was_detected(tmp_path):
    setup = Setup(make_world(tmp_path, SLICES), lang="auto")
    model = setup.model(detected={"common_voice/ja/c1": "ja", "common_voice/ja/c2": "ko"})
    run_dir, record, _ = setup.run(model)
    assert {language for _, language in model.calls} == {None}
    hyps = read_hyps(run_dir / HYPS_FILE)
    assert hyps["common_voice/ja/c2"].language is None
    assert hyps["common_voice/ja/c2"].detected == "ko"
    assert record.totals.detected == {"ja": 1, "ko": 1, "und": 12}


def test_the_plan_is_the_same_in_auto_mode(tmp_path, setup):
    auto = Setup(make_world(tmp_path / "auto", SLICES), lang="auto")
    assert [[r.id for r in b.recordings] for b in auto.batches] == [
        [r.id for r in b.recordings] for b in setup.batches
    ]


def test_each_line_carries_its_batch_and_its_share_of_the_batch_time(tmp_path):
    class Timed(MockModel):
        def transcribe(self, batch, language):
            hyps = super().transcribe(batch, language)
            return [Hypothesis(h.text, h.detected_language, batch_s=0.5) for h in hyps]

    setup = Setup(make_world(tmp_path, SLICES))
    run_dir, record, _ = setup.run(Timed("mock", setup.texts))
    hyps = read_hyps(run_dir / HYPS_FILE)
    first = setup.batches[0]
    for recording in first.recordings:
        line = hyps[recording.id]
        assert (line.batch, line.batch_n, line.batch_s, line.latency_s) == (0, 2, 0.5, 0.25)
    # 7 batches of 0.5 s. Audio: en 2.9 s, es 1.7, ja 1.1, ASCEND 0.8, Speech-MASSIVE 1.2.
    assert record.totals.decode_s == pytest.approx(3.5)
    assert record.totals.audio_s == pytest.approx(7.7)
    assert record.totals.rtfx == pytest.approx(7.7 / 3.5)


def test_no_model_time_means_no_rtfx_and_an_empty_hypothesis_is_counted(tmp_path):
    setup = Setup(make_world(tmp_path, SLICES))
    texts = {**setup.texts, "fleurs/en_us/a3": "", "openslr/arm_2_01": "  "}
    _, record, _ = setup.run(MockModel("mock", texts))
    assert record.totals.rtfx is None  # the mock reports no time
    assert record.totals.empty == 2
    assert record.totals.truncated == 0


# --- Crashes and resumes ----------------------------------------------------------------


@pytest.mark.parametrize("fail_at", [1, 2, 5, 7])
def test_a_run_that_crashes_at_any_batch_resumes_to_the_same_transcripts(setup, reference, fail_at):
    with pytest.raises(MockFailure):
        setup.run(setup.model(fail_at_batch=fail_at))
    run_dir, record = setup.open()
    assert record.status == "running"
    assert record.sessions[-1].outcome == "failed"
    finished = read_hyps(run_dir / HYPS_FILE)
    assert len(finished) == sum(len(b.recordings) for b in setup.batches[: fail_at - 1])

    run_dir, record, model = setup.run()
    hyps = read_hyps(run_dir / HYPS_FILE)  # raises on a duplicate ID
    assert len(hyps) == 14
    # The mock's text carries a mark of its batch, so equal text means equal batches.
    assert texts_of(run_dir) == reference
    again = {utt_id for ids, _ in model.calls for utt_id in ids}
    assert again.isdisjoint(finished)  # nothing finished was decoded twice
    assert [session.outcome for session in record.sessions] == ["failed", "complete"]
    assert record.sessions[1].done_before == len(finished)
    assert record.status == "complete"


def kill_mid_run(setup, keep_lines, tail=b""):
    """Leave the files as a SIGKILL would: `keep_lines` whole lines, `tail` after them."""
    run_dir, _, _ = setup.run()
    record = read_record(run_dir)
    session = record.sessions[0].model_copy(
        update={"outcome": "running", "ended": None, "done_after": None, "wall_s": None}
    )
    killed = record.model_copy(update={"status": "running", "totals": None, "sessions": [session]})
    write_record(run_dir, killed)
    path = run_dir / HYPS_FILE
    lines = path.read_bytes().split(b"\n")[:-1]
    path.write_bytes(b"".join(line + b"\n" for line in lines[:keep_lines]) + tail)
    return run_dir, [line for line in lines[keep_lines:]]


def test_a_half_written_batch_is_decoded_again_whole_and_only_its_gap_is_filled(setup, reference):
    # Batch 0 holds two recordings. Keep the first line: one recording of that batch is done.
    run_dir, _ = kill_mid_run(setup, keep_lines=1)
    kept = (run_dir / HYPS_FILE).read_bytes()
    run_dir, record, model = setup.run()
    first = tuple(recording.id for recording in setup.batches[0].recordings)
    assert model.calls[0][0] == first  # the whole batch, as it was planned
    assert (run_dir / HYPS_FILE).read_bytes().startswith(kept)  # nothing rewritten
    assert texts_of(run_dir) == reference
    session = record.sessions[-1]
    assert (session.redecoded, session.redecoded_differing) == (1, 0)
    assert [s.outcome for s in record.sessions] == ["interrupted", "complete"]


def test_a_torn_last_line_is_dropped_logged_and_decoded_again(setup, reference):
    run_dir, dropped = kill_mid_run(setup, keep_lines=3, tail=b'{"id": "open')
    run_dir, record, _ = setup.run()
    assert texts_of(run_dir) == reference
    assert any("half-written last line (12 bytes)" in message for message in setup.logs)
    assert record.sessions[-1].done_before == 3
    assert len(dropped) == 11


def test_a_recording_decoded_again_to_a_different_text_is_counted_and_the_first_text_kept(setup):
    run_dir, _ = kill_mid_run(setup, keep_lines=1)
    stored = next(iter(read_hyps(run_dir / HYPS_FILE).values()))
    changed = {**setup.texts, stored.id: "something else"}
    run_dir, record, _ = setup.run(MockModel("mock", changed, mark_batches=True))
    assert read_hyps(run_dir / HYPS_FILE)[stored.id].text == stored.text
    assert (record.sessions[-1].redecoded, record.sessions[-1].redecoded_differing) == (1, 1)
    assert any("came out differently" in message for message in setup.logs)


def test_a_complete_run_is_left_alone(setup):
    run_dir, record, _ = setup.run()
    before = (run_dir / HYPS_FILE).read_bytes()
    _, again, model = setup.run()
    assert again == record
    assert model.calls == []
    assert (run_dir / HYPS_FILE).read_bytes() == before
    assert any("already complete" in message for message in setup.logs)


def test_a_model_that_returns_the_wrong_number_of_hypotheses_stops_the_run(setup):
    class Short(MockModel):
        def transcribe(self, batch, language):
            return super().transcribe(batch, language)[:-1]

    with pytest.raises(RunError, match="returned 1 hypotheses for 2 recordings"):
        setup.run(Short("mock", setup.texts))
    run_dir, record = setup.open()
    assert record.sessions[-1].outcome == "failed"
    assert read_hyps(run_dir / HYPS_FILE) == {}


# --- Opening a run -----------------------------------------------------------------------


def test_the_same_command_finds_its_run_on_a_later_day(setup):
    run_dir, _ = setup.open(date(2026, 11, 14))
    assert run_dir.name.startswith("20261114-mock-dev-forced-")
    later, record = setup.open(date(2026, 11, 20))
    assert later == run_dir
    assert record.created == "2026-11-14"


def test_a_tag_or_a_limit_makes_another_run(tmp_path):
    world = make_world(tmp_path, SLICES)
    plain, tagged = Setup(world), Setup(world, tag="again")
    assert plain.open()[0] != tagged.open()[0]
    assert tagged.identity.tag == "again"


def test_kinds_and_the_one_full_run_rule(tmp_path):
    from asr_eval.config import WhisperModel
    from asr_eval.runner import kind_of

    def pinned(**changes):
        spec = {
            "backend": "whisper_hf",
            "repo_id": "o/w",
            "revision": "a" * 40,
            "license": "x",
            "dtype": "float16",
            "batch_size": 8,
            "files": [{"path": "config.json", "size": 1, "digest": "git-sha1:" + "0" * 40}],
        }
        return WhisperModel(**{**spec, **changes})

    def kind(spec, **flags):
        options = {"limit": None, "variant": None, "experiment": False, "scratch": False}
        return kind_of(spec, **{**options, **flags})

    assert kind(pinned()) == "full"
    assert kind(pinned(), variant="beam5") == "experiment"
    assert kind(pinned(), experiment=True) == "experiment"
    assert kind(pinned(), limit=10) == "scratch"
    assert kind(pinned(), limit=10, variant="beam5") == "scratch"
    assert kind(pinned(), scratch=True) == "scratch"
    assert kind(pinned(smoke_only=True)) == "scratch"  # whisper-tiny
    assert kind(MockModelSpec(backend="mock", batch_size=2)) == "scratch"

    world = make_world(tmp_path, SLICES)
    setup = Setup(world)
    works = gather(world.config, ["*"], "dev", limit=None, report=world.report,
                   data_dir=world.data_dir, manifests_dir=world.manifests_dir)  # fmt: skip

    def full(batch_size, **flags):
        return identity_for("whisper-x", pinned(batch_size=batch_size), works, split="dev",
                            lang="forced", decoding=GREEDY, variant=None, versions={},
                            seed=1234, **flags)  # fmt: skip

    run_dir, _ = open_run(world.results_dir, full(8), today=TODAY, log=setup.logs.append)
    assert run_dir.parent.name == "runs"
    with pytest.raises(RunError, match=r"already holds .*pass --experiment"):
        open_run(world.results_dir, full(16), today=TODAY, log=setup.logs.append)
    kept, _ = open_run(world.results_dir, full(16, experiment=True), today=TODAY, log=print)
    assert kept.parent.name == "experiments"
    with pytest.raises(RunError, match="holds no repeats"):
        full(8, tag="again")


# --- Git ---------------------------------------------------------------------------------


def test_git_state_looks_only_at_paths_that_can_change_a_transcript(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    assert git_state(tmp_path) == GitState(sha=None, dirty=True)  # not a repository
    git("init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "docs" / "a.md").write_text("one\n")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "first")
    clean = git_state(tmp_path)
    assert len(clean.sha) == 40
    assert not clean.dirty
    (tmp_path / "docs" / "a.md").write_text("two\n")
    assert not git_state(tmp_path).dirty  # docs can't change a transcript
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert git_state(tmp_path).dirty


def test_fresh_is_refused_for_a_run_that_would_be_kept(tmp_path, monkeypatch):
    from asr_eval import runner
    from asr_eval.config import ModelsConfig, load_metrics_config, load_models_config
    from asr_eval.runner import RunOptions, run_asr

    world = make_world(tmp_path, SLICES)
    raw = load_models_config().model_dump()
    raw["models"] = {
        "whisper-x": {
            "backend": "whisper_hf",
            "repo_id": "o/w",
            "revision": "a" * 40,
            "license": "x",
            "dtype": "float16",
            "batch_size": 4,
            "files": [{"path": "config.json", "size": 1, "digest": "git-sha1:" + "0" * 40}],
        }
    }
    monkeypatch.setattr(runner, "git_state", lambda repo: GIT)  # a clean tree

    def attempt(**flags):
        return run_asr(
            RunOptions(model="whisper-x", slices=("*",), **flags),
            slices_config=world.config,
            models_config=ModelsConfig.model_validate(raw),
            metrics_config=load_metrics_config(),
            data_dir=world.data_dir,
            manifests_dir=world.manifests_dir,
            results_dir=world.results_dir,
            repo=tmp_path,
            today=TODAY,
            log=print,
            factory=lambda name, spec, config, decoding, **kw: MockModel(name, kw["texts"]),
            versions={},
        )

    with pytest.raises(RunError, match="--fresh throws a run's hypotheses away"):
        attempt(fresh=True)  # a full run: it would be kept in results/runs/
    with pytest.raises(RunError, match="--fresh throws a run's hypotheses away"):
        attempt(fresh=True, experiment=True)
    assert not world.results_dir.exists()
    run_dir, record = attempt(fresh=True, scratch=True)  # allowed, and nothing to remove yet
    assert (run_dir.parent.name, record.status) == ("scratch", "complete")


def test_a_kept_run_refuses_a_dirty_tree_and_a_scratch_run_records_it(tmp_path, monkeypatch):
    from asr_eval import runner
    from asr_eval.config import load_metrics_config, load_models_config
    from asr_eval.runner import RunOptions, run_asr

    world = make_world(tmp_path, SLICES)
    monkeypatch.setattr(runner, "git_state", lambda repo: GitState("f" * 40, dirty=True))

    def attempt(**flags):
        return run_asr(
            RunOptions(model="mock", slices=("*",), **flags),
            slices_config=world.config,
            models_config=load_models_config(),
            metrics_config=load_metrics_config(),
            data_dir=world.data_dir,
            manifests_dir=world.manifests_dir,
            results_dir=world.results_dir,
            repo=tmp_path,
            today=TODAY,
            log=print,
            factory=lambda name, spec, config, decoding, **kw: MockModel(name, kw["texts"]),
            versions={},
        )

    _, record = attempt()  # the mock is a scratch run: it goes ahead and says so
    assert record.sessions[0].git_dirty


def test_a_run_that_is_kept_refuses_uncommitted_code(tmp_path, monkeypatch):
    from asr_eval import runner
    from asr_eval.config import ModelsConfig, load_metrics_config, load_models_config
    from asr_eval.runner import RunOptions, run_asr

    world = make_world(tmp_path, SLICES)
    raw = load_models_config().model_dump()
    raw["models"] = {
        "whisper-x": {
            "backend": "whisper_hf",
            "repo_id": "o/w",
            "revision": "a" * 40,
            "license": "x",
            "dtype": "float16",
            "batch_size": 4,
            "files": [{"path": "config.json", "size": 1, "digest": "git-sha1:" + "0" * 40}],
        }
    }
    built = []

    def factory(name, spec, config, decoding, **kw):
        built.append(name)
        return MockModel(name, kw["texts"])

    def attempt(dirty, **flags):
        monkeypatch.setattr(runner, "git_state", lambda repo: GitState("f" * 40, dirty=dirty))
        return run_asr(
            RunOptions(model="whisper-x", slices=("*",), **flags),
            slices_config=world.config,
            models_config=ModelsConfig.model_validate(raw),
            metrics_config=load_metrics_config(),
            data_dir=world.data_dir,
            manifests_dir=world.manifests_dir,
            results_dir=world.results_dir,
            repo=tmp_path,
            today=TODAY,
            log=print,
            factory=factory,
            versions={},
        )

    for flags in ({}, {"experiment": True}, {"variant": "beam5"}):
        with pytest.raises(RunError, match="uncommitted changes under src, configs, envs"):
            attempt(True, **flags)
    assert built == []  # refused before a model was even built
    assert not world.results_dir.exists()
    run_dir, record = attempt(False)
    assert (run_dir.parent.name, record.status) == ("runs", "complete")
    assert not record.sessions[0].git_dirty
    beam_dir, beam = attempt(False, variant="beam5")
    assert beam_dir.parent.name == "experiments"
    assert "-whisper-x-dev-forced-beam5-" in beam.run_id
    assert beam.identity.decoding.num_beams == 5


# --- Memory ------------------------------------------------------------------------------


def gpu(used_mib=1474, total_mib=24564):
    from asr_eval.runs import GpuBefore

    return GpuBefore(name="RTX 4090", used_mib=used_mib, total_mib=total_mib,
                     utilization_pct=[3, 4], sampled_over_s=2.9)  # fmt: skip


def test_a_first_batch_that_all_but_fills_the_gpu_stops_the_run():
    from asr_eval.models.base import Vram
    from asr_eval.runner import check_memory

    # What beam-5 at batch 64 did on the 4090: 22,502 MiB reserved beside 1,474 in use.
    with pytest.raises(RunError, match=r"batch 3 left 23976 of 24564 MiB .*of 64 don't fit"):
        check_memory(Vram(allocated_mib=20308, reserved_mib=22502), gpu(), 64, 3)
    # whisper-large-v3 at batch 24: 13,178 reserved. Fine.
    check_memory(Vram(allocated_mib=9064, reserved_mib=13178), gpu(), 24)
    # The limit is nine tenths of the memory, others' use included: 22,107 MiB here.
    check_memory(Vram(allocated_mib=0, reserved_mib=20633), gpu(), 8)
    with pytest.raises(RunError, match="don't fit"):
        check_memory(Vram(allocated_mib=0, reserved_mib=20634), gpu(), 8)
    check_memory(None, gpu(), 8)  # a model with no memory figure (the mock)
    check_memory(Vram(allocated_mib=0, reserved_mib=99999), None, 8)  # no GPU was checked


def test_a_run_whose_first_batch_does_not_fit_fails_after_that_batch(setup):
    from asr_eval.models.base import Vram

    class Greedy(MockModel):
        def vram(self):
            return Vram(allocated_mib=20308, reserved_mib=22502)

    run_dir, record = setup.open()
    with pytest.raises(RunError, match="Use a smaller batch size"):
        transcribe(run_dir, record, Greedy("mock", setup.texts), setup.batches, git=GIT,
                   gpu_before=gpu(), log=setup.logs.append)  # fmt: skip
    stopped = read_record(run_dir)
    assert (stopped.status, stopped.sessions[-1].outcome) == ("running", "failed")
    assert stopped.sessions[-1].vram.reserved_mib == 22502  # what it saw is on record
    assert len(read_hyps(run_dir / HYPS_FILE)) == len(setup.batches[0].recordings)


def test_a_batch_size_can_be_overridden_but_never_on_a_full_run(tmp_path, monkeypatch):
    from asr_eval import runner
    from asr_eval.config import ModelsConfig, load_metrics_config, load_models_config
    from asr_eval.runner import RunOptions, run_asr

    world = make_world(tmp_path, SLICES)
    raw = load_models_config().model_dump()
    raw["models"] = {
        "whisper-x": {
            "backend": "whisper_hf",
            "repo_id": "o/w",
            "revision": "a" * 40,
            "license": "x",
            "dtype": "float16",
            "batch_size": 4,
            "files": [{"path": "config.json", "size": 1, "digest": "git-sha1:" + "0" * 40}],
        }
    }
    monkeypatch.setattr(runner, "git_state", lambda repo: GIT)

    def attempt(**flags):
        return run_asr(
            RunOptions(model="whisper-x", slices=("*",), **flags),
            slices_config=world.config,
            models_config=ModelsConfig.model_validate(raw),
            metrics_config=load_metrics_config(),
            data_dir=world.data_dir,
            manifests_dir=world.manifests_dir,
            results_dir=world.results_dir,
            repo=tmp_path,
            today=TODAY,
            log=print,
            factory=lambda name, spec, config, decoding, **kw: MockModel(name, kw["texts"]),
            versions={},
        )

    with pytest.raises(RunError, match="a full run uses the batch size in configs"):
        attempt(batch_size=2)
    run_dir, record = attempt(batch_size=2, experiment=True)
    assert run_dir.parent.name == "experiments"
    assert record.identity.model.batch_size == 2
    assert {line.batch_n for line in read_hyps(run_dir / HYPS_FILE).values()} == {2}
    _, default = attempt(experiment=True)
    assert default.identity.model.batch_size == 4
    assert default.run_id != record.run_id  # another batch size is another run


# --- Speed figures and a busy GPU ----------------------------------------------------------

QUIET = "GPU load (GPU 0): mean 3% over 2.9 s"
OTHER_JOB = "GPU load (GPU 0): mean 100% over 2.9 s, peak 100% (6 samples): over 10%"


def sampler(*reasons):
    """A GPU check that reports the given reasons for calling the GPU busy (none: quiet)."""
    return lambda: (gpu(), list(reasons))


def test_a_run_on_a_quiet_gpu_from_start_to_end_has_nothing_against_quoting_its_speed(setup):
    run_dir, record = setup.open()
    done = transcribe(run_dir, record, setup.model(), setup.batches, git=GIT, gpu_before=gpu(),
                      log=setup.logs.append, gpu_after=sampler())  # fmt: skip
    session = done.sessions[0]
    assert session.gpu_before == session.gpu_after == gpu()
    assert session.busy_gpu == []
    assert done.totals.speed_caveats == []


def test_a_load_that_arrived_during_the_run_is_seen_at_its_end_and_marks_it(setup):
    closed = []

    class Watched(MockModel):
        def close(self):
            closed.append(True)

    def at_end():
        assert closed, "the model is put down before the GPU is sampled again"
        return gpu(), [OTHER_JOB]

    run_dir, record = setup.open()
    done = transcribe(run_dir, record, Watched("mock", setup.texts), setup.batches, git=GIT,
                      gpu_before=gpu(), log=setup.logs.append, gpu_after=at_end)  # fmt: skip
    assert done.status == "complete"  # the transcripts are fine; the times are not
    assert done.sessions[0].busy_gpu == [f"at the end: {OTHER_JOB}"]
    assert done.totals.speed_caveats == [f"session 1: at the end: {OTHER_JOB}"]
    assert len(read_hyps(run_dir / HYPS_FILE)) == 14


def test_a_run_with_a_failed_session_is_marked_too(setup):
    run_dir, _ = setup.open()
    watched = {"git": GIT, "gpu_before": gpu(), "log": setup.logs.append, "gpu_after": sampler()}
    with pytest.raises(MockFailure):
        failing = setup.model(fail_at_batch=3)
        transcribe(run_dir, read_record(run_dir), failing, setup.batches, **watched)
    done = transcribe(run_dir, read_record(run_dir), setup.model(), setup.batches, **watched)
    assert [session.gpu_after is None for session in done.sessions] == [True, False]
    (caveat,) = done.totals.speed_caveats
    assert caveat == "session 1 failed: the GPU was not sampled at its end"


def test_a_session_stopped_with_ctrl_c_kept_its_time_and_is_not_called_killed(setup):
    # Its caveat must not say "was killed: its time is not in the total": its time is in
    # the total.
    class StoppedByHand(MockModel):
        def transcribe(self, batch, language):
            if len(self.calls) == 2:
                raise KeyboardInterrupt
            return super().transcribe(batch, language)

    run_dir, _ = setup.open()
    watched = {"git": GIT, "gpu_before": gpu(), "log": setup.logs.append, "gpu_after": sampler()}
    with pytest.raises(KeyboardInterrupt):
        stopped = StoppedByHand("mock", setup.texts, mark_batches=True)
        transcribe(run_dir, read_record(run_dir), stopped, setup.batches, **watched)
    done = transcribe(run_dir, read_record(run_dir), setup.model(), setup.batches, **watched)
    first, second = done.sessions
    assert (first.outcome, first.gpu_after) == ("interrupted", None)
    assert first.wall_s is not None
    assert done.totals.wall_s == first.wall_s + second.wall_s  # so its time is in the total
    assert done.totals.speed_caveats == [
        "session 1 was interrupted: the GPU was not sampled at its end"
    ]


def test_a_killed_session_wrote_no_time_and_its_caveat_says_so(setup):
    watched = {"git": GIT, "gpu_before": gpu(), "log": setup.logs.append, "gpu_after": sampler()}
    run_dir, record = setup.open()
    transcribe(run_dir, record, setup.model(), setup.batches, **watched)
    # The files as SIGKILL leaves them: a session that never wrote its end, three lines.
    record = read_record(run_dir)
    session = record.sessions[0].model_copy(
        update={
            "outcome": "running",
            "ended": None,
            "done_after": None,
            "wall_s": None,
            "gpu_after": None,
        }
    )
    killed = record.model_copy(update={"status": "running", "totals": None, "sessions": [session]})
    write_record(run_dir, killed)
    path = run_dir / HYPS_FILE
    path.write_bytes(b"".join(line + b"\n" for line in path.read_bytes().split(b"\n")[:3]))
    done = transcribe(run_dir, read_record(run_dir), setup.model(), setup.batches, **watched)
    first, second = done.sessions
    assert (first.outcome, first.wall_s) == ("interrupted", None)
    assert done.totals.wall_s == second.wall_s  # the killed session's time is nowhere
    assert done.totals.speed_caveats == [
        "session 1 was killed: its time is not in the total, and the GPU was not sampled at its end"
    ]


def test_a_session_that_finished_with_no_sample_at_its_end_says_only_that(setup):
    run_dir, record = setup.open()
    done = transcribe(run_dir, record, setup.model(), setup.batches, git=GIT, gpu_before=gpu(),
                      log=setup.logs.append)  # fmt: skip
    assert done.totals.speed_caveats == ["session 1: the GPU was not sampled at its end"]


def test_a_run_that_never_checked_a_gpu_is_not_judged(setup):
    _, record, _ = setup.run()  # the mock: no GPU, no check
    assert record.totals.speed_caveats is None
    assert record.sessions[0].gpu_after is None


def kept_or_scratch(tmp_path, monkeypatch, *, gpu_check, **flags):
    from asr_eval import runner
    from asr_eval.config import ModelsConfig, load_metrics_config, load_models_config
    from asr_eval.runner import RunOptions, run_asr

    world = make_world(tmp_path, SLICES)
    raw = load_models_config().model_dump()
    raw["models"] = {
        "whisper-x": {
            "backend": "whisper_hf",
            "repo_id": "o/w",
            "revision": "a" * 40,
            "license": "x",
            "dtype": "float16",
            "batch_size": 4,
            "files": [{"path": "config.json", "size": 1, "digest": "git-sha1:" + "0" * 40}],
        }
    }
    monkeypatch.setattr(runner, "git_state", lambda repo: GIT)
    built = []

    def factory(name, spec, config, decoding, **kw):
        built.append(name)
        return MockModel(name, kw["texts"])

    def attempt():
        return run_asr(
            RunOptions(model="whisper-x", slices=("*",), **flags),
            slices_config=world.config,
            models_config=ModelsConfig.model_validate(raw),
            metrics_config=load_metrics_config(),
            data_dir=world.data_dir,
            manifests_dir=world.manifests_dir,
            results_dir=world.results_dir,
            repo=tmp_path,
            today=TODAY,
            log=print,
            factory=factory,
            versions={},
            gpu_check=gpu_check,
            gpu_after=sampler(),
        )

    return world, built, attempt


@pytest.mark.parametrize("flags", [{}, {"experiment": True}, {"variant": "beam5"}])
def test_a_run_that_is_kept_refuses_allow_busy_gpu(tmp_path, monkeypatch, flags):
    world, built, attempt = kept_or_scratch(
        tmp_path, monkeypatch, gpu_check=sampler(), allow_busy_gpu=True, **flags
    )
    with pytest.raises(RunError, match="--allow-busy-gpu is for scratch runs only"):
        attempt()  # refused even though the GPU is quiet: the flag itself is the problem
    assert built == []
    assert not world.results_dir.exists()


def test_a_busy_gpu_stops_a_run_and_a_scratch_run_may_go_ahead_marked(tmp_path, monkeypatch):
    from asr_eval.runner import GpuBusy

    world, _, attempt = kept_or_scratch(tmp_path, monkeypatch, gpu_check=sampler(OTHER_JOB))
    with pytest.raises(GpuBusy, match="mean 100%"):
        attempt()
    (run_dir,) = (world.results_dir / "runs").iterdir()
    assert not (run_dir / HYPS_FILE).exists()  # nothing was transcribed beside another GPU job
    # The record is not left with no session at all: it holds a refused one, with what the
    # check saw, so `run.json` shows what stood in the run's way.
    record = read_record(run_dir)
    (refused,) = record.sessions
    assert (record.status, refused.outcome) == ("running", "refused")
    assert refused.gpu_before == gpu()
    assert refused.busy_gpu == [OTHER_JOB]
    assert (refused.done_before, refused.done_after, refused.wall_s) == (0, 0, None)
    assert (refused.loaded, refused.gpu_after, refused.git_sha) == (None, None, GIT.sha)
    assert refused.ended == refused.started

    _, _, scratch = kept_or_scratch(
        tmp_path / "scratch", monkeypatch, gpu_check=sampler(OTHER_JOB), allow_busy_gpu=True,
        scratch=True,
    )  # fmt: skip
    run_dir, record = scratch()
    assert (run_dir.parent.name, record.status) == ("scratch", "complete")
    assert record.sessions[0].busy_gpu == [OTHER_JOB]
    assert record.totals.speed_caveats == [f"session 1: {OTHER_JOB}"]


def test_a_refused_run_goes_on_when_the_gpu_is_free_and_its_speed_is_not_marked_for_it(
    tmp_path, monkeypatch
):
    from asr_eval.runner import GpuBusy

    seen = {"reasons": [OTHER_JOB]}
    _, _, attempt = kept_or_scratch(
        tmp_path, monkeypatch, gpu_check=lambda: (gpu(), list(seen["reasons"]))
    )
    for _ in range(2):
        with pytest.raises(GpuBusy):
            attempt()
    seen["reasons"] = []
    run_dir, record = attempt()  # the same command, once the other GPU job has gone
    assert [session.outcome for session in record.sessions] == ["refused", "refused", "complete"]
    assert [session.busy_gpu for session in record.sessions] == [[OTHER_JOB], [OTHER_JOB], []]
    done = record.sessions[-1]
    assert (done.done_before, done.done_after) == (0, 14)
    # The refused sessions did no work: they add no time, and the other GPU job they saw is no
    # reason to doubt the times of the session that ran on a quiet GPU, sampled at both ends.
    assert record.totals.wall_s == done.wall_s
    assert record.totals.speed_caveats == []
    assert len(read_hyps(run_dir / HYPS_FILE)) == 14


def test_a_finished_run_is_found_before_its_model_is_built(tmp_path, monkeypatch):
    # Building a pinned model hashes every one of its files again (3 GB for
    # whisper-large-v3), so re-issuing a finished run's command must find that there is
    # nothing to do before it builds one.
    checks = []

    def check():
        checks.append(True)
        return gpu(), []

    _, built, attempt = kept_or_scratch(tmp_path, monkeypatch, gpu_check=check)
    run_dir, record = attempt()
    assert (built, len(checks)) == (["whisper-x"], 1)
    assert attempt() == (run_dir, record)
    assert (built, len(checks)) == (["whisper-x"], 1)  # not built, and the GPU not sampled


# --- Further edge cases --------------------------------------------------------------------


def test_memory_is_checked_after_every_batch_not_only_the_first(setup):
    # For Whisper the first batch is not the peak: memory follows how much text is decoded,
    # and a hypothesis that loops to the token limit can come in any batch.
    from asr_eval.models.base import Vram

    class Swelling(MockModel):
        def vram(self):
            reserved = 22_502 if len(self.calls) >= 3 else 5_000
            return Vram(allocated_mib=reserved - 500, reserved_mib=reserved)

    run_dir, record = setup.open()
    with pytest.raises(RunError, match=r"batch 2 left 23976 of 24564 MiB"):
        transcribe(run_dir, record, Swelling("mock", setup.texts), setup.batches, git=GIT,
                   gpu_before=gpu(), log=setup.logs.append)  # fmt: skip
    stopped = read_record(run_dir)
    assert stopped.sessions[-1].outcome == "failed"
    assert stopped.sessions[-1].vram.reserved_mib == 22_502  # on record before it stopped
    assert len(read_hyps(run_dir / HYPS_FILE)) == sum(len(b.recordings) for b in setup.batches[:3])


def test_a_complete_run_without_its_hypotheses_says_so_and_a_damaged_one_is_an_error(setup):
    run_dir, record, _ = setup.run()
    path = run_dir / HYPS_FILE
    whole = path.read_bytes()
    lines = whole.split(b"\n")[:-1]

    path.write_bytes(b"".join(line + b"\n" for line in lines[:9]))  # five lines gone
    with pytest.raises(
        RunError, match="marked complete, but its hyps.jsonl holds 9 of its 14".replace(".", "[.]")
    ):
        setup.run()
    path.write_bytes(whole[:-40])  # cut mid-line
    with pytest.raises(RunError, match="half-written line"):
        setup.run()
    path.unlink()  # another machine: the file is never committed
    setup.logs.clear()
    _, again, model = setup.run()
    assert again == record
    assert model.calls == []
    assert any("is not on this machine" in message for message in setup.logs)


def test_a_run_resumed_on_another_setup_is_refused(setup):
    from asr_eval.models.base import LoadInfo

    class Versioned(MockModel):
        def __init__(self, *args, cudnn, **kwargs):
            super().__init__(*args, **kwargs)
            self.cudnn = cudnn

        def load(self):
            versions = {"torch": "2.15.0+cu132", "cudnn": self.cudnn}
            return LoadInfo(backend="mock", device="cpu", dtype="float16", attention="sdpa",
                            load_s=0.3, versions=versions)  # fmt: skip

    with pytest.raises(MockFailure):
        setup.run(Versioned("mock", setup.texts, cudnn="92600", fail_at_batch=3, mark_batches=True))
    run_dir, _ = setup.open()
    before = (run_dir / HYPS_FILE).read_bytes()
    with pytest.raises(RunError, match="started on another setup than it would be resumed on"):
        setup.run(Versioned("mock", setup.texts, cudnn="93000", mark_batches=True))
    assert (run_dir / HYPS_FILE).read_bytes() == before  # nothing decoded on the other setup
    _, record, _ = setup.run(Versioned("mock", setup.texts, cudnn="92600", mark_batches=True))
    assert record.status == "complete"  # the same setup, however long it took to load


def test_a_run_of_some_slices_blocks_only_runs_that_share_one_of_them(tmp_path, monkeypatch):
    world, _, attempt = kept_or_scratch(tmp_path, monkeypatch, gpu_check=sampler())
    run_dir, _ = attempt()  # every slice, kept in results/runs/
    assert run_dir.parent.name == "runs"

    def other(slices, batch_size):
        from asr_eval.config import WhisperModel

        spec = WhisperModel(
            backend="whisper_hf", repo_id="o/w", revision="a" * 40, license="x", dtype="float16",
            batch_size=batch_size,
            files=[{"path": "config.json", "size": 1, "digest": "git-sha1:" + "0" * 40}],
        )  # fmt: skip
        works = gather(world.config, slices, "dev", limit=None, report=world.report,
                       data_dir=world.data_dir, manifests_dir=world.manifests_dir)  # fmt: skip
        return identity_for("whisper-x", spec, works, split="dev", lang="forced", decoding=GREEDY,
                            variant=None, versions={}, seed=1234)  # fmt: skip

    with pytest.raises(RunError, match=r"with 1 of this run's slices \(ja/cv\)"):
        open_run(world.results_dir, other(["ja/cv"], 8), today=TODAY, log=print)
    # The same model on the same slice at the same settings is the same run only if every
    # slice is the same: a subset is another run, and shares its slices with the first.
    with pytest.raises(RunError, match="already holds"):
        open_run(world.results_dir, other(["ja/cv", "en/fleurs"], 4), today=TODAY, log=print)


def test_a_decoding_variant_never_runs_on_test(tmp_path, monkeypatch):
    from asr_eval import runner
    from asr_eval.config import MetricsConfig, load_metrics_config, load_models_config
    from asr_eval.runner import RunOptions, run_asr

    world = make_world(tmp_path, SLICES, split="test")
    languages = ["en", "es", "ja", "zh-en"]
    frozen = MetricsConfig.model_validate(
        {
            **load_metrics_config().model_dump(),
            "parentheses": dict.fromkeys(languages, "drop"),
            "numbers": dict.fromkeys(languages, "as_written"),
        }
    )
    monkeypatch.setattr(runner, "git_state", lambda repo: GIT)

    def attempt(**flags):
        return run_asr(
            RunOptions(model="mock", slices=("*",), split="test", **flags),
            slices_config=world.config,
            models_config=load_models_config(),
            metrics_config=frozen,
            data_dir=world.data_dir,
            manifests_dir=world.manifests_dir,
            results_dir=world.results_dir,
            repo=tmp_path,
            today=TODAY,
            log=print,
            factory=lambda name, spec, config, decoding, **kw: MockModel(name, kw["texts"]),
            versions={},
        )

    with pytest.raises(RunError, match="'beam5' is measured on dev only"):
        attempt(variant="beam5")  # even with every rule frozen
    assert not world.results_dir.exists()
    _, record = attempt()  # the default decoding may run on test once the rules are frozen
    assert record.status == "complete"


def test_fresh_does_not_remove_a_run_another_process_is_writing(tmp_path, monkeypatch):
    from asr_eval.runs import HypStore

    _, _, first = kept_or_scratch(tmp_path, monkeypatch, gpu_check=sampler(), scratch=True)
    run_dir, _ = first()
    writer = HypStore(run_dir / HYPS_FILE)
    writer.lock()  # another session of the same run, mid-write
    try:
        _, _, again = kept_or_scratch(
            tmp_path, monkeypatch, gpu_check=sampler(), scratch=True, fresh=True
        )
        with pytest.raises(RunError, match="another process is writing"):
            again()
        assert len(read_hyps_unlocked(run_dir / HYPS_FILE)) == 14
    finally:
        writer.close()
    _, record = again()  # free now: removed and transcribed anew
    assert record.status == "complete"


def read_hyps_unlocked(path):
    return [line for line in path.read_bytes().split(b"\n") if line]


def test_the_identity_built_for_a_real_run_carries_everything_that_decides_a_transcript(tmp_path):
    # Not hand-built identities: the function a run uses, fed one change at a time.
    from asr_eval.config import WhisperModel
    from asr_eval.runs import fingerprint

    world = make_world(tmp_path, SLICES)

    def works(config=None):
        return gather(config or world.config, ["*"], "dev", limit=None, report=world.report,
                      data_dir=world.data_dir, manifests_dir=world.manifests_dir)  # fmt: skip

    base_spec = {
        "backend": "whisper_hf", "repo_id": "o/w", "revision": "a" * 40, "license": "x",
        "dtype": "float16", "batch_size": 8, "attention": "sdpa",
        "files": [{"path": "config.json", "size": 1, "digest": "git-sha1:" + "0" * 40}],
    }  # fmt: skip
    base = {
        "split": "dev", "lang": "forced", "decoding": GREEDY, "variant": None,
        "versions": {"torch": "2.15.0", "transformers": "5.23.0"}, "seed": 1234,
    }  # fmt: skip

    def built(spec=None, slices=None, **changes):
        made = WhisperModel(**{**base_spec, **(spec or {})})
        return fingerprint(
            identity_for("whisper-x", made, slices or works(), **{**base, **changes})
        )

    same = built()
    assert built() == same
    other_file = [{"path": "config.json", "size": 2, "digest": "git-sha1:" + "1" * 40}]
    english = world.config.model_dump()
    for spec in english["slices"]:
        if spec["source"] == "ascend":
            spec["decode_language"] = "en"
    changed = [
        built(spec={"revision": "b" * 40}),
        built(spec={"dtype": "float32"}),
        built(spec={"batch_size": 16}),
        built(spec={"attention": "eager"}),
        built(spec={"files": other_file}),  # the same commit, another file behind it
        built(versions={"torch": "2.15.0", "transformers": "5.23.1"}),
        built(decoding=DecodingConfig(num_beams=5, max_new_tokens=440), variant="beam5"),
        built(decoding=DecodingConfig(num_beams=1, max_new_tokens=256), experiment=True),
        built(lang="auto"),
        built(slices=works(type(world.config).model_validate(english))),  # decoded as English
        built(slices=works()[:-1]),  # one slice fewer
        built(limit=1),
        built(scratch=True, tag="again"),
        built(backend_config={"language_names_sha256": "c" * 64}),
    ]
    assert same not in changed
    assert len(set(changed)) == len(changed)
    assert built(backend_config={}) == same  # an empty one is left out: old runs keep theirs


def test_whatever_byte_a_kill_stops_at_the_run_resumes_to_the_same_transcripts(tmp_path, reference):
    # Every state a kill can leave is a prefix of the file. Each ninth byte, and the bytes
    # around every line end, are tried: resume, then compare with an uninterrupted run.
    setup = Setup(make_world(tmp_path / "world", SLICES))
    run_dir, record, _ = setup.run()
    whole = (run_dir / HYPS_FILE).read_bytes()
    ends = [i + 1 for i, byte in enumerate(whole) if byte == 10]
    cuts = sorted(
        {*range(0, len(whole), 9), *(e + d for e in ends for d in (-1, 0, 1))} - {len(whole)}
    )
    assert len(cuts) > 200
    started = record.model_copy(update={"status": "running", "totals": None, "sessions": []})
    for cut in cuts:
        write_record(run_dir, started)
        (run_dir / HYPS_FILE).write_bytes(whole[:cut])
        done = transcribe(run_dir, started, setup.model(), setup.batches, git=GIT,
                          gpu_before=None, log=lambda message: None)  # fmt: skip
        assert done.status == "complete", cut
        assert texts_of(run_dir) == reference, cut  # read_hyps raises on an ID twice


def test_a_hypothesis_cut_at_the_token_limit_is_counted_in_the_totals(setup):
    class Cut(MockModel):
        def transcribe(self, batch, language):
            hyps = super().transcribe(batch, language)
            return [
                Hypothesis(h.text, None, 0.0, n_tokens=440, truncated=a.id.endswith("a1"))
                for a, h in zip(batch, hyps, strict=True)
            ]

    run_dir, record, _ = setup.run(Cut("mock", setup.texts))
    assert record.totals.truncated == 1
    assert sum(line.truncated for line in read_hyps(run_dir / HYPS_FILE).values()) == 1


def test_a_folder_with_this_runs_suffix_and_another_runs_record_is_not_taken_for_it(setup):
    from asr_eval.runs import find_same, fingerprint

    other = Setup(setup.world, tag="another")
    theirs = open_run(
        setup.world.results_dir / "elsewhere", other.identity, today=TODAY, log=print
    )[1]
    clash = (
        setup.world.results_dir
        / "scratch"
        / f"20261101-mock-dev-forced-{fingerprint(setup.identity)[:8]}"
    )
    write_record(clash, theirs)  # eight digits in common, as a collision would have it
    with pytest.raises(RunError, match="shares its fingerprint's first 8 digits"):
        find_same(setup.world.results_dir, setup.identity)
