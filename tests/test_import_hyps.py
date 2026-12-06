"""`asr-eval import-hyps`: transcripts made outside the harness, scored like any run."""

import hashlib
import json
from datetime import date

import pytest
from run_fixture import SLICES, make_world
from test_scoring import HEARD, METRICS, metrics_with, run_world, score
from typer.testing import CliRunner

from asr_eval import runner as runner_module
from asr_eval.cli import app
from asr_eval.config import load_models_config, valid_model_name
from asr_eval.models.imported import check_meta, import_hyps, parse_import
from asr_eval.runner import GitState
from asr_eval.runs import HYPS_FILE, RunError, read_hyps, read_record
from asr_eval.scoring import NotFrozen

MODELS = load_models_config()
TODAY = date(2026, 11, 14)
CLEAN = GitState(sha="f" * 40, dirty=False)
META = {"tool": "some-recognizer 1.2"}
runner = CliRunner()
# The fixture's withheld slice holds two of three recordings: far too few for a file that
# is kept to say anything about it (tests/test_results_committed.py). A kept import is
# scored on the other slices.
OPEN = [name for name in SLICES if "/born-" not in name]


@pytest.fixture(autouse=True)
def _a_clean_tree(monkeypatch):
    """The command asks git about this repo. These tests are not about its state."""
    monkeypatch.setattr(runner_module, "git_state", lambda repo: CLEAN)


def heard_lines(world, names=SLICES, heard=HEARD):
    """One line per recording of the named slices: what test_scoring's mock hears."""
    texts = {utt.id: utt.ref_text for name in names for utt in world.utterances(name)}
    texts.update({utt_id: text for utt_id, text in heard.items() if utt_id in texts})
    return [{"id": utt_id, "text": text} for utt_id, text in sorted(texts.items())]


def write(path, lines):
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    return path


def bring_in(world, file, *, system="outside-asr", patterns=("*",), kind="full", **options):
    settings = {"split": "dev", "lang": "forced", "meta": META, "git": CLEAN,
                "metrics_config": METRICS, **options}  # fmt: skip
    return import_hyps(
        file, system=system, patterns=patterns, kind=kind, slices_config=world.config,
        models_config=MODELS, data_dir=world.data_dir, manifests_dir=world.manifests_dir,
        results_dir=world.results_dir, today=TODAY, log=print, **settings,
    )  # fmt: skip


@pytest.fixture
def world(tmp_path):
    return make_world(tmp_path / "world", SLICES)


def test_imported_text_scores_exactly_as_the_same_text_from_a_harness_run(world, tmp_path):
    file = write(tmp_path / "outside.jsonl", heard_lines(world, OPEN))
    run_dir, record = bring_in(world, file, patterns=OPEN)
    assert run_dir.parent.name == "runs"  # an outside system is reported like any other
    assert record.run_id.startswith("20261114-outside-asr-dev-forced-")
    imported = score(world, run_dir, record)

    harness_world, harness_dir, harness_record = run_world(tmp_path / "harness")
    native = score(harness_world, harness_dir, harness_record)
    assert imported["slices"] == {name: native["slices"][name] for name in OPEN}
    assert imported["hypotheses_sha256"] == native["hypotheses_sha256"]
    assert imported["slices"]["en/fleurs"]["rows"][0]["rate"] == 6 / 22  # test_scoring's golden


def test_the_record_says_where_the_transcripts_came_from(world, tmp_path):
    file = write(tmp_path / "outside.jsonl", heard_lines(world))
    meta = {"tool": "some-recognizer 1.2", "precision": "4-bit", "peak_memory_mb": 812}
    run_dir, record = bring_in(world, file, meta=meta)
    assert record.status == "complete"
    assert record.sessions == []
    assert record.identity.model.name == "outside-asr"
    assert record.identity.model.backend == "imported"
    assert record.identity.decoding is None
    source = record.identity.imported
    assert source.file_name == "outside.jsonl"
    assert source.sha256 == hashlib.sha256(file.read_bytes()).hexdigest()
    assert (source.lines, source.meta) == (14, meta)
    assert read_record(run_dir) == record
    assert record.harness["git_sha"] == "f" * 40  # the commit it came in on
    assert record.totals.recordings == 14
    assert record.totals.empty == 1  # an empty transcript is a result, and is counted
    assert record.totals.rtfx is None  # no latencies were given
    text = (run_dir / "run.json").read_text()
    assert "fleurs/en_us/a1" not in text  # no recording ID in the committed record


def test_text_language_and_latency_are_stored_as_given(world, tmp_path):
    lines = heard_lines(world, ["ja/cv"])
    lines[0].update(
        text="  ねこが 窓で踊ります ", latency_s=0.25, detected="ja"
    )  # neko ga mado de odorimasu
    lines[1].update(latency_s=0.3, detected=None)
    file = write(tmp_path / "ja.jsonl", lines)
    run_dir, record = bring_in(world, file, patterns=["ja/cv"])
    hyps = read_hyps(run_dir / HYPS_FILE)
    first = hyps["common_voice/ja/c1"]
    assert first.text == "  ねこが 窓で踊ります "  # untouched, spaces and all
    assert (first.language, first.detected, first.latency_s) == ("ja", "ja", 0.25)
    assert first.duration_s == 0.6  # from the manifest, not from the file
    assert (first.batch, first.batch_n, first.batch_s) == (None, None, None)
    # 1.1 s of audio in 0.55 s of reported time.
    assert record.totals.rtfx == pytest.approx(2.0)
    assert record.totals.detected == {"ja": 1}


def test_an_auto_import_stores_no_forced_language(world, tmp_path):
    file = write(tmp_path / "ja.jsonl", heard_lines(world, ["ja/cv"]))
    run_dir, record = bring_in(world, file, patterns=["ja/cv"], lang="auto")
    assert "-outside-asr-dev-auto-" in record.run_id
    assert {hyp.language for hyp in read_hyps(run_dir / HYPS_FILE).values()} == {None}


def test_a_byte_order_mark_and_blank_lines_are_tolerated(world, tmp_path):
    lines = heard_lines(world, ["ja/cv"])
    body = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n\n"
    file = tmp_path / "bom.jsonl"
    file.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
    _, record = bring_in(world, file, patterns=["ja/cv"])
    assert record.totals.recordings == 2


# --- Refusals ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            b'{"id": "x/a", "text": "uno"}\n{"id": "x/a", "text": "uno"}\n',
            "line 2: x/a is there twice",
        ),
        (b'{"id": "x/a", "text": "uno", "speaker": "s1"}\n', r"line 1: unknown keys \['speaker'\]"),
        (b'{"id": "x/a"}\n', "line 1: `text` must be a string"),
        (b'{"id": "x/a", "text": null}\n', "line 1: `text` must be a string"),
        (b'{"id": "x/a", "text": 5}\n', "line 1: `text` must be a string"),
        (b'{"text": "uno"}\n', "line 1: `id` must be a recording ID"),
        (b'{"id": "", "text": "uno"}\n', "line 1: `id` must be a recording ID"),
        (b'{"id": "x/a", "text": "uno", "latency_s": "fast"}\n', "`latency_s` must be a number"),
        (b'{"id": "x/a", "text": "uno", "latency_s": true}\n', "`latency_s` must be a number"),
        (b'{"id": "x/a", "text": "uno", "latency_s": -0.5}\n', "`latency_s` must be a number"),
        (b'{"id": "x/a", "text": "uno", "latency_s": 1e999}\n', "`latency_s` must be a number"),
        (b'{"id": "x/a", "text": "uno", "latency_s": NaN}\n', "line 1: not JSON: NaN is not"),
        (b'{"id": "x/a", "text": "uno", "latency_s": Infinity}\n', "line 1: not JSON: Infinity"),
        (b'{"id": "x/a", "text": "\\ud800"}\n', "can't be stored as UTF-8"),  # a lone surrogate
        (b'{"id": "x/a", "text": "uno", "detected": 3}\n', "`detected` must be a language"),
        (b'["x/a", "uno"]\n', "line 1: not a JSON object"),
        (b"x/a\tuno\n", "line 1: not JSON"),
        (b'{"id": "x/a", "text": "u\x00no"}\n', "holds a NUL byte"),
        (b'{"id": "x/a", "text": "\xff"}\n', "is not UTF-8"),
    ],
)
def test_a_doubtful_file_is_refused_with_its_line_number(data, message):
    with pytest.raises(RunError, match=message):
        parse_import(data, "outside.jsonl")


def test_an_id_the_slices_do_not_hold_is_refused(world, tmp_path):
    lines = [*heard_lines(world), {"id": "fleurs/en_us/zz", "text": "uno"}]
    with pytest.raises(RunError, match=r"1 IDs are not in the dev manifests.*fleurs/en_us/zz"):
        bring_in(world, write(tmp_path / "outside.jsonl", lines))
    # A recording of a slice that was not named is unknown too.
    file = write(tmp_path / "all.jsonl", heard_lines(world))
    with pytest.raises(RunError, match="IDs are not in the dev manifests"):
        bring_in(world, file, patterns=["ja/cv"])
    assert not world.results_dir.exists()


def test_a_slice_covered_in_part_is_refused(world, tmp_path):
    lines = [line for line in heard_lines(world) if line["id"] != "fleurs/en_us/a3"]
    with pytest.raises(RunError, match="doesn't cover every recording of: en/fleurs 3 of 4"):
        bring_in(world, write(tmp_path / "outside.jsonl", lines))
    assert not world.results_dir.exists()


@pytest.mark.parametrize(
    ("system", "message"),
    [("mock", "is a model of this harness"), ("Outside ASR", "a system name looks like")],
)
def test_the_system_needs_a_name_of_its_own(world, tmp_path, system, message):
    file = write(tmp_path / "outside.jsonl", heard_lines(world))
    with pytest.raises(RunError, match=message):
        bring_in(world, file, system=system)


# --- Nothing is overwritten -------------------------------------------------------------


def test_the_same_file_again_is_left_alone_and_a_changed_one_is_not_let_in(world, tmp_path):
    lines = heard_lines(world)
    file = write(tmp_path / "outside.jsonl", lines)
    run_dir, record = bring_in(world, file)
    before = (run_dir / HYPS_FILE).read_bytes()
    assert bring_in(world, file) == (run_dir, record)
    assert (run_dir / HYPS_FILE).read_bytes() == before

    lines[0]["text"] = "something else"
    changed = write(tmp_path / "outside.jsonl", lines)
    with pytest.raises(RunError, match=r"already holds .*pass --experiment"):
        bring_in(world, changed)  # the report would have two answers for one system
    assert (run_dir / HYPS_FILE).read_bytes() == before
    kept, other = bring_in(world, changed, kind="experiment")
    assert kept.parent.name == "experiments"
    assert other.run_id != record.run_id
    renamed, _ = bring_in(world, changed, system="outside-asr-v2")
    assert renamed.parent.name == "runs"


# --- The command ------------------------------------------------------------------------


def dirs(world):
    return ["--data-dir", str(world.data_dir), "--manifests-dir", str(world.manifests_dir),
            "--results-dir", str(world.results_dir)]  # fmt: skip


def test_the_command_stores_then_scores(world, tmp_path):
    file = write(tmp_path / "outside.jsonl", heard_lines(world, OPEN))
    meta = tmp_path / "meta.json"
    meta.write_text('{"tool": "some-recognizer 1.2"}')
    named = [part for name in OPEN for part in ("--slices", name)]
    command = ["import-hyps", str(file), "--system", "outside-asr", *named,
               "--meta", str(meta), *dirs(world)]  # fmt: skip
    result = runner.invoke(app, command, env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    (run_dir,) = (world.results_dir / "runs").iterdir()
    assert f"run_id: {run_dir.name}" in result.output
    scores = json.loads((run_dir / "scores.json").read_text())
    assert scores["slices"]["es/slr/ar"]["rows"][0]["rate"] == 1 / 17
    assert read_record(run_dir).identity.imported.meta == {"tool": "some-recognizer 1.2"}
    again = runner.invoke(app, command, env={"COLUMNS": "200"})
    assert again.exit_code == 0
    assert "already imported" in again.output


def test_the_command_reports_a_bad_file_or_bad_meta(world, tmp_path):
    file = write(tmp_path / "outside.jsonl", heard_lines(world)[:-1])
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps(META))
    base = ["import-hyps", str(file), "--system", "outside-asr", "--slices", "*", *dirs(world)]
    short = runner.invoke(app, [*base, "--meta", str(meta)])
    assert short.exit_code == 1
    assert "doesn't cover every recording" in short.output
    bare = runner.invoke(app, base)
    assert bare.exit_code == 1
    assert "an import that is kept needs --meta" in bare.output
    for text, message in (("[1, 2]", "must hold one JSON object"), ('{"rtf": NaN}', "NaN is not")):
        meta.write_text(text)
        refused = runner.invoke(app, [*base, "--meta", str(meta)])
        assert refused.exit_code == 1
        assert message in refused.output
    missing = runner.invoke(app, ["import-hyps", str(tmp_path / "nope.jsonl"), *base[2:]])
    assert missing.exit_code == 1
    assert not world.results_dir.exists()


def lines_of_the_test_split(world):
    lines = [{"id": utt.id, "text": utt.ref_text} for name in SLICES
             for utt in world.utterances(name, "test")]  # fmt: skip
    return list({line["id"]: line for line in lines}.values())


@pytest.mark.usefixtures("no_rule_frozen")
def test_test_transcripts_are_refused_until_the_rules_are_frozen_and_nothing_is_stored(tmp_path):
    # The refusal comes before anything is stored, not at scoring, when a complete kept run
    # would already exist. `asr-eval run` refuses test audio before it makes anything, and
    # an import does the same.
    world = make_world(tmp_path / "world", SLICES, split="test")
    file = write(tmp_path / "outside.jsonl", lines_of_the_test_split(world))
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps(META))
    command = ["import-hyps", str(file), "--system", "outside-asr", "--slices", "*",
               "--split", "test", "--meta", str(meta), *dirs(world)]  # fmt: skip
    result = runner.invoke(app, command)
    assert result.exit_code == 2
    assert "STOPPED" in result.output
    assert "not frozen for en, es, ja, zh-en" in result.output
    assert not world.results_dir.exists()  # no run is left to stand in a later import's way


def test_a_test_import_is_stored_once_every_language_in_it_is_frozen(tmp_path):
    world = make_world(tmp_path / "world", SLICES, split="test")
    file = write(tmp_path / "outside.jsonl", lines_of_the_test_split(world))
    with pytest.raises(NotFrozen, match="not frozen for en, es, ja, zh-en"):
        bring_in(world, file, split="test")
    half = metrics_with(parentheses={"ja": "drop"}, numbers={"ja": "as_written"})
    with pytest.raises(NotFrozen, match="not frozen for en, es, zh-en"):
        bring_in(world, file, split="test", metrics_config=half)  # all or nothing
    assert not world.results_dir.exists()
    ja = write(
        tmp_path / "ja.jsonl",
        [line for line in lines_of_the_test_split(world) if "/ja/" in line["id"]],
    )
    run_dir, record = bring_in(world, ja, split="test", patterns=["ja/cv"], metrics_config=half)
    assert (run_dir.parent.name, record.identity.split, record.status) == (
        "runs", "test", "complete",
    )  # fmt: skip


# --- File edge cases, and what --meta and a system name may hold ---------------------------


def test_a_transcript_may_hold_a_line_separator_character(world, tmp_path):
    # U+2028 and U+0085 end a line for `str.splitlines`, not for JSON lines.
    odd = "ichi" + chr(0x2028) + "ni" + chr(0x85) + "san"
    lines = heard_lines(world, ["ja/cv"])
    lines[0]["text"] = odd
    file = tmp_path / "ja.jsonl"
    file.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    assert chr(0x2028) in file.read_text()  # raw in the file, not escaped
    run_dir, _ = bring_in(world, file, patterns=["ja/cv"])
    assert read_hyps(run_dir / HYPS_FILE)["common_voice/ja/c1"].text == odd


def test_windows_line_endings_are_tolerated():
    rows = parse_import(b'{"id": "x/a", "text": "uno"}\r\n{"id": "x/b", "text": "dos"}\r\n', "f")
    assert [row["text"] for row in rows.values()] == ["uno", "dos"]


def test_a_refused_file_leaves_nothing_behind(world, tmp_path):
    lines = heard_lines(world, ["ja/cv"])
    file = tmp_path / "ja.jsonl"
    body = "".join(json.dumps(line) + "\n" for line in lines)
    file.write_text(body.replace(json.dumps(lines[0]["text"]), '"' + chr(92) + 'ud800"'))
    with pytest.raises(RunError, match="can't be stored as UTF-8"):
        bring_in(world, file, patterns=["ja/cv"])
    assert not world.results_dir.exists()


def test_an_import_that_is_kept_needs_its_settings_and_a_committed_tree(world, tmp_path):
    file = write(tmp_path / "outside.jsonl", heard_lines(world))
    with pytest.raises(RunError, match="an import that is kept needs --meta"):
        bring_in(world, file, meta={})
    with pytest.raises(RunError, match="uncommitted changes under src, configs, envs"):
        bring_in(world, file, git=GitState(sha="f" * 40, dirty=True))
    with pytest.raises(RunError, match="an import that is kept needs --meta"):
        bring_in(world, file, meta={}, kind="experiment")
    assert not world.results_dir.exists()
    run_dir, record = bring_in(world, file, meta={}, kind="scratch",
                               git=GitState(sha=None, dirty=True))  # fmt: skip
    assert run_dir.parent.name == "scratch"
    assert "git_sha" not in record.harness


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ([1, 2], "must hold one JSON object"),
        ({"first": "speech-massive/es-ES/11"}, "looks like a recording ID"),
        ({"clips": [{"id": " fleurs/en_us/7"}]}, "looks like a recording ID"),
        ({"common_voice/ja/c1": 0.3}, "looks like a recording ID"),
        ({"log": "x" * 20_000}, "over the 16,384 a record carries"),
        # An ID that is not at the start of its string.
        (
            {"notes": "2 clips run again: speech-massive/es-ES/11, speech-massive/es-ES/13"},
            "looks like a recording ID",
        ),
        ({"failed": json.dumps(["speech-massive/es-ES/11"])}, "looks like a recording ID"),
        ({"log": "slowest=openslr/arf_1_01 (0.9 s)"}, "looks like a recording ID"),
        ({"timings": {"note": ["warm-up", "then ascend/ses9_spk1_L1_0.1_0.5"]}}, "looks like a"),
    ],
)
def test_meta_is_for_settings_not_for_anything_about_a_recording(meta, message):
    with pytest.raises(RunError, match=message):
        check_meta(meta)


@pytest.mark.parametrize(
    "meta",
    [
        {"failed": "es-ES/11 and es-ES/13"},  # the source left off
        {"slowest": "/Users/me/audio16k/speech-massive/es-ES/12.flac"},  # inside a path
        {"note": "arf_1_01.wav took 3 s"},  # a file name, with no slash at all
        {"clips": [{"name": "ses9_spk1_L1_0.1_0.5"}]},
        {"es-ES/13": 0.4},  # as a key
    ],
)
def test_meta_that_names_a_recording_of_the_run_in_any_form_is_refused(world, tmp_path, meta):
    # Forms of an ID with no source in front, which no pattern can
    # know. The run's own recordings are known, so they are looked for by name. For a
    # withheld slice a name in the committed record would say who is in it.
    assert check_meta(meta) is meta  # the shape alone gives none of these away
    file = write(tmp_path / "outside.jsonl", heard_lines(world))
    with pytest.raises(RunError, match="--meta names a recording of this run"):
        bring_in(world, file, meta=meta)
    assert not world.results_dir.exists()


def test_meta_that_only_resembles_a_recording_passes(world, tmp_path):
    # Slice names, dates, counts. `11` and `13` are MASSIVE numbers of this run's
    # recordings, and as bare numbers they can't be told from a setting: that is the limit
    # of the check, and `native_names` states it.
    meta = {
        "tool": "mlx-whisper 0.4.3",
        "slices": ["ja/cv", "zh-en/ascend/en", "es-es/smassive"],
        "date": "2026-11-14",
        "threads": "11",
        "note": "13 clips per batch, es-ES voices",
    }
    file = write(tmp_path / "outside.jsonl", heard_lines(world))
    _, record = bring_in(world, file, meta=meta)
    assert record.identity.imported.meta == meta


def test_what_a_recording_is_called_without_its_source():
    from asr_eval.models.imported import native_names

    assert native_names("speech-massive/es-ES/1597") == {"speech-massive/es-ES/1597", "es-ES/1597"}
    assert native_names("common_voice/ja/common_voice_ja_204") == {
        "common_voice/ja/common_voice_ja_204", "ja/common_voice_ja_204", "common_voice_ja_204",
    }  # fmt: skip
    assert native_names("openslr/arf_1_01") == {"openslr/arf_1_01", "arf_1_01"}
    assert native_names("openslr/arf_1") == {"openslr/arf_1"}  # too short to stand alone


def test_meta_about_the_system_passes_as_it_is():
    meta = {"tool": "mlx-whisper 0.4.3", "bits": 4, "slices": ["ja/cv", "zh-en/ascend/en"],
            "timings": {"real_time_factor": 0.07, "peak_memory_mb": 812}}  # fmt: skip
    assert check_meta(meta) is meta


@pytest.mark.parametrize("name", ["mlx\n", "mlx ", "Mlx", "", "a/b", "a..b"])
def test_a_system_name_is_checked_whole(name):
    assert not valid_model_name(name)  # a trailing newline once slipped through
    assert valid_model_name("mlx-whisper-small-4bit")
