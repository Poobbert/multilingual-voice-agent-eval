"""A run's identity, its ID, where it lives, and the hypothesis file."""

import multiprocessing
from datetime import date

import pytest
from pydantic import ValidationError

from asr_eval.config import DecodingConfig
from asr_eval.runs import (
    HypLine,
    HypStore,
    Identity,
    ModelRef,
    RunError,
    RunRecord,
    SliceRef,
    find_run,
    find_same,
    fingerprint,
    read_hyps,
    read_record,
    rivals,
    run_id_for,
    write_record,
)

GREEDY = DecodingConfig(num_beams=1, max_new_tokens=440)


MODEL = ModelRef(
    name="whisper-small", backend="whisper_hf", revision="a" * 40, dtype="float16", batch_size=64
)


def identity(**changes):
    fields = {
        "kind": "full",
        "model": MODEL,
        "versions": {"torch": "2.15.0", "transformers": "5.23.0"},
        "decode_version": "1",
        "variant": None,
        "decoding": GREEDY,
        "lang": "forced",
        "split": "dev",
        "slices": {"ja/cv": SliceRef(manifest_sha256="b" * 64, utterances=2, decode_language="ja")},
    }
    return Identity(**{**fields, **changes})


def record_for(ident, day=date(2026, 11, 14), **changes):
    fields = {
        "run_id": run_id_for(day, ident),
        "kind": ident.kind,
        "status": "running",
        "created": day.isoformat(),
        "fingerprint": fingerprint(ident),
        "identity": ident,
        "harness": {"asr_eval": "0", "norm_version": "1", "metric_version": "1"},
    }
    return RunRecord(**{**fields, **changes})


# --- Identity and ID ---------------------------------------------------------------------


def test_the_run_id_names_the_model_the_split_the_language_mode_and_the_fingerprint():
    ident = identity()
    fp = fingerprint(ident)
    assert len(fp) == 64
    assert run_id_for(date(2026, 11, 14), ident) == f"20261114-whisper-small-dev-forced-{fp[:8]}"
    beam = identity(kind="experiment", variant="beam5",
                    decoding=DecodingConfig(num_beams=5, max_new_tokens=440))  # fmt: skip
    assert run_id_for(date(2026, 1, 2), beam) == (
        f"20260102-whisper-small-dev-forced-beam5-{fingerprint(beam)[:8]}"
    )


def test_the_fingerprint_ignores_the_day_and_field_order():
    assert fingerprint(identity()) == fingerprint(identity())
    two = {"a/b": SliceRef(manifest_sha256="c" * 64, utterances=1, decode_language="es"),
           "ja/cv": identity().slices["ja/cv"]}  # fmt: skip
    assert fingerprint(identity(slices=two)) == fingerprint(
        identity(slices=dict(reversed(two.items())))
    )


def _model(**changes):
    return identity().model.model_copy(update=changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"lang": "auto"},
        {"split": "test"},
        {"kind": "scratch", "limit": {"n": 10, "seed": 1234}},
        {"kind": "scratch", "tag": "again"},
        {"kind": "experiment"},
        {"kind": "experiment", "variant": "beam5"},
        {"decoding": DecodingConfig(num_beams=1, max_new_tokens=256)},
        {"decode_version": "2"},
        {"versions": {"torch": "2.15.0", "transformers": "5.23.1"}},
        {"model": _model(revision="c" * 40)},
        {"model": _model(batch_size=32)},
        {"model": _model(dtype="float32")},
        {"model": _model(files_sha256="d" * 64)},
        {
            "slices": {
                "ja/cv": SliceRef(manifest_sha256="e" * 64, utterances=2, decode_language="ja")
            }
        },
        {
            "slices": {
                "ja/cv": SliceRef(manifest_sha256="b" * 64, utterances=2, decode_language="zh")
            }
        },
        {"slices": {}},
    ],
)
def test_anything_that_could_change_a_transcript_changes_the_fingerprint(changes):
    assert fingerprint(identity(**changes)) != fingerprint(identity())


@pytest.mark.parametrize(
    "changes",
    [
        {"limit": {"n": 10, "seed": 1}},  # a limit makes a scratch run
        {"variant": "beam5"},
        {"tag": "again"},
        {"kind": "experiment", "limit": {"n": 10, "seed": 1}},
    ],
)
def test_a_full_run_has_no_limit_variant_or_tag(changes):
    with pytest.raises(ValidationError):
        identity(**changes)


# --- run.json ---------------------------------------------------------------------------


def test_a_record_round_trips_and_is_found_by_id_and_by_identity(tmp_path):
    ident = identity()
    record = record_for(ident)
    run_dir = tmp_path / "runs" / record.run_id
    write_record(run_dir, record)
    assert read_record(run_dir) == record
    assert find_run(tmp_path, record.run_id) == run_dir
    assert find_same(tmp_path, ident) == run_dir
    assert find_same(tmp_path, identity(lang="auto")) is None
    with pytest.raises(RunError, match="no run 'nope'"):
        find_run(tmp_path, "nope")


def test_a_run_is_found_whatever_day_it_was_created(tmp_path):
    ident = identity()
    old = record_for(ident, day=date(2026, 11, 1))
    write_record(tmp_path / "runs" / old.run_id, old)
    assert find_same(tmp_path, ident).name.startswith("20261101-")


def test_a_record_must_match_its_identity():
    ident = identity()
    with pytest.raises(ValidationError, match="fingerprint"):
        record_for(ident, fingerprint="0" * 64)
    with pytest.raises(ValidationError, match="kind"):
        record_for(ident, kind="scratch")


def test_a_run_cannot_be_marked_complete_with_a_field_missing():
    ident = identity()
    with pytest.raises(ValidationError, match="has totals"):
        record_for(ident, status="complete")
    totals = {"recordings": 2, "audio_s": 1.0, "decode_s": 0.5, "rtfx": 2.0, "wall_s": 3.0,
              "empty": 0, "truncated": 0, "detected": {}, "vram": None}  # fmt: skip
    with pytest.raises(ValidationError, match="last session is complete"):
        record_for(ident, status="complete", totals=totals)
    session = {"started": "2026-11-14T00:00:00+00:00", "git_sha": "f" * 40, "git_dirty": False,
               "done_before": 0, "outcome": "complete"}  # fmt: skip
    with pytest.raises(ValidationError, match="as it loaded"):
        record_for(ident, status="complete", totals=totals, sessions=[session])
    loaded = {"backend": "whisper_hf", "device": "cuda:0", "dtype": "float16",
              "attention": "sdpa", "load_s": 1.5, "versions": {}}  # fmt: skip
    done = record_for(ident, status="complete", totals=totals,
                      sessions=[{**session, "loaded": loaded}])  # fmt: skip
    assert done.sessions[0].loaded.attention == "sdpa"


def test_only_one_full_run_per_model_split_and_language_mode(tmp_path):
    first = record_for(identity())
    write_record(tmp_path / "runs" / first.run_id, first)
    assert rivals(tmp_path, identity()) == {}  # itself
    assert rivals(tmp_path, identity(model=_model(batch_size=32))) == {first.run_id: ["ja/cv"]}
    assert rivals(tmp_path, identity(lang="auto")) == {}
    assert rivals(tmp_path, identity(split="test")) == {}
    assert rivals(tmp_path, identity(kind="experiment", variant="beam5")) == {}
    # The rule is per slice: a run of other slices is no rival, one that shares a slice is.
    other = {"es/cv/mexico": SliceRef(manifest_sha256="c" * 64, utterances=3, decode_language="es")}
    assert rivals(tmp_path, identity(slices=other)) == {}
    both = {**other, "ja/cv": identity().slices["ja/cv"]}
    assert rivals(tmp_path, identity(slices=both)) == {first.run_id: ["ja/cv"]}


# --- hyps.jsonl -------------------------------------------------------------------------


def line(utt_id, text="uno", **changes):
    fields = {"id": utt_id, "text": text, "language": "es", "detected": None, "duration_s": 1.0}
    return HypLine(**{**fields, **changes})


def test_lines_append_and_come_back_with_their_text_untouched(tmp_path):
    store = HypStore(tmp_path / "run" / "hyps.jsonl")
    assert store.open({"x/a", "x/b", "x/c"}) == ({}, 0)
    store.append([line("x/a", "el búho  azul"), line("x/b", "")])
    store.append([line("x/c", "猫が窓で踊ります")])  # neko ga mado de odorimasu
    store.close()
    hyps = read_hyps(tmp_path / "run" / "hyps.jsonl")
    assert [hyp.text for hyp in hyps.values()] == ["el búho  azul", "", "猫が窓で踊ります"]
    assert "búho" in (tmp_path / "run" / "hyps.jsonl").read_text(encoding="utf-8")  # readable
    again = HypStore(tmp_path / "run" / "hyps.jsonl")
    assert again.open({"x/a", "x/b", "x/c"}) == (hyps, 0)
    again.close()


def whole(*lines):
    return "".join(hyp.dumps() for hyp in lines).encode("utf-8")


@pytest.mark.parametrize(
    "tail",
    [
        line("x/c", "tres").dumps().encode()[:-1],  # complete but for its newline
        line("x/c", "tres").dumps().encode()[:17],  # cut mid-way
        line("x/c", "búho").dumps().encode().partition("ú".encode())[0] + b"\xc3",  # mid-character
        b"\x00" * 64,  # what a filesystem can leave after a crash
    ],
)
def test_a_torn_last_line_is_dropped_on_open_and_the_rest_kept(tmp_path, tail):
    path = tmp_path / "hyps.jsonl"
    path.write_bytes(whole(line("x/a"), line("x/b", "dos")) + tail)
    with pytest.raises(RunError, match="half-written line"):
        read_hyps(path)  # scoring never repairs
    store = HypStore(path)
    hyps, torn = store.open({"x/a", "x/b", "x/c"})
    assert (sorted(hyps), torn) == (["x/a", "x/b"], len(tail))
    store.append([line("x/c", "tres")])
    store.close()
    assert path.read_bytes() == whole(line("x/a"), line("x/b", "dos"), line("x/c", "tres"))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (whole(line("x/a")) + b"{not json}\n", "line 2: not a hypothesis line"),
        (whole(line("x/a")) + b'{"id": "x/b"}\n', "line 2: not a hypothesis line"),
        (whole(line("x/a"), line("x/a")), "line 2: x/a is there twice"),
        (whole(line("x/a"), line("x/a", "otro")), "line 2: x/a is there twice"),
        (whole(line("x/a"), line("y/z")), "holds 1 recordings this run doesn't, such as y/z"),
        (b"\n" + whole(line("x/a")), "line 1: not a hypothesis line"),
    ],
)
def test_anything_else_wrong_in_the_file_is_refused_not_repaired(tmp_path, data, message):
    path = tmp_path / "hyps.jsonl"
    path.write_bytes(data)
    with pytest.raises(RunError, match=message):
        HypStore(path).open({"x/a", "x/b"})
    assert path.read_bytes() == data  # untouched


def _hold_lock(path, ready, release):
    store = HypStore(path)
    store.open(set())
    ready.set()
    release.wait(10)


def test_two_processes_cannot_write_one_run(tmp_path):
    path = tmp_path / "hyps.jsonl"
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    holder = context.Process(target=_hold_lock, args=(path, ready, release))
    holder.start()
    try:
        assert ready.wait(10)
        with pytest.raises(RunError, match="another process is writing"):
            HypStore(path).open(set())
    finally:
        release.set()
        holder.join(10)
    HypStore(path).open(set())  # free again once its holder is gone


def test_appending_needs_an_open_store(tmp_path):
    with pytest.raises(RunError, match="not open"):
        HypStore(tmp_path / "hyps.jsonl").append([line("x/a")])
