"""The Utterance schema, full manifests and committed ID lists."""

import pytest
from pydantic import ValidationError

from asr_eval.data.manifest import (
    IdRow,
    Record,
    Utterance,
    audio_path_for,
    dump_json,
    format_id_list,
    parse_id_list,
    read_id_list,
    read_jsonl,
    sha256_text,
    write_jsonl,
    write_text_atomic,
)


def record(utt_id="openslr/arf_00295_00300703122", **changes):
    fields = {
        "id": utt_id,
        "source": "openslr",
        "split": "test",
        "speaker_id": "arf_00295",
        "duration_s": 5.12,
        "ref_text": "Hola, ¿cómo va todo?",
        "audio_path": audio_path_for(utt_id),
        "meta": {"gender": "female", "country": "ar"},
    }
    fields.update(changes)
    return Record(**fields)


def utterance(**changes):
    return Utterance.from_record(
        record(**changes), slice="es/slr/ar", language="es", locale="es-AR"
    )


def test_from_record_copies_every_field():
    utt = utterance()
    assert utt.model_dump() == {
        "id": "openslr/arf_00295_00300703122",
        "source": "openslr",
        "split": "test",
        "language": "es",
        "locale": "es-AR",
        "slice": "es/slr/ar",
        "speaker_id": "arf_00295",
        "duration_s": 5.12,
        "ref_text": "Hola, ¿cómo va todo?",
        "audio_path": "audio16k/openslr/arf_00295_00300703122.flac",
        "meta": {"gender": "female", "country": "ar"},
    }


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_empty_references_are_rejected(text):
    with pytest.raises(ValidationError, match="empty reference"):
        utterance(ref_text=text)


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        Utterance.model_validate({**utterance().model_dump(), "speaker": "x"})


def test_utterances_are_frozen():
    with pytest.raises(ValidationError):
        utterance().split = "train"


def test_duration_must_be_positive():
    with pytest.raises(ValidationError):
        utterance(duration_s=0.0)


def test_jsonl_round_trip_keeps_unicode(tmp_path):
    utts = [utterance(), utterance(utt_id="openslr/arm_01234_00000000001", speaker_id=None)]
    path = tmp_path / "es" / "slr" / "ar" / "test.jsonl"
    write_jsonl(path, utts)
    assert read_jsonl(path) == utts
    assert "¿cómo va todo?" in path.read_text(encoding="utf-8")


def test_id_list_is_sorted_with_three_decimals():
    utts = [
        utterance(utt_id="openslr/b", speaker_id="spk_b", duration_s=1.23456),
        utterance(utt_id="openslr/a", speaker_id="spk_a", duration_s=10.0),
    ]
    assert format_id_list(utts, include_speakers=True) == (
        "id\tspeaker_id\tduration_s\nopenslr/a\tspk_a\t10.000\nopenslr/b\tspk_b\t1.235\n"
    )


def test_id_list_can_leave_speakers_blank():
    # Common Voice: client_ids stay out of git. FLEURS: there are none.
    utts = [
        utterance(utt_id="cv/a", speaker_id="0f3c" * 16),
        utterance(utt_id="cv/b", speaker_id=None),
    ]
    text = format_id_list(utts, include_speakers=False)
    assert "0f3c" not in text
    assert text.splitlines()[1:] == ["cv/a\t\t5.120", "cv/b\t\t5.120"]


def test_id_list_round_trip_skips_the_notice_line(tmp_path):
    utts = [
        utterance(utt_id="x/b", speaker_id="spk_b", duration_s=1.23456),
        utterance(utt_id="x/a", speaker_id=None, duration_s=10.0),
    ]
    text = format_id_list(utts, include_speakers=True, notice="Recording IDs from X. License: Y.")
    assert text.startswith("# Recording IDs from X. License: Y.\n")
    path = tmp_path / "test.tsv"
    path.write_text(text, encoding="utf-8")
    assert read_id_list(path) == [IdRow("x/a", None, 10.0), IdRow("x/b", "spk_b", 1.235)]
    # The same rows with no notice, and with a comment further down.
    plain = format_id_list(utts, include_speakers=True)
    assert parse_id_list(plain) == read_id_list(path)
    assert parse_id_list(plain + "# a later note\n") == read_id_list(path)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# only a notice\n",
        "id\tspeaker\tduration_s\nx/a\t\t1.000\n",  # a wrong header
        "x/a\t\t1.000\n",  # no header
        "id\tspeaker_id\tduration_s\nx/a\t1.000\n",  # a field short
        "id\tspeaker_id\tduration_s\n\tspk\t1.000\n",  # no id
    ],
)
def test_a_malformed_id_list_is_refused(text):
    with pytest.raises(ValueError, match="ID list"):
        parse_id_list(text)


def test_sha256_text():
    # sha256 of b"abc", a standard test vector.
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_write_text_atomic_leaves_no_temp_file(tmp_path):
    path = tmp_path / "deep" / "file.tsv"
    write_text_atomic(path, "x\n")
    write_text_atomic(path, "y\n")
    assert path.read_text() == "y\n"
    assert [p.name for p in path.parent.iterdir()] == ["file.tsv"]


def test_write_text_atomic_leaves_nothing_when_the_write_fails(tmp_path):
    path = tmp_path / "file.json"
    write_text_atomic(path, "first\n")
    with pytest.raises(UnicodeEncodeError):
        write_text_atomic(path, "a lone surrogate: " + chr(0xD800))
    assert path.read_text() == "first\n"  # the old file stands
    assert [p.name for p in tmp_path.iterdir()] == ["file.json"]


def test_dump_json_is_deterministic():
    assert dump_json({"b": 1, "a": "é"}) == '{\n  "a": "é",\n  "b": 1\n}\n'
