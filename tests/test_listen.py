"""The listening export: a seeded sample spread across speakers, with no speaker IDs in it."""

import io

import numpy as np
import pytest
import soundfile

from asr_eval.data import listen
from asr_eval.data.listen import export_clips, sample_across_speakers
from asr_eval.data.manifest import Utterance


def utterances(tmp_path, per_speaker):
    made = []
    for speaker, count in per_speaker.items():
        for n in range(count):
            utt_id = f"x/{speaker}_{n}"
            path = tmp_path / "audio16k" / f"{utt_id}.flac"
            path.parent.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            soundfile.write(buffer, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
            path.write_bytes(buffer.getvalue())
            made.append(
                Utterance(
                    id=utt_id,
                    source="x",
                    split="test",
                    language="es",
                    locale="es-ES",
                    slice="es-es/x",
                    speaker_id=speaker,
                    duration_s=0.1,
                    ref_text=f"texto <{speaker}> {n}",
                    audio_path=f"audio16k/{utt_id}.flac",
                )
            )
    return made


def test_sample_takes_one_clip_per_speaker_before_any_second(tmp_path):
    utts = utterances(tmp_path, {"a": 5, "b": 5, "c": 1, "d": 3})
    chosen = sample_across_speakers(utts, 4, seed=1234, namespace="t")
    assert sorted(u.speaker_id for u in chosen) == ["a", "b", "c", "d"]
    six = sample_across_speakers(utts, 6, seed=1234, namespace="t")
    assert len({u.id for u in six}) == 6
    assert sorted(u.speaker_id for u in six[:4]) == ["a", "b", "c", "d"]
    assert "c" not in [u.speaker_id for u in six[4:]]  # c has no second clip
    assert six == sample_across_speakers(utts, 6, seed=1234, namespace="t")  # seeded
    assert len(sample_across_speakers(utts, 99, seed=1234, namespace="t")) == 14  # all there are


def test_export_writes_numbered_clips_a_page_and_a_notes_file_without_speaker_ids(tmp_path):
    utts = utterances(tmp_path, {"speaker_a": 2, "speaker_b": 2})
    chosen = sample_across_speakers(utts, 3, seed=1234, namespace="t")
    page = export_clips(chosen, data_dir=tmp_path, dest=tmp_path / "out", title="T", note="N")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "01.flac",
        "02.flac",
        "03.flac",
        "clips.tsv",
        "index.html",
    ]
    rows = (tmp_path / "out" / "clips.tsv").read_text().splitlines()
    assert rows[0] == "n\tclip\tseconds\ttext\tnotes"
    assert all(row.endswith("\t") for row in rows[1:])  # the notes column is left empty
    html_text = page.read_text()
    assert 'src="02.flac"' in html_text and "&lt;speaker_" in html_text  # text is escaped
    # A file name never carries a speaker ID; the text here does only because the fixture's does.
    assert not any("speaker_" in p.name for p in (tmp_path / "out").iterdir())


# --- the parentheses check -------------------------------------------------------------------


def with_text(utts, texts):
    return [
        utt.model_copy(update={"ref_text": text}) for utt, text in zip(utts, texts, strict=True)
    ]


def test_has_parentheses_sees_ascii_and_full_width_marks(tmp_path):
    plain, ascii_marks, wide_marks, unclosed = with_text(
        utterances(tmp_path, {"a": 4}),
        ["sin nada", "de Lima (ADL) Inc", "図書館（LIB）は", "abierto (sin cerrar"],
    )
    assert not listen.has_parentheses(plain)
    assert listen.has_parentheses(ascii_marks)
    assert listen.has_parentheses(wide_marks)
    assert not listen.has_parentheses(unclosed)  # nothing would be dropped


def test_sample_by_sentence_takes_every_sentence_before_a_second_recording(tmp_path):
    """FLEURS has several recordings of a sentence and no speaker IDs."""
    utts = with_text(
        utterances(tmp_path, {"r": 6}),
        ["uno (a)", "uno (a)", "uno (a)", "dos (b)", "dos (b)", "tres (c)"],
    )
    for utt in utts:
        assert utt.speaker_id == "r"
    chosen = listen.sample_across_speakers(
        utts, 3, seed=1234, namespace="t", group=listen.by_sentence
    )
    assert sorted(utt.ref_text for utt in chosen) == ["dos (b)", "tres (c)", "uno (a)"]
    five = listen.sample_across_speakers(
        utts, 5, seed=1234, namespace="t", group=listen.by_sentence
    )
    assert sorted(utt.ref_text for utt in five[:3]) == ["dos (b)", "tres (c)", "uno (a)"]
    assert "tres (c)" not in [utt.ref_text for utt in five[3:]]


def test_parentheses_export_has_an_empty_said_column_and_marks_the_words(tmp_path):
    utts = with_text(utterances(tmp_path, {"a": 2}), ["de Lima (ADL) Inc", "図書館（LIB）は"])
    page = listen.export_clips(
        utts,
        data_dir=tmp_path,
        dest=tmp_path / "out",
        title="T",
        note=listen.PARENTHESES_NOTE,
        answer="said",
        highlight_parentheses=True,
        reading=str.upper,
    )
    rows = (tmp_path / "out" / "clips.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "n\tclip\tseconds\ttext\tromaji\tsaid"
    assert rows[1] == "1\t01.flac\t0.1\tde Lima (ADL) Inc\tDE LIMA (ADL) INC\t"
    assert all(row.endswith("\t") for row in rows[1:])  # nobody has answered yet
    html_text = page.read_text(encoding="utf-8")
    assert "<mark>(ADL)</mark>" in html_text
    assert "<mark>(LIB)</mark>" in html_text  # shown with the marks folded to ASCII
    assert "machine-made" in html_text
    assert listen.read_said(tmp_path / "out" / "clips.tsv") == listen.SaidTally(blank=2)


def said_file(tmp_path, answers):
    path = tmp_path / "clips.tsv"
    lines = ["n\tclip\tseconds\ttext\tsaid"]
    lines += [f'{n}\t{n:02d}.flac\t1.0\tsome "text" (x)\t{a}' for n, a in enumerate(answers, 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_read_said_counts_the_answers(tmp_path):
    path = said_file(tmp_path, ["yes", "Yes ", "no", "unclear", "", "YES"])
    assert listen.read_said(path) == listen.SaidTally(yes=3, no=1, unclear=1, blank=1)


def test_read_said_refuses_anything_else(tmp_path):
    with pytest.raises(ValueError, match="yes, no or unclear"):
        listen.read_said(said_file(tmp_path, ["yes", "maybe"]))
    notes = tmp_path / "notes.tsv"
    notes.write_text("n\tclip\tseconds\ttext\tnotes\n1\t01.flac\t1.0\tx\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no `said` column"):
        listen.read_said(notes)


@pytest.mark.parametrize(
    ("yes", "no", "unclear", "rule"),
    [
        (9, 3, 0, "keep"),  # said in 9 of 12 judged clips
        (3, 9, 0, "drop"),
        (6, 6, 0, "drop"),  # exactly half is not more than half
        (7, 6, 5, "keep"),  # unclear clips are left out of the count
        (9, 0, 0, None),  # 9 judged: under 10, no rule yet
        (5, 4, 20, None),  # unclear clips do not count as judged
        (10, 0, 0, "keep"),
        (0, 10, 0, "drop"),
        (0, 0, 0, None),
    ],
)
def test_parentheses_rule_is_a_majority_of_the_judged_clips(yes, no, unclear, rule):
    """The threshold is fixed before anyone listens. Nothing here sees an error rate."""
    assert listen.parentheses_rule(listen.SaidTally(yes, no, unclear)) == rule


def test_tallies_of_one_language_add_up():
    total = listen.SaidTally(yes=5, no=1) + listen.SaidTally(yes=3, no=2, unclear=1, blank=4)
    assert total == listen.SaidTally(yes=8, no=3, unclear=1, blank=4)
    assert total.judged == 11


@pytest.mark.parametrize("answer", ["said", "notes"])
def test_a_second_export_never_erases_what_a_person_wrote(tmp_path, answer):
    """An export never rewrites a clips.tsv that holds an answer."""
    utts = with_text(utterances(tmp_path, {"a": 2}), ["uno (a) dos", "tres (b) cuatro"])
    kwargs = {"data_dir": tmp_path, "dest": tmp_path / "out", "title": "T", "note": "N"}
    export_clips(utts, answer=answer, **kwargs)
    export_clips(utts, answer=answer, **kwargs)  # nothing answered yet: again is fine
    path = tmp_path / "out" / "clips.tsv"
    assert listen.answered_rows(path) == 0
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], lines[1] + "yes", lines[2]]) + "\n", encoding="utf-8")
    written = path.read_bytes()
    assert listen.answered_rows(path) == 1
    with pytest.raises(listen.AnswersExist, match="1 answer"):
        export_clips(utts, answer=answer, **kwargs)
    assert path.read_bytes() == written
    assert listen.answered_rows(tmp_path / "nowhere" / "clips.tsv") == 0


# --- Chinese: judged by what the parentheses hold ---------------------------------------------

# Invented. One clip with a phrase in Chinese characters, one with a Latin-script gloss, one
# with both, and one whose Chinese phrase has a foreign name inside it.
CHINESE = [
    "今天下雨（雨下得很大）",
    "他喜欢喝茶（Tea）",
    "小猫（Kitty）在睡觉（睡得很香）",
    "我们去公园（在 Riverside 旁边）",
]


def chinese_export(tmp_path, answers=()):
    utts = with_text(utterances(tmp_path, {"a": 4}), CHINESE)
    page = listen.export_clips(
        utts, data_dir=tmp_path, dest=tmp_path / "out", title="T", note=listen.SPLIT_NOTE,
        answer="said", highlight_parentheses=True, by_kind=True,
    )  # fmt: skip
    path = tmp_path / "out" / "clips.tsv"
    if answers:
        rows = path.read_text(encoding="utf-8").splitlines()
        filled = [rows[0]]
        for row, (cjk, latin) in zip(rows[1:], answers, strict=True):
            cells = row.split("\t")
            filled.append("\t".join([*cells[:-2], cjk, latin]))
        path.write_text("\n".join(filled) + "\n", encoding="utf-8")
    return page, path


def test_what_a_parenthesized_part_holds():
    from asr_eval.normalize.base import parenthesized_kind

    assert parenthesized_kind("(雨下得很大)") == "cjk"
    assert parenthesized_kind("(Tea)") == "latin"
    assert parenthesized_kind("(在 Riverside 旁边)") == "cjk"  # a Chinese phrase with a name in it
    assert parenthesized_kind("(1998)") == "latin"  # no Chinese character: not read as a phrase
    assert listen.parts_by_kind(CHINESE[2]) == {"cjk": ["(睡得很香)"], "latin": ["(Kitty)"]}
    assert listen.parts_by_kind("没有括号") == {"cjk": [], "latin": []}


def test_a_chinese_export_has_two_answer_columns_and_says_what_each_refers_to(tmp_path):
    page, path = chinese_export(tmp_path)
    rows = [row.split("\t") for row in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == ["n", "clip", "seconds", "text", "cjk", "latin", "said_cjk", "said_latin"]
    # The parts of each kind, marks folded to ASCII, and two empty answers.
    assert rows[1][4:] == ["(雨下得很大)", "", "", ""]
    assert rows[2][4:] == ["", "(Tea)", "", ""]
    assert rows[3][4:] == ["(睡得很香)", "(Kitty)", "", ""]
    assert rows[4][4:] == ["(在 Riverside 旁边)", "", "", ""]
    html_text = page.read_text(encoding="utf-8")
    assert '<mark class="cjk">(睡得很香)</mark>' in html_text
    assert '<mark class="latin">(Kitty)</mark>' in html_text
    assert "said_cjk" in html_text and "said_latin" in html_text  # the note says what to do
    tally = listen.read_said_by_kind(path)
    # Three clips have a Chinese part and two a Latin one: nothing is heard yet.
    assert tally == {"cjk": listen.SaidTally(blank=3), "latin": listen.SaidTally(blank=2)}


def test_each_column_counts_only_the_clips_that_have_its_kind(tmp_path):
    _, path = chinese_export(tmp_path, [("yes", ""), ("", "no"), ("Yes", "unclear"), ("", "")])
    assert listen.read_said_by_kind(path) == {
        "cjk": listen.SaidTally(yes=2, blank=1),
        "latin": listen.SaidTally(no=1, unclear=1),
    }


def test_an_answer_about_parentheses_a_clip_does_not_have_is_an_error(tmp_path):
    # The first clip has no Latin-script parentheses: `said_latin` has to stay blank there.
    _, path = chinese_export(tmp_path, [("yes", "no"), ("", ""), ("", ""), ("", "")])
    with pytest.raises(ValueError, match="`said_latin` has an answer, and the clip has no"):
        listen.read_said_by_kind(path)
    _, path = chinese_export(tmp_path / "typo", [("yse", ""), ("", ""), ("", ""), ("", "")])
    with pytest.raises(ValueError, match="`said_cjk` is yes, no or unclear"):
        listen.read_said_by_kind(path)


def test_an_answer_in_either_column_keeps_a_second_export_from_erasing_it(tmp_path):
    _, path = chinese_export(tmp_path, [("yes", ""), ("", ""), ("", ""), ("", "")])
    assert listen.answered_rows(path) == 1  # in `said_cjk`, which is not the last column
    with pytest.raises(listen.AnswersExist):
        chinese_export(tmp_path)
    assert "\tyes\t" in path.read_text(encoding="utf-8")


def tally(yes, no):
    return listen.SaidTally(yes=yes, no=no)


@pytest.mark.parametrize(
    ("cjk", "latin", "rule"),
    [
        (tally(12, 3), tally(2, 20), "keep_cjk"),  # the phrases are read, the glosses skipped
        (tally(12, 3), tally(15, 5), "keep"),
        (tally(3, 12), tally(2, 20), "drop"),
        (tally(3, 12), tally(15, 5), "keep_latin"),
        (tally(9, 0), tally(2, 20), "drop"),  # nine judged is under the minimum: the default
        (tally(9, 0), tally(15, 5), "keep_latin"),
        (tally(6, 6), tally(6, 6), "drop"),  # a tie is not more than half
        (tally(0, 0), tally(0, 0), "drop"),  # nothing heard
    ],
)
def test_the_two_columns_are_judged_separately_and_put_together(cjk, latin, rule):
    assert listen.split_parentheses_rule(cjk, latin) == rule
