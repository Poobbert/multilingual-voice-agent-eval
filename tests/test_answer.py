"""`asr-eval data answer`: one key per question, nothing written that was not typed, and
every other byte of the file left as it was. Every text is invented."""

import io

import numpy as np
import pytest
import soundfile
from typer.testing import CliRunner

from asr_eval.cli import app
from asr_eval.data import answer, listen
from asr_eval.data.answer import AnswerError, AnswerFile, Question
from asr_eval.data.manifest import Utterance
from asr_eval.data.numbers_review import Found, Pair, export_pairs

runner = CliRunner()

SPANISH = ["de Lima (ADL) Inc", "la agencia (NASA) dijo", "sin (nada) más", "otra (cosa) aquí"]
CHINESE = [
    "今天下雨（雨下得很大）",
    "他喜欢喝茶（Tea）",
    "小猫（Kitty）在睡觉（睡得很香）",
]


def clips(tmp_path, texts, language="es"):
    made = []
    for n, text in enumerate(texts):
        utt_id = f"x/{n}"
        path = tmp_path / "audio16k" / f"{utt_id}.flac"
        path.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        soundfile.write(buffer, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
        path.write_bytes(buffer.getvalue())
        made.append(
            Utterance(
                id=utt_id,
                source="x",
                split="dev",
                language=language,
                locale=language,
                slice="x/y",
                speaker_id=f"s{n}",
                duration_s=0.1,
                ref_text=text,
                audio_path=f"audio16k/{utt_id}.flac",
            )
        )
    return made


def parentheses_folder(tmp_path, texts=SPANISH, *, by_kind=False, reading=None):
    language = "zh" if by_kind else "es"
    listen.export_clips(
        clips(tmp_path, texts, language), data_dir=tmp_path, dest=tmp_path / "out", title="T",
        note="N", answer="said", highlight_parentheses=True, by_kind=by_kind, reading=reading,
    )  # fmt: skip
    return tmp_path / "out" / "clips.tsv"


def numbers_folder(tmp_path, reading=None):
    found = Found.empty()
    found.add([Pair("veinticinco", "25", "25")] * 3, "one")
    found.add([Pair("cuarenta", "40", "40")], "two")
    export_pairs(
        sorted(found.counts), found, dest=tmp_path / "pairs", language="es", reading=reading
    )
    return tmp_path / "pairs" / "pairs.tsv"


def play(path, keys):
    """Run a session with these keys. Returns what was shown, what was said, and the
    file's bytes as they were on disk when each key was asked for."""
    file = AnswerFile(path)
    views, said, on_disk = [], [], []
    waiting = iter(keys)

    def read_key():
        on_disk.append(path.read_bytes())
        try:
            return next(waiting)
        except StopIteration:
            raise EOFError from None

    written = answer.run(
        file, read_key, lambda view, at, of: views.append((view, at, of)), said.append
    )
    return views, said, on_disk, written


def answers(path, column="said"):
    rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]
    index = rows[0].index(column)
    return [row[index] for row in rows[1:]]


# --- One key, one answer, saved at once ------------------------------------------------------


def test_each_key_writes_its_answer_and_the_file_is_saved_before_the_next_question(tmp_path):
    path = parentheses_folder(tmp_path)
    views, _, on_disk, written = play(path, ["y", "n", "u", "y"])
    assert answers(path) == ["yes", "no", "unclear", "yes"]
    assert written == 4
    # Asked for the second key, the first answer was already in the file, and so on.
    assert [state.count(b"\tyes\n") for state in on_disk] == [0, 1, 1, 1]
    assert b"\tno\n" in on_disk[2] and b"\tunclear\n" in on_disk[3]
    assert [(at, of) for _, at, of in views] == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_nothing_but_the_answered_cell_changes(tmp_path):
    path = parentheses_folder(tmp_path)
    before = path.read_text(encoding="utf-8").splitlines()
    play(path, ["s", "y"])
    after = path.read_text(encoding="utf-8").splitlines()
    assert after[0] == before[0] and after[1] == before[1]  # the header, and the skipped row
    assert after[2] == before[2] + "yes"  # one cell, at the end of its own line
    assert after[3:] == before[3:]
    assert not path.with_name("clips.tsv.tmp").exists()


def test_no_key_no_answer(tmp_path):
    """It never fills one in on its own: quitting, running out of input, Enter, a space
    and a key it does not know all leave the file byte for byte as it was."""
    path = parentheses_folder(tmp_path)
    before = path.read_bytes()
    for keys in (["q"], [], ["\r", "\n", " ", "q"], ["x", "1", "?", "q"], ["s", "s", "s", "s"]):
        _, _, _, written = play(path, keys)
        assert path.read_bytes() == before, keys
        assert written == 0
    said = play(path, ["x"])[1]
    assert "  Not a known key, and nothing was written." in said
    assert any("y yes · n no · u unclear" in line for line in said)  # and what the keys are


def test_capital_letters_are_the_same_keys(tmp_path):
    path = parentheses_folder(tmp_path)
    play(path, ["Y", "N", "U", "Q"])
    assert answers(path) == ["yes", "no", "unclear", ""]


def test_a_key_that_does_nothing_does_not_show_the_question_again(tmp_path):
    views, _, _, _ = play(parentheses_folder(tmp_path), ["x", "\r", "y", "q"])
    assert [at for _, at, _ in views] == [1, 2]


# --- Skip, back, quit, resume ----------------------------------------------------------------


def test_skip_leaves_a_blank_and_the_next_run_asks_it_again(tmp_path):
    path = parentheses_folder(tmp_path)
    _, said, _, _ = play(path, ["y", "s", "n", "s"])
    assert answers(path) == ["yes", "", "no", ""]
    assert "2 question(s) still have no answer" in said[-1]
    views, _, _, _ = play(path, ["u", "y"])  # the second run: only the two blanks
    assert [view.heading.split(" · ")[0] for view, _, _ in views] == ["row 2", "row 4"]
    assert [of for _, _, of in views] == [2, 2]
    assert answers(path) == ["yes", "unclear", "no", "yes"]
    _, said, _, written = play(path, ["y"])
    assert written == 0 and said == ["Every question in this folder has an answer."]


def test_back_goes_to_the_one_before_and_shows_what_was_answered(tmp_path):
    path = parentheses_folder(tmp_path)
    views, _, _, _ = play(path, ["y", "b", "n", "q"])
    assert [at for _, at, _ in views] == [1, 2, 1, 2]
    again = views[2][0]
    assert again.answered == "yes"  # their own answer, shown when they come back to it
    assert views[0][0].answered is None  # and never anything before they have answered
    assert answers(path) == ["no", "", "", ""]  # the second key for row 1 replaced the first


def test_back_then_skip_keeps_what_was_answered_and_back_at_the_start_does_nothing(tmp_path):
    path = parentheses_folder(tmp_path)
    _, said, _, _ = play(path, ["b", "y", "b", "s", "q"])
    assert "nothing to go back to" in said[0]
    assert answers(path) == ["yes", "", "", ""]


def test_quit_stops_at_once_and_keeps_what_is_saved(tmp_path):
    path = parentheses_folder(tmp_path)
    views, said, _, _ = play(path, ["y", "q", "n", "n"])
    assert answers(path) == ["yes", "", "", ""]
    assert len(views) == 2
    assert "Stopped. Everything answered so far is saved." in said[-2]


# --- What is shown ----------------------------------------------------------------------------


def test_a_parentheses_question_shows_the_row_the_clip_and_the_marked_words(tmp_path):
    views, _, _, _ = play(parentheses_folder(tmp_path), ["q"])
    view = views[0][0]
    assert view.heading == "row 1 · 01.flac · 0.1 s"
    assert view.text == [("de Lima ", ""), ("(ADL)", "mark"), (" Inc", "")]
    assert ("in parentheses", "(ADL)") in view.details
    assert view.asked == "Are the marked words said, in addition to the rest?"
    assert not any(word in view.asked.lower() for word in ("yes", "no", "probably", "likely"))


def test_romaji_is_shown_where_the_export_has_it(tmp_path):
    path = parentheses_folder(
        tmp_path, ["図書館（LIB）は"], reading=lambda text: "toshokan (LIB) wa"
    )
    view = play(path, ["q"])[0][0][0]
    assert ("romaji (machine-made, sometimes wrong)", "toshokan (LIB) wa") in view.details
    assert view.text[1] == ("(LIB)", "mark")  # the marks folded to ASCII, as on the page


def test_a_pair_shows_both_sides_and_what_they_become(tmp_path):
    path = numbers_folder(tmp_path)
    views, _, _, _ = play(path, ["y", "n"])
    view = views[0][0]
    assert view.heading == "row 1 · seen 1 time(s), by 1 system(s)"
    assert ("cuarenta", "mark") in view.text and ("40", "mark") in view.text
    assert ("with the number step, both become", "40") in view.details
    assert view.asked == "Do the two sides say the same number?"
    assert answers(path, "same") == ["yes", "no"]
    assert listen.read_said(path, "same") == listen.SaidTally(yes=1, no=1)


def test_a_japanese_pair_shows_how_each_side_is_read(tmp_path):
    found = Found.empty()
    found.add([Pair("七時", "7時", "7時")], "one")  # shichi-ji, "seven o'clock"
    export_pairs(list(found.counts), found, dest=tmp_path, language="ja", reading=str.upper)
    view = play(tmp_path / "pairs.tsv", ["q"])[0][0][0]
    assert view.details[-2:] == [
        ("reference, read by machine", "七時"),
        ("recognizer, read by machine", "7時"),
    ]


# --- The Chinese export: two columns, asked in turn -------------------------------------------


def test_chinese_asks_each_kind_in_turn_and_only_the_kind_the_clip_has(tmp_path):
    path = parentheses_folder(tmp_path, CHINESE, by_kind=True)
    views, _, _, _ = play(path, ["y", "n", "y", "n"])
    # Clip 1 has a phrase in Chinese characters, clip 2 a gloss, clip 3 both: four questions.
    asked = [(view.heading.split(" · ")[0], view.asked) for view, _, _ in views]
    assert asked == [
        ("row 1", "Are the words in the parentheses that hold Chinese characters said?"),
        ("row 2", "Are the words in the parentheses that hold no Chinese character said?"),
        ("row 3", "Are the words in the parentheses that hold Chinese characters said?"),
        ("row 3", "Are the words in the parentheses that hold no Chinese character said?"),
    ]
    assert answers(path, "said_cjk") == ["yes", "", "yes"]
    assert answers(path, "said_latin") == ["", "no", "no"]
    third = views[2][0]
    assert ("(Kitty)", "latin") in third.text and ("(睡得很香)", "cjk") in third.text
    assert ("asked about (blue, with Chinese characters)", "(睡得很香)") in third.details
    assert ("asked about (orange, with none)", "(Kitty)") in views[3][0].details
    assert listen.read_said_by_kind(path) == {
        "cjk": listen.SaidTally(yes=2),
        "latin": listen.SaidTally(no=2),
    }


def test_chinese_resumes_between_the_two_columns_of_one_clip(tmp_path):
    path = parentheses_folder(tmp_path, CHINESE[2:], by_kind=True)
    play(path, ["y", "q"])
    assert (answers(path, "said_cjk"), answers(path, "said_latin")) == (["yes"], [""])
    views, _, _, _ = play(path, ["n"])
    assert len(views) == 1 and "no Chinese character" in views[0][0].asked
    assert answers(path, "said_latin") == ["no"]


# --- The file is the person's -----------------------------------------------------------------


def test_a_file_that_went_through_a_windows_editor_keeps_its_line_endings(tmp_path):
    path = parentheses_folder(tmp_path)
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    before = path.read_bytes()
    play(path, ["s", "y", "q"])
    after = path.read_bytes()
    assert after.count(b"\r\n") == before.count(b"\r\n") == 5
    assert after == before.replace(b"dijo\t\r\n", b"dijo\tyes\r\n")
    assert AnswerFile(path).answer(Question(1, "said")) == "yes"


def test_a_file_with_no_final_newline_gets_none(tmp_path):
    path = parentheses_folder(tmp_path)
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    play(path, ["y", "q"])
    assert not path.read_bytes().endswith(b"\n")
    assert answers(path)[0] == "yes"


def test_a_row_whose_empty_last_cell_an_editor_trimmed_can_still_be_answered(tmp_path):
    path = parentheses_folder(tmp_path)
    lines = path.read_text(encoding="utf-8").split("\n")
    lines[1] = lines[1].rstrip("\t")  # the trailing tab of the empty answer is gone
    path.write_text("\n".join(lines), encoding="utf-8")
    play(path, ["n", "q"])
    assert path.read_text(encoding="utf-8").split("\n")[1] == lines[1] + "\tno"


def test_answers_already_in_the_file_are_never_asked_again_or_touched(tmp_path):
    path = parentheses_folder(tmp_path)
    lines = path.read_text(encoding="utf-8").split("\n")
    lines[2] += "Unclear "  # typed by hand earlier, in their own capitals and with a space
    path.write_text("\n".join(lines), encoding="utf-8")
    views, _, _, _ = play(path, ["y", "y", "y"])
    assert [view.heading.split(" · ")[0] for view, _, _ in views] == ["row 1", "row 3", "row 4"]
    assert answers(path) == ["yes", "Unclear ", "yes", "yes"]


def test_a_file_with_a_typo_or_an_answer_about_nothing_is_refused_and_left_alone(tmp_path):
    path = parentheses_folder(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace("Inc\t\n", "Inc\tyse\n"))
    before = path.read_bytes()
    with pytest.raises(AnswerError, match="line 2: `said` is yes, no or unclear: 'yse'"):
        AnswerFile(path)
    assert path.read_bytes() == before
    chinese = parentheses_folder(tmp_path / "zh", CHINESE, by_kind=True)
    text = chinese.read_text(encoding="utf-8").split("\n")
    text[1] = text[1] + "yes"  # `said_latin` of a clip that has no Latin-script parentheses
    chinese.write_text("\n".join(text), encoding="utf-8")
    with pytest.raises(AnswerError, match="`said_latin` has an answer, and the clip has no"):
        AnswerFile(chinese)


def test_only_the_three_exports_are_answered(tmp_path):
    utts = clips(tmp_path, ["hola"])
    listen.export_clips(utts, data_dir=tmp_path, dest=tmp_path / "notes", title="T", note="N")
    with pytest.raises(AnswerError, match="not an export this helper answers"):
        AnswerFile(tmp_path / "notes" / "clips.tsv")  # free notes are typed, not keyed
    with pytest.raises(AnswerError, match=r"expected one of clips\.tsv"):
        answer.find(tmp_path / "audio16k")
    path = parentheses_folder(tmp_path / "p")
    assert answer.find(path.parent) == path == answer.find(path)
    with pytest.raises(ValueError, match="an answer is yes, no or unclear"):
        AnswerFile(path).write(Question(0, "said"), "maybe")


# --- The command -------------------------------------------------------------------------------


def test_the_command_answers_a_folder_and_prints_its_tally(tmp_path):
    path = parentheses_folder(tmp_path)
    result = runner.invoke(app, ["data", "answer", str(path.parent)], input="ynsq")
    assert result.exit_code == 0, result.output
    assert answers(path) == ["yes", "no", "", ""]
    out = result.output
    assert "1 of 4 · row 1 · 01.flac" in out and "(ADL)" in out
    # At 80 columns the question and the keys each stay on one line.
    assert "Are the marked words said, in addition to the rest?\n" in out
    assert "[y yes · n no · u unclear · s skip for now · b back one · q save and quit]\n" in out
    assert max(len(line) for line in out.splitlines()) <= 80
    assert "The tally of this folder" in out
    assert "yes 1 · no 1 · unclear 0 · not heard 2" in out
    assert "asr-eval data parentheses-tally" in out
    again = runner.invoke(app, ["data", "answer", str(path.parent)], input="uu")
    assert again.exit_code == 0 and "1 of 2 · row 3" in again.output
    assert "yes 1 · no 1 · unclear 2 · not heard 0" in again.output


def test_the_command_on_number_pairs_prints_the_rule_the_tally_gives(tmp_path):
    path = numbers_folder(tmp_path)
    result = runner.invoke(app, ["data", "answer", str(path.parent)], input="yy")
    assert result.exit_code == 0, result.output
    assert answers(path, "same") == ["yes", "yes"]
    assert "yes 2 · no 0 · unclear 0 · not read 0" in result.output
    assert "By this tally the number rule is as_written" in result.output  # two is under ten


def test_the_command_on_a_chinese_folder_prints_both_columns(tmp_path):
    path = parentheses_folder(tmp_path, CHINESE, by_kind=True)
    result = runner.invoke(app, ["data", "answer", str(path.parent)], input="ynyn")
    assert result.exit_code == 0, result.output
    assert "said_cjk    yes 2 · no 0 · unclear 0 · not heard 0" in result.output
    assert "said_latin  yes 0 · no 2 · unclear 0 · not heard 0" in result.output
    assert "the two together give: drop" in result.output  # two judged each: under ten


def test_the_command_with_no_input_writes_nothing_and_a_wrong_folder_is_an_error(tmp_path):
    path = parentheses_folder(tmp_path)
    before = path.read_bytes()
    result = runner.invoke(app, ["data", "answer", str(path.parent)], input="")
    assert result.exit_code == 0 and path.read_bytes() == before
    assert "No more input: stopped here." in result.output
    wrong = runner.invoke(app, ["data", "answer", str(tmp_path / "nowhere")])
    assert wrong.exit_code == 1 and "ERROR" in wrong.output
