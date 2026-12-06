"""The spot-check page: which rules fired on a reference, and that only dev text is shown."""

import io
import subprocess
import sys

import numpy as np
import soundfile
from typer.testing import CliRunner

from asr_eval import settings
from asr_eval.cli import app
from asr_eval.data.manifest import Utterance, write_jsonl
from asr_eval.normalize.review import (
    RULES,
    fired,
    make_row,
    render_html,
    review_slice,
    summary_table,
)

runner = CliRunner()


def test_fired_names_the_special_rules():
    assert fired("hola mundo", "es") == ()
    assert fired("[UNK] 好的", "zh") == ("tag",)
    assert fired("llame a_letter todos", "es") == ("tts-markup",)
    assert fired("a_letter", "fr") == ()  # the markup rule is Spanish only
    assert fired("de Lima (ADL) Inc", "es") == ("parentheses",)
    assert fired("図書館（LIB）は", "ja") == ("parentheses",)
    assert fired("19 500 personas", "es") == ("digit-group",)
    assert fired("en 2019 500 personas", "es") == ()
    assert fired("twenty one dollars", "en") == ("number-step",)
    assert fired("400,000 people", "en") == ()  # the comma goes with or without the step
    assert fired("uh", "en") == ("empty",)  # Whisper drops fillers
    assert fired("tengo veinticinco gatos", "es") == ("number-step",)
    assert fired("una silla y un farol", "es") == ()  # a lone article is left alone
    assert fired("七時に起こして", "ja") == ("number-step",)  # shichi-ji ni okoshite
    assert fired("19 500 personas y dos gatos", "es") == ("digit-group", "number-step")
    assert fired("스물다섯", "ko") == ()  # seumul-daseot, "twenty-five": Korean has no step
    assert fired("(solo esto)", "es") == ("empty", "parentheses")
    assert set(fired("[UNK] (x) 1,000", "ko")) <= set(RULES)


def test_a_row_shows_both_parentheses_variants_only_where_they_differ():
    row = make_row("de Lima (ADL) Inc", "es")
    assert (row.normalized, row.parentheses) == ("de lima inc", "de lima adl inc")
    plain = make_row("¿Cómo va todo?", "es")
    assert (plain.normalized, plain.parentheses, plain.reading, plain.romaji) == (
        "cómo va todo",
        None,
        None,
        None,
    )


def test_a_row_is_normalized_by_the_rule_it_is_given_and_shows_the_other_way_beside_it():
    """The page shows what scoring does. Once a language's rules are frozen, the second
    column is the reference under them, and the other columns turn each rule round."""
    from asr_eval.normalize import NormOptions

    frozen = NormOptions(parentheses="keep", numbers="normalized")
    row = make_row("de Lima (ADL) tiene veinticinco gatos", "es", frozen)
    assert row.normalized == "de lima adl tiene 25 gatos"
    assert row.parentheses == "de lima tiene 25 gatos"  # dropped, since the rule keeps
    assert row.numbers == "de lima adl tiene veinticinco gatos"  # as written
    review = review_slice(
        "es/x", "es", "wer", {"dev": ["de Lima (ADL) Inc"]}, n=1, per_rule=1, seed=1, rule=frozen
    )
    assert review.sample[0].normalized == "de lima adl inc"
    assert review.by_rule["parentheses"][0].parentheses == "de lima inc"


def test_a_row_shows_numbers_the_other_way_only_where_that_differs():
    """With the step for a language that is scored without one until its rule is frozen,
    and without it for English."""
    assert make_row("tengo veinticinco gatos", "es").numbers == "tengo 25 gatos"
    assert make_row("hola mundo", "es").numbers is None
    english = make_row("twenty one kites", "en")
    assert (english.normalized, english.numbers) == ("21 kites", "twenty one kites")
    assert make_row("스물다섯", "ko").numbers is None


def test_a_japanese_row_carries_the_reading_and_romaji():
    """kodomo, "child". Both columns are machine-made."""
    row = make_row("子供。", "ja")
    assert (row.normalized, row.reading, row.romaji) == ("子供", "コドモ", "kodomo.")


def review(texts, **kwargs):
    settings_ = {"n": 2, "per_rule": 1, "seed": 1234}
    return review_slice("es/x", "es", "wer", texts, **{**settings_, **kwargs})


DEV = ["uno", "uno", "dos (b)", "tres", "(solo)", "cuatro (d)"]


def test_review_counts_and_samples_distinct_dev_references():
    result = review({"dev": DEV, "test": ["secreto (x)", "(y)", "(z)"]})
    assert (result.references, result.distinct) == (6, 5)
    assert len(result.sample) == 2
    # Four of the five distinct references hold a number word: uno, dos, tres, cuatro.
    assert result.rule_counts == {"empty": 1, "parentheses": 3, "number-step": 4}
    assert [len(rows) for rows in result.by_rule.values()] == [1, 1, 1]  # per_rule caps the rows
    assert result.empty == {"dev": 1, "test": 2}


def test_review_is_seeded():
    assert review({"dev": DEV}) == review({"dev": list(reversed(DEV))})
    assert review({"dev": DEV}).sample != review({"dev": DEV}, seed=99).sample


def test_the_page_never_shows_test_text_and_escapes_what_it_shows():
    result = review({"dev": ["a <b> & c", "dos (b)"], "test": ["SECRETO DE TEST"]}, n=5)
    page = render_html([result], n=5)
    assert "secreto" not in page.lower()
    assert "a &lt;b&gt; &amp; c" in page
    assert "never commit" in page
    table = summary_table([result])
    assert "es/x" in table and "dos" not in table  # counts only


def test_the_page_shows_readings_only_for_japanese():
    japanese = review_slice("ja/x", "ja", "cer", {"dev": ["子供。"]}, n=1, per_rule=1, seed=1)
    spanish = review({"dev": ["hola"]})
    assert "Romaji (machine-made)" in render_html([japanese], n=1)
    assert "kodomo" in render_html([japanese], n=1)
    assert "Romaji" not in render_html([spanish], n=1)


def test_an_empty_reference_is_visible_on_the_page():
    page = render_html([review({"dev": ["(solo)"]}, n=1)], n=1)
    assert "(nothing)" in page


# --- the script and the listening export, end to end on a tiny data folder --------------------


def make_slice(data_dir, name, language, texts, split="dev"):
    utts = []
    for n, text in enumerate(texts):
        utt_id = f"x/{name.replace('/', '_')}_{split}_{n}"
        path = data_dir / "audio16k" / f"{utt_id}.flac"
        path.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        soundfile.write(buffer, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
        path.write_bytes(buffer.getvalue())
        utts.append(
            Utterance(
                id=utt_id,
                source="fleurs",
                split=split,
                language=language,
                locale=language,
                slice=name,
                speaker_id=None,
                duration_s=0.1,
                ref_text=text,
                audio_path=f"audio16k/{utt_id}.flac",
                meta={"sentence_id": str(n)},
            )
        )
    write_jsonl(data_dir / "manifests" / name / f"{split}.jsonl", utts)


def test_the_script_writes_the_page_from_dev_and_counts_test(tmp_path):
    make_slice(tmp_path, "es-419/fleurs", "es", ["¿Cómo va todo?", "de Lima (ADL) Inc"])
    # The script scores by the repo's own rules, and Spanish keeps the words in parentheses
    # since the freeze. A reference that is only a tag is empty under any rule.
    make_slice(tmp_path, "es-419/fleurs", "es", ["TEXTO DE TEST", "[ruido]"], split="test")
    done = subprocess.run(
        [
            sys.executable,
            str(settings.PROJECT_ROOT / "scripts" / "show_normalization.py"),
            "--data-dir",
            str(tmp_path),
            "--slices",
            "es-419/*",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    page = (tmp_path / "review" / "normalization" / "index.html").read_text(encoding="utf-8")
    assert "de lima adl inc" in page and "cómo va todo" in page
    assert "texto de test" not in page.lower()
    line = next(line for line in done.stdout.splitlines() if line.startswith("es-419/fleurs"))
    assert line.split()[-2:] == ["0", "1"]  # empty in dev, empty in test
    assert "TEXTO" not in done.stdout


def test_listen_where_parentheses_exports_dev_clips_with_such_words(tmp_path):
    make_slice(tmp_path, "en/fleurs", "en", ["no marks", "the agency (NASA) said", "(ADL) Inc"])
    result = runner.invoke(
        app, ["data", "listen", "en/fleurs", "--where", "parentheses", "--data-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / "listen" / "en/fleurs" / "dev-parentheses"
    rows = (out / "clips.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "n\tclip\tseconds\ttext\tsaid"
    assert sorted(row.split("\t")[3] for row in rows[1:]) == ["(ADL) Inc", "the agency (NASA) said"]
    assert "<mark>(NASA)</mark>" in (out / "index.html").read_text(encoding="utf-8")


def test_listen_where_parentheses_adds_romaji_for_japanese(tmp_path):
    make_slice(tmp_path, "ja/fleurs", "ja", ["図書館（LIB）は"])
    result = runner.invoke(
        app, ["data", "listen", "ja/fleurs", "--where", "parentheses", "--data-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    rows = (tmp_path / "listen" / "ja/fleurs" / "dev-parentheses" / "clips.tsv").read_text(
        encoding="utf-8"
    )
    assert rows.splitlines()[0] == "n\tclip\tseconds\ttext\tromaji\tsaid"
    assert "toshokan" in rows  # machine-made romaji beside the Japanese text


def test_listen_where_parentheses_refuses_test(tmp_path):
    make_slice(tmp_path, "en/fleurs", "en", ["(ADL) Inc"], split="test")
    args = ["--where", "parentheses", "--split", "test", "--data-dir", str(tmp_path)]
    result = runner.invoke(app, ["data", "listen", "en/fleurs", *args])
    assert result.exit_code != 0
    assert "dev only" in result.output
    assert not (tmp_path / "listen").exists()
    other = runner.invoke(app, ["data", "listen", "en/fleurs", "--where", "digits"])
    assert other.exit_code != 0


def test_parentheses_tally_reports_and_changes_nothing(tmp_path, no_rule_frozen):
    make_slice(tmp_path, "en/fleurs", "en", [f"clip {n} (x)" for n in range(12)])
    args = ["--data-dir", str(tmp_path)]
    assert runner.invoke(app, ["data", "parentheses-tally", *args]).exit_code == 0
    runner.invoke(app, ["data", "listen", "en/fleurs", "--where", "parentheses", *args])
    path = tmp_path / "listen" / "en/fleurs" / "dev-parentheses" / "clips.tsv"
    lines = path.read_text(encoding="utf-8").splitlines()
    answers = ["yes"] * 8 + ["no"] * 3 + [""]
    filled = [lines[0]] + [line + answer for line, answer in zip(lines[1:], answers, strict=True)]
    path.write_text("\n".join(filled) + "\n", encoding="utf-8")
    result = runner.invoke(app, ["data", "parentheses-tally", *args])
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if line.startswith("en "))
    assert row.split()[:6] == ["en", "8", "3", "0", "1", "keep"]
    assert "not frozen" in row


def test_listen_again_refuses_to_overwrite_answers(tmp_path):
    make_slice(tmp_path, "en/fleurs", "en", ["the agency (NASA) said", "(ADL) Inc"])
    args = ["data", "listen", "en/fleurs", "--where", "parentheses", "--data-dir", str(tmp_path)]
    assert runner.invoke(app, args).exit_code == 0
    path = tmp_path / "listen" / "en/fleurs" / "dev-parentheses" / "clips.tsv"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], lines[1] + "no", lines[2]]) + "\n", encoding="utf-8")
    written = path.read_bytes()
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "written by a person" in result.output
    assert path.read_bytes() == written


def test_a_plain_japanese_export_also_carries_romaji(tmp_path):
    """Japanese text is shown with its reading, wherever it is shown."""
    make_slice(tmp_path, "ja/fleurs", "ja", ["図書館は静かです", "猫がいます"])
    args = ["data", "listen", "ja/fleurs", "--split", "dev", "--data-dir", str(tmp_path)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    out = tmp_path / "listen" / "ja/fleurs" / "dev"
    rows = (out / "clips.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "n\tclip\tseconds\ttext\tromaji\tnotes"
    assert any("toshokan" in row for row in rows[1:])
    assert "machine-made" in (out / "index.html").read_text(encoding="utf-8")
    make_slice(tmp_path, "en/fleurs", "en", ["plain english"])
    runner.invoke(
        app, ["data", "listen", "en/fleurs", "--split", "dev", "--data-dir", str(tmp_path)]
    )
    english = (tmp_path / "listen" / "en/fleurs" / "dev" / "clips.tsv").read_text(encoding="utf-8")
    assert english.splitlines()[0] == "n\tclip\tseconds\ttext\tnotes"


def test_a_chinese_slice_is_exported_with_two_columns_and_tallied_by_kind(tmp_path):
    """Invented references: twelve with a phrase in Chinese characters in parentheses,
    twelve with a Latin-script gloss, and one with both."""
    phrases = [f"第{n}天下雨（雨下得很大{n}）" for n in range(12)]
    glosses = [f"他第{n}次喝茶（Tea {n}）" for n in range(12)]
    make_slice(tmp_path, "zh/fleurs", "zh", [*phrases, *glosses, "小猫（Kitty）在睡觉（睡得很香）"])
    args = ["--data-dir", str(tmp_path)]
    made = runner.invoke(
        app, ["data", "listen", "zh/fleurs", "--where", "parentheses", "--n", "25", *args]
    )
    assert made.exit_code == 0, made.output
    path = tmp_path / "listen" / "zh/fleurs" / "dev-parentheses" / "clips.tsv"
    rows = [row.split("\t") for row in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0][-4:] == ["cjk", "latin", "said_cjk", "said_latin"] and len(rows) == 26
    page = (path.parent / "index.html").read_text(encoding="utf-8")
    assert 'mark class="cjk"' in page and 'mark class="latin"' in page
    # Nothing heard: both kinds on the default, and so the language.
    empty = runner.invoke(app, ["data", "parentheses-tally", *args])
    assert empty.exit_code == 0, empty.output
    assert "together: drop" in empty.output
    # Every Chinese phrase was said, and no gloss was: the third variant.
    filled = [rows[0]]
    for row in rows[1:]:
        cjk, latin = ("yes" if row[-4] else ""), ("no" if row[-3] else "")
        filled.append([*row[:-2], cjk, latin])
    path.write_text("\n".join("\t".join(row) for row in filled) + "\n", encoding="utf-8")
    result = runner.invoke(app, ["data", "parentheses-tally", *args])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    cjk = next(line for line in lines if line.startswith("zh cjk"))
    latin = next(line for line in lines if line.startswith("zh latin"))
    assert cjk.split()[2:7] == ["13", "0", "0", "0", "keep"]  # 12 phrases and the clip with both
    assert latin.split()[2:7] == ["0", "13", "0", "0", "drop"]
    assert "together: keep_cjk" in result.output
    # The answers are safe from a second export.
    again = runner.invoke(app, ["data", "listen", "zh/fleurs", "--where", "parentheses", *args])
    assert again.exit_code == 1 and "answer(s) written by a person" in again.output
