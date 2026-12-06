"""The number-pair review: which pairs a step makes equal, the export a person fills in,
and the rule a tally gives. Every sentence is invented."""

import pytest
from run_fixture import SLICES, make_world, mock_run
from typer.testing import CliRunner

from asr_eval.cli import app
from asr_eval.data.listen import AnswersExist, SaidTally, read_said
from asr_eval.data.numbers_review import (
    Found,
    Pair,
    collect,
    export_pairs,
    numbers_rule,
    sample,
    step_pairs,
)
from asr_eval.metrics.rates import UNITS, MetricSpec
from asr_eval.normalize import NormOptions

runner = CliRunner()


def specs(language, metric):
    unit = UNITS[metric]
    return (
        MetricSpec("as_written", unit, NormOptions(numbers="as_written")),
        MetricSpec("number_step", unit, NormOptions(numbers="normalized")),
    )


def pairs(language, metric, reference, hypothesis):
    found = step_pairs(reference, hypothesis, language, *specs(language, metric))
    return [(pair.reference, pair.recognizer, pair.becomes) for pair in found]


# --- Which pairs a step makes equal -------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "metric", "reference", "hypothesis", "expected"),
    [
        ("es", "wer", "pon cinco sillas", "pon 5 sillas", [("cinco", "5", "5")]),
        # The words around the number are not part of the pair.
        ("es", "wer", "en dos mil diecinueve llovió", "en 2019 llovió",
         [("dos mil diecinueve", "2019", "2019")]),
        # A time: the colon is punctuation, and the two numbers are one stretch.
        ("es", "wer", "son las ocho treinta y cinco", "son las 8:35",
         [("ocho treinta y cinco", "8 35", "8 35")]),
        # Two numbers with other words between them are two pairs.
        ("es", "wer", "diez gatos y cinco perros", "10 gatos y 5 perros",
         [("diez", "10", "10"), ("cinco", "5", "5")]),
        ("es", "wer", "uno dos tres probando", "1 2 3 probando",
         [("uno dos tres", "1 2 3", "1 2 3")]),
        ("fr", "wer", "il a quatre-vingt-onze ans", "il a 91 ans",
         [("quatre vingt onze", "91", "91")]),
        ("pt", "wer", "faltam vinte e cinco minutos", "faltam 25 minutos",
         [("vinte e cinco", "25", "25")]),
        ("en", "wer", "twenty five kites", "25 kites", [("twenty five", "25", "25")]),
        # shichi-ji ni okoshite, "wake me at seven"
        ("ja", "cer", "七時に起こして", "7時に起こして", [("七", "7", "7")]),
        # jū-man en desu, "it is a hundred thousand yen": two ways to write the same sum
        ("ja", "cer", "10万円です", "十万円です", [("10万", "十万", "100000")]),
        # san ten go kiro, "three point five kilos"
        ("ja", "cer", "三点五キロ", "3.5キロ", [("三点五", "3.5", "3.5")]),
        ("zh", "cer", "一共三百六十五天", "一共365天", [("三百六十五", "365", "365")]),
        # Two years joined by `y`, the second ending in `y cinco`: each number is traced to
        # the words that spelled it, however often a word stands near it.
        ("es", "wer",
         "entre mil novecientos ochenta y mil novecientos ochenta y cinco",
         "entre 1980 y 1985",
         [("mil novecientos ochenta", "1980", "1980"),
          ("mil novecientos ochenta y cinco", "1985", "1985")]),
    ],
)  # fmt: skip
def test_what_a_step_makes_equal(language, metric, reference, hypothesis, expected):
    assert pairs(language, metric, reference, hypothesis) == expected


@pytest.mark.parametrize(
    ("language", "metric", "reference", "hypothesis"),
    [
        ("es", "wer", "pon cinco sillas", "pon cinco sillas"),  # written the same way
        ("es", "wer", "pon cinco sillas", "pon seis sillas"),  # not made equal: a wrong number
        ("es", "wer", "pon 5 sillas", "pon 5 sillas"),  # the step touched neither side
        ("es", "wer", "una silla", "1 silla"),  # a lone article is not converted
        # nisen nijūyo-nen against 2023: three digits in common are not the same number
        ("ja", "cer", "二千二十四年", "2023年"),
        # Whisper's step writes `200m` as `200 m`. The `200` then matches, and the `m` is
        # still an error: half of a rewritten piece is no pair.
        ("en", "wer", "a 200m dash", "a 200 dash"),
        ("ko", "cer", "다섯 시에", "5시에"),  # daseot si-e, "at five": Korean has no step
    ],
)
def test_what_is_not_a_pair(language, metric, reference, hypothesis):
    if language == "ko":
        with pytest.raises(ValueError, match="has no number step"):
            pairs(language, metric, reference, hypothesis)
    else:
        assert pairs(language, metric, reference, hypothesis) == []


def test_pairs_are_counted_per_language_over_every_system():
    works = [
        ("es", "wer", [("a", "pon cinco sillas"), ("b", "son las dos")]),
        ("ja", "cer", [("c", "七時に起こして")]),  # shichi-ji ni okoshite
    ]
    hypotheses = {
        "one": {"a": "pon 5 sillas", "b": "son las 2", "c": "7時に起こして"},
        "two": {"a": "pon 5 sillas", "b": "son las dos"},  # it did not transcribe c
    }
    found = collect(works, hypotheses, specs)
    assert found["es"].counts == {Pair("cinco", "5", "5"): 2, Pair("dos", "2", "2"): 1}
    assert found["es"].systems[Pair("cinco", "5", "5")] == {"one", "two"}
    assert found["ja"].counts == {Pair("七", "7", "7"): 1}


# --- The export ---------------------------------------------------------------------------


def many(count):
    found = Found.empty()
    for number in range(count):
        found.add([Pair(f"palabra{number}", str(number), str(number))] * (number + 1), "one")
    return found


def test_the_sample_is_seeded_and_does_not_follow_how_often_a_pair_occurred():
    found = many(30)
    chosen = sample(found, 10, seed=1234, language="es")
    assert chosen == sample(found, 10, seed=1234, language="es")
    assert len(set(chosen)) == 10
    assert chosen != sample(found, 10, seed=99, language="es")
    assert chosen != sample(found, 10, seed=1234, language="fr")
    by_count = sorted(found.counts, key=found.counts.__getitem__, reverse=True)[:10]
    assert set(chosen) != set(by_count)
    assert len(sample(found, 100, seed=1234, language="es")) == 30  # never more than there are


def test_the_export_has_an_empty_answer_column_and_is_never_written_over(tmp_path):
    found = many(3)
    chosen = sample(found, 3, seed=1, language="es")
    page = export_pairs(chosen, found, dest=tmp_path, language="es")
    lines = (tmp_path / "pairs.tsv").read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t") == [
        "n", "reference", "recognizer", "becomes", "count", "systems", "same",
    ]  # fmt: skip
    assert len(lines) == 4 and all(line.endswith("\t") for line in lines[1:])
    first = lines[1].split("\t")
    assert first[1:4] == [chosen[0].reference, chosen[0].recognizer, chosen[0].becomes]
    assert first[4] == str(found.counts[chosen[0]]) and first[5] == "1"
    text = page.read_text(encoding="utf-8")
    assert "never commit" in text and "3 of 3 distinct pairs" in text
    assert read_said(tmp_path / "pairs.tsv", "same") == SaidTally(blank=3)
    # A second export over an untouched file is fine. Over an answer it is refused.
    export_pairs(chosen, found, dest=tmp_path, language="es")
    answered = "\n".join([lines[0], lines[1] + "yes", *lines[2:]]) + "\n"
    (tmp_path / "pairs.tsv").write_text(answered, encoding="utf-8")
    with pytest.raises(AnswersExist, match="holds 1 answer"):
        export_pairs(chosen, found, dest=tmp_path, language="es")
    assert (tmp_path / "pairs.tsv").read_text(encoding="utf-8") == answered
    assert read_said(tmp_path / "pairs.tsv", "same") == SaidTally(yes=1, blank=2)


def test_a_japanese_export_reads_both_sides_out():
    """Seven o'clock, written 七時 and 7時. Both reading columns are machine-made, and the
    page says so. The dictionary reads the first as "nana ji"; people mostly say
    "shichi-ji". That is the kind of reading the warning is about."""
    from asr_eval.normalize import ja_reading

    found = Found.empty()
    found.add([Pair("七時", "7時", "7時")], "one")
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as folder:
        page = export_pairs(
            list(found.counts), found, dest=Path(folder), language="ja", reading=ja_reading.romaji
        )
        header, row = (Path(folder) / "pairs.tsv").read_text(encoding="utf-8").splitlines()
        assert header.split("\t")[6:] == ["reference_romaji", "recognizer_romaji", "same"]
        assert row.split("\t")[6:8] == ["nana ji", "7 ji"]
        assert "machine-made" in page.read_text(encoding="utf-8")


# --- The rule -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("yes", "no", "unclear", "rule"),
    [
        (9, 0, 5, "as_written"),  # nine judged: too few, whatever they say
        (10, 0, 0, "normalized"),
        (19, 1, 0, "normalized"),  # one "no" in twenty judged
        (18, 1, 0, "as_written"),  # one in nineteen is more than one in twenty
        (18, 2, 0, "as_written"),  # two in twenty
        (38, 2, 0, "normalized"),  # two in forty
        (39, 2, 30, "normalized"),  # two in forty-one, and unclear answers are not judged
        (37, 2, 30, "as_written"),  # two in thirty-nine is more than one in twenty
        (0, 0, 0, "as_written"),  # nothing read
    ],
)
def test_the_rule_a_tally_gives(yes, no, unclear, rule):
    assert numbers_rule(SaidTally(yes=yes, no=no, unclear=unclear)) == rule


# --- The commands -------------------------------------------------------------------------


@pytest.mark.usefixtures("no_rule_frozen")
def test_review_and_tally_end_to_end(tmp_path):
    world = make_world(tmp_path, SLICES)
    heard = {
        "fleurs/en_us/a4": "the kiln needs 5 more bricks",
        "openslr/arf_1_02": "3 ranas cantan en el tejado",
    }
    _, record = mock_run(world, heard)
    dirs = ["--data-dir", str(world.data_dir), "--manifests-dir", str(world.manifests_dir)]
    made = runner.invoke(
        app,
        ["data", "numbers-review", "--run", record.run_id, *dirs,
         "--results-dir", str(world.results_dir)],
        env={"COLUMNS": "200"},
    )  # fmt: skip
    assert made.exit_code == 0, made.output
    folder = world.data_dir / "review" / "numbers"
    english = (folder / "en" / "pairs.tsv").read_text(encoding="utf-8").splitlines()
    assert english[1].split("\t")[1:4] == ["five", "5", "5"]
    spanish = (folder / "es" / "pairs.tsv").read_text(encoding="utf-8").splitlines()
    assert spanish[1].split("\t")[1:4] == ["tres", "3", "3"]
    # The command reads the repo's own config, which has Korean slices too.
    assert "no number step, so as written whatever is read: ko, zh-en" in made.output
    # Nothing has been read: every language with a step is as written, for now.
    tally = runner.invoke(app, ["data", "numbers-tally", "--data-dir", str(world.data_dir)])
    assert tally.exit_code == 0, tally.output
    spanish_line = next(line for line in tally.output.splitlines() if line.startswith("es "))
    assert "as_written: under 10 judged" in spanish_line and "not frozen" in spanish_line
    assert "as_written: no number step" in tally.output
    # An answer is kept: a second export leaves that folder alone.
    path = folder / "es" / "pairs.tsv"
    path.write_text(path.read_text(encoding="utf-8").rstrip("\n") + "yes\n", encoding="utf-8")
    again = runner.invoke(
        app,
        ["data", "numbers-review", "--run", record.run_id, *dirs,
         "--results-dir", str(world.results_dir)],
        env={"COLUMNS": "200"},
    )  # fmt: skip
    assert again.exit_code == 0 and "left alone" in again.output
    assert path.read_text(encoding="utf-8").endswith("yes\n")
    # A typo in the answer column is an error, not an answer.
    path.write_text(path.read_text(encoding="utf-8").replace("yes\n", "yse\n"), encoding="utf-8")
    assert (
        runner.invoke(app, ["data", "numbers-tally", "--data-dir", str(world.data_dir)]).exit_code
        != 0
    )
