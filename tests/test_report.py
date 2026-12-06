"""The report: each table on small made-up score files with the expected cells written out, what
the builder refuses to read, and that the committed report is what the results give.

The slices are real names from configs/slices.yaml; every count is invented.
"""

import re

import pytest
from no_rules import no_rules

from asr_eval import settings
from asr_eval.config import (
    MetricsConfig,
    PublishedConfig,
    PublishedNumber,
    load_metrics_config,
    load_models_config,
    load_published_config,
    load_slices_config,
)
from asr_eval.report import tables
from asr_eval.report.build import differing, render, sections, write
from asr_eval.report.data import Data, ReportError, Run, load, number_rows, versions

SLICES = load_slices_config()
METRICS = no_rules()  # the repo's settings, with no rule frozen: for the fixtures below
MODELS = load_models_config()


def a_row(name, wrong, of, *, digits=0, numbers="as_written", role="primary", low=None, high=None):
    """A metric row with `wrong` substitutions in `of` reference tokens."""
    rate = wrong / of
    return {
        "name": name, "role": role, "unit": "word", "options": "default", "numbers": numbers,
        "reading": name.startswith("reading_"), "rate": rate,
        "low": rate - 0.01 if low is None else low, "high": rate + 0.01 if high is None else high,
        "confidence": 0.95, "resamples": 10_000, "hits": of - wrong, "subs": wrong, "dels": 0,
        "ins": 0, "utterances_with_errors": wrong, "utterance_error_share": 0.5,
        "insertion_rate": 0.0, "length_ratio": 1.0, "digit_regions": digits,
        "digit_errors": digits,
    }  # fmt: skip


def an_entry(language, metric, rows, *, clusters=40, kind="speaker", low_n=False, decode=None,
             numbers=None, **more):  # fmt: skip
    return {
        "language": language, "decode_language": decode or language, "metric": metric,
        "role": "reported", "manifest_sha256": "0" * 64, "references_sha256": "1" * 64,
        "rule": {"parentheses": "drop", "parentheses_frozen": numbers is not None,
                 "numbers": numbers, "numbers_frozen": numbers is not None},
        "n": {"utterances": 300, "clusters": clusters, "cluster_kind": kind, "speakers": clusters,
              "seconds": 5400.0, "low_n": low_n, "scope": None},
        "empty_hypotheses": 0, "empty_references": 0, "rows": rows, **more,
    }  # fmt: skip


def a_run(
    model, split, slices, *, lang="forced", kind="full", variant=None, caveats=(), wall=120.0
):
    totals = {
        "recordings": 300 * len(slices), "audio_s": 5400.0 * len(slices), "decode_s": 60.0,
        "rtfx": 90.0, "wall_s": wall, "empty": 0, "truncated": 0, "detected": {},
        "vram": {"allocated_mib": 2048, "reserved_mib": 4096},
        "speed_caveats": None if caveats is None else list(caveats),
    }  # fmt: skip
    run_id = f"20261116-{model}-{split}-{lang}-{variant or 'x'}"
    scores = {
        "format": 3,
        "versions": versions(),
        "run_id": run_id,
        "split": split,
        "slices": slices,
    }
    return Run(run_id, kind, model, split, lang, variant, 32, totals, scores)


def some(runs, *, split="test", comparisons=(), experiments=(), published=(), metrics=METRICS):
    return Data(
        runs=tuple(runs), experiments=tuple(experiments), comparisons=tuple(comparisons),
        slices=SLICES, metrics=metrics, models=MODELS,
        published=PublishedConfig(published=list(published)), split=split,
    )  # fmt: skip


def cells(table, first):
    """The row of a table whose first cell is `first`, by column name."""
    (found,) = [row for row in table.rows if row[0] == first or row[1] == first]
    return dict(zip(table.columns, found, strict=True))


# Japanese: small is better on dev, large on test. Korean: 20 of 80 errors are digits.
def japanese(wrong, of=1000):
    rows = [a_row("cer", wrong, of), a_row("reading_cer", wrong // 2, of, role="beside")]
    return an_entry("ja", "cer", rows)


def korean(wrong=80, digits=20):
    return an_entry("ko", "cer", [a_row("cer", wrong, 1000, digits=digits)], kind="sentence")


@pytest.fixture
def two_systems():
    return some(
        [
            a_run("whisper-small", "dev", {"ja/cv": japanese(100), "ko/fleurs": korean()}),
            a_run("whisper-large-v3", "dev", {"ja/cv": japanese(120), "ko/fleurs": korean(70)}),
            a_run("whisper-small", "test", {"ja/cv": japanese(150), "ko/fleurs": korean(90, 30)}),
            a_run("whisper-large-v3", "test", {"ja/cv": japanese(110), "ko/fleurs": korean(60, 6)}),
        ]
    )


# --- How a number is written ----------------------------------------------------------------


def test_numbers_are_written_one_way():
    assert tables.pct(0.1234) == "12.3"
    assert tables.pct(None) == "–"
    assert tables.signed(0.012) == "+1.2" and tables.signed(-0.25) == "-25.0"
    assert tables.span(0.1, 0.125) == "10.0 to 12.5"
    assert tables.signed_span(-0.02, 0.01) == "-2.0 to +1.0"
    assert tables.rate_ci(a_row("wer", 150, 1000)) == "15.0 (14.0 to 16.0)"
    assert tables.rate_ci(None) == "–"
    assert tables.share(20, 80) == "25.0" and tables.share(0, 0) == "–"
    assert tables.count(13929) == "13,929"
    assert tables.clock(59.4) == "59 s" and tables.clock(207.5) == "3 min 28 s"


def test_a_table_is_markdown_with_its_notes_under_it():
    table = tables.Table("T", ("a", "b"), (("1", "2"),), intro="Why.", notes=("n1", "n2"))
    assert table.markdown() == "### T\n\nWhy.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- n1\n- n2\n"


# --- The headline ----------------------------------------------------------------------------


def test_the_headline_shows_the_system_that_was_best_on_dev_with_its_test_numbers(two_systems):
    table = tables.headline(two_systems)
    # ja/cv: whisper-small has the lower dev rate (100 against 120 in 1000), so it is shown,
    # with its test result: 150 in 1000. On test the large model is better; that is not
    # what picks the row.
    japan = cells(table, "`ja/cv`")
    assert (japan["Market"], japan["System"]) == ("Japanese", "whisper-small")
    assert (japan["Rate, %"], japan["95% CI"]) == ("15.0", "14.0 to 16.0")
    assert (japan["Utterances"], japan["Clusters"], japan["Hours"]) == (
        "300",
        "40 speakers",
        "1.50",
    )
    # ko/fleurs: the large model is better on dev (70 against 80). Its test row: 60 errors,
    # 6 of them a digit against a word: 10.0% of its errors.
    korea = cells(table, "`ko/fleurs`")
    assert (korea["System"], korea["Rate, %"]) == ("whisper-large-v3", "6.0")
    assert korea["Number formatting, % of its errors"] == "10.0"
    assert table.rows[0][1] == "`ja/cv`"  # Japanese leads: the market order is the config's


def test_a_language_with_no_number_step_is_marked_and_the_mark_is_explained(two_systems):
    table = tables.headline(two_systems)
    assert "as written ‡" in cells(table, "`ko/fleurs`")["Flags"]
    assert "as written ‡" not in cells(table, "`ja/cv`")["Flags"]
    assert "number rule not frozen" in cells(table, "`ja/cv`")["Flags"]
    (mark,) = [note for note in table.notes if note.startswith("‡")]
    assert "includes digits-against-words differences" in mark


def test_flags_low_n_a_forced_language_and_a_rule_frozen_as_written():
    mixed = an_entry("zh-en", "mer", [a_row("mer", 5, 10)], low_n=True, decode="zh")
    assert tables.flags(mixed) == ["low-n", "as written ‡", "decoded as zh"]
    frozen = an_entry("es", "wer", [a_row("wer", 5, 10)], numbers="as_written")
    assert tables.flags(frozen) == ["as written, by its rule"]
    stepped = an_entry(
        "es", "wer", [a_row("wer", 5, 10, numbers="normalized")], numbers="normalized"
    )
    assert tables.flags(stepped) == []


def test_a_slices_note_stands_under_every_table_that_shows_it():
    spanish = an_entry("es", "wer", [a_row("wer", 30, 1000)])
    data = some(
        [a_run("whisper-small", split, {"es-es/smassive": spanish}) for split in ("dev", "test")]
    )
    note = next(spec.note for spec in SLICES.slices if spec.name == "es-es/smassive")
    assert f"`es-es/smassive`: {note}" in tables.headline(data).notes
    (table,) = tables.by_system(data)
    assert f"`es-es/smassive`: {note}" in table.notes


def test_a_slice_with_no_dev_split_shows_the_first_system_that_ran_it():
    official = an_entry("zh-en", "mer", [a_row("mer", 400, 1000)], decode="zh")
    data = some([a_run("whisper-small", "test", {"zh-en/ascend/mixed": official})])
    assert data.best_on_dev("zh-en/ascend/mixed") is None
    assert cells(tables.headline(data), "`zh-en/ascend/mixed`")["System"] == "whisper-small"


def test_every_system_has_a_column_and_a_missing_run_shows_as_missing(two_systems):
    runs = [*two_systems.runs, a_run("qwen3-asr-0.6b", "test", {"ja/cv": japanese(90)})]
    by_market = {table.title: table for table in tables.by_system(some(runs))}
    table = by_market["Japanese: every system"]
    assert table.columns == (
        "Slice",
        "Metric",
        "whisper-small",
        "whisper-large-v3",
        "qwen3-asr-0.6b",
        "Flags",
    )
    row = cells(table, "`ja/cv`")
    assert (row["whisper-small"], row["qwen3-asr-0.6b"]) == (
        "15.0 (14.0 to 16.0)",
        "9.0 (8.0 to 10.0)",
    )
    assert cells(by_market["Korean: every system"], "`ko/fleurs`")["qwen3-asr-0.6b"] == "–"


# --- Numbers ---------------------------------------------------------------------------------


def spanish(numbers=None):
    """40 errors as written, 10 of them digits against words; 31 with the step, 1 of them."""
    plain = a_row("wer", 40, 1000, digits=10)
    stepped = a_row("wer", 31, 1000, digits=1, numbers="normalized")
    if numbers == "normalized":
        rows = [stepped, {**plain, "name": "wer_no_number_step", "role": "sensitivity"}]
    else:
        rows = [plain, {**stepped, "name": "wer_number_step", "role": "sensitivity"}]
    return an_entry("es", "wer", rows, numbers=numbers)


@pytest.mark.parametrize("numbers", [None, "as_written", "normalized"])
def test_the_as_written_row_is_found_whichever_row_is_the_headline(numbers):
    plain, stepped = number_rows(spanish(numbers))
    assert (plain["numbers"], plain["subs"]) == ("as_written", 40)
    assert (stepped["numbers"], stepped["subs"]) == ("normalized", 31)
    assert number_rows(korean()) == (korean()["rows"][0], None)


def test_the_number_table_shows_both_rows_and_says_where_there_is_no_step():
    metrics = MetricsConfig.model_validate(
        {**METRICS.model_dump(), "parentheses": {"es": "drop"}, "numbers": {"es": "normalized"}}
    )
    slices = {"es/cv/mexico": spanish("normalized"), "ko/fleurs": korean()}
    data = some(
        [a_run("whisper-small", split, slices) for split in ("dev", "test")], metrics=metrics
    )
    table = tables.number_counter(data)
    # Spanish, frozen with its step: 10 of 40 errors as written are digits against words,
    # and 1 of the 31 that are left with the step.
    assert cells(table, "`es/cv/mexico`") == {
        "Slice": "`es/cv/mexico`", "System": "whisper-small", "Headline numbers": "normalized",
        "As written: errors": "40", "As written: digits against words": "10",
        "As written: %": "25.0", "With the step: errors": "31",
        "With the step: digits against words": "1", "With the step: %": "3.2",
    }  # fmt: skip
    korea = cells(table, "`ko/fleurs`")
    assert (korea["Headline numbers"], korea["As written: %"]) == ("as written", "25.0")
    assert (korea["With the step: errors"], korea["With the step: %"]) == ("no step", "–")


def test_the_gap_to_english_is_between_as_written_rows():
    # English: 60 errors with Whisper's number step, 80 as written. Spanish: 100 as written.
    english = an_entry("en", "wer", [
        a_row("wer", 60, 1000, numbers="normalized"),
        {**a_row("wer_no_number_step", 80, 1000), "role": "sensitivity"},
    ])  # fmt: skip
    slices = {
        "en/fleurs": english,
        "es-419/fleurs": an_entry("es", "wer", [a_row("wer", 100, 1000)], kind="sentence"),
        "ja/fleurs": japanese(100),
    }
    data = some([a_run("whisper-small", split, slices) for split in ("dev", "test")])
    table = tables.gap_to_english(data)
    assert len(table.rows) == 1  # Japanese is scored by character: no gap is computed
    row = cells(table, "`es-419/fleurs`")
    assert row["English control"] == "`en/fleurs`"
    assert row["Slice WER, %"] == "10.0 (9.0 to 11.0)"
    assert row["English WER, %"] == "8.0 (7.0 to 9.0)"  # not the 6.0 of the headline
    assert row["Difference, points"] == "+2.0"


def test_japanese_shows_both_levels(two_systems):
    table = tables.japanese(two_systems)
    assert table.rows[0] == ("`ja/cv`", "whisper-small", "15.0 (14.0 to 16.0)", "7.5 (6.5 to 8.5)")


# --- Speed, the flags, the sanity check ------------------------------------------------------


def test_a_time_is_quoted_only_from_a_run_with_nothing_against_it():
    slices = {"ja/cv": japanese(100)}
    data = some(
        [
            a_run("whisper-small", "test", slices, wall=207.5),
            a_run("whisper-large-v3", "test", slices, caveats=["at the end the GPU was busy"]),
            a_run("whisper-large-v3-turbo", "test", slices, caveats=None),
        ]
    )
    table = tables.speed(data)
    quiet = cells(table, "whisper-small")
    assert (quiet["Wall-clock"], quiet["RTFx"]) == ("3 min 28 s", "90")
    assert quiet["Peak VRAM, MiB (allocated / reserved)"] == "2,048 / 4,096"
    assert (quiet["Recordings"], quiet["Audio, h"]) == ("300", "1.50")
    busy = cells(table, "whisper-large-v3")
    assert (busy["Wall-clock"], busy["RTFx"]) == ("not quotable", "not quotable")
    assert busy["Peak VRAM, MiB (allocated / reserved)"] == "2,048 / 4,096"  # memory still stands
    assert cells(table, "whisper-large-v3-turbo")["RTFx"] == "not quotable"
    assert table.notes == (
        "`20261116-whisper-large-v3-test-forced-x`: at the end the GPU was busy",
        "`20261116-whisper-large-v3-turbo-test-forced-x`: its speed was not judged",
    )


def test_a_markets_flag_rows_and_why_one_is_missing():
    kept = {"n": {"utterances": 280}, "row": a_row("wer", 28, 1000)}
    french = an_entry("fr", "wer", [a_row("wer", 30, 1000)], flag_rows={
        "without_transcript_reported": kept,
        "with_unvalidated": {"omitted": "the market has no unvalidated recordings"},
    })  # fmt: skip
    data = some([a_run("whisper-small", s, {"fr-fr/smassive": french}) for s in ("dev", "test")])
    (row,) = tables.flag_rows(data).rows
    assert row == (
        "`fr-fr/smassive`", "whisper-small", "3.0 (2.0 to 4.0), n = 300",
        "2.8 (1.8 to 3.8), n = 280", "– (the market has no unvalidated recordings)",
    )  # fmt: skip


def published(percent, note=None, row="cer", why=None, printed=None):
    return PublishedNumber(
        system="whisper-small", slice="ja/cv", row=row, percent=percent, source="A paper, table 2",
        url="https://example.org/paper", decoding="beam 5 with a temperature fallback",
        normalizer="its own basic normalizer; CER", note=note, beyond_twofold=why,
        printed=printed,
    )  # fmt: skip


def test_the_sanity_table_sets_ours_beside_the_published_rate_with_how_each_was_made(two_systems):
    # Ours on test: 15.0%. Published: 12.0%. 15 / 12 = 1.25.
    data = some(two_systems.runs, published=[published(12.0)])
    table = tables.sanity(data)
    row = cells(table, "whisper-small")
    assert (row["Published, %"], row["Ours, %"]) == ("12.0", "15.0 (14.0 to 16.0) `cer`")
    assert row["Ours over published"] == "1.25"
    assert row["The source's decoding"] == "beam 5 with a temperature fallback"
    assert row["The source's normalizer"] == "its own basic normalizer; CER"
    assert row["Source and what else differs"] == "[A paper, table 2](https://example.org/paper)"
    assert "greedy, language forced" in table.intro
    # A published rate keeps the decimals its source printed.
    assert [tables.as_printed(value) for value in (15.0, 6.1, 4.08, 27.05)] == [
        "15.0",
        "6.1",
        "4.08",
        "27.05",
    ]
    # A number can't say that its source printed a final zero: the entry gives the text.
    assert tables.as_printed(5.2) == "5.2" and tables.as_printed(5.2, "5.20") == "5.20"
    exact = some(two_systems.runs, published=[published(12.5, printed="12.50")])
    assert cells(tables.sanity(exact), "whisper-small")["Published, %"] == "12.50"
    with pytest.raises(ValueError, match="is not the number"):
        published(12.5, printed="12.05")
    # Another system's rate on the same test set says whose it is.
    theirs = published(12.0).model_copy(update={"whose": "a fine-tuned baseline"})
    row = cells(tables.sanity(some(two_systems.runs, published=[theirs])), "whisper-small")
    assert row["Published, %"] == "12.0 (a fine-tuned baseline)"


def test_a_gap_beyond_twofold_needs_its_explanation(two_systems):
    # Ours 15.0% against a published 6.0%: 2.5 times.
    refused = r"2\.50 times the published rate.*no `beyond_twofold`"
    with pytest.raises(ReportError, match=refused):
        tables.sanity(some(two_systems.runs, published=[published(6.0)]))
    # A note about something else that differs is not the explanation. Many entries carry
    # one through a shared YAML anchor, so a note alone must not open the guard.
    with pytest.raises(ReportError, match=refused):
        tables.sanity(some(two_systems.runs, published=[published(6.0, note="Another version.")]))
    entry = published(6.0, note="Another version.", why="Clips cut short count as deletions.")
    row = cells(tables.sanity(some(two_systems.runs, published=[entry])), "whisper-small")
    assert row["Ours over published"] == "2.50 **"
    assert row["Source and what else differs"].endswith(
        "). Another version. Clips cut short count as deletions."
    )
    # Less than half counts the same way: 15.0% against 40.0%.
    with pytest.raises(ReportError, match=r"0\.38 times"):
        tables.sanity(some(two_systems.runs, published=[published(40.0)]))
    # A published number for a row or a slice we do not have is left out, not guessed.
    assert tables.sanity(some(two_systems.runs, published=[published(12.0, row="wer")])) is None


# --- Two runs compared -----------------------------------------------------------------------


def a_comparison(before, after, slices, *, split="test", gate=False):
    return {
        "format": 1, "versions": versions(), "split": split,
        "baseline": {"run_id": before.run_id}, "candidate": {"run_id": after.run_id},
        "settings": {"gate": gate, "error_rate_margin": 0.05 if gate else None, "targets": []},
        "slices": slices, "verdict": None,
    }  # fmt: skip


def a_paired(name, before, after, low, high, *, clusters=40, low_n=False, gate=None):
    delta, relative = after - before, (after - before) / before
    entry = {
        "language": "ja", "metric": "cer", "role": "reported",
        "n": {"utterances": 300, "clusters": clusters, "cluster_kind": "speaker", "low_n": low_n,
              "scope": None},
        "rows": [{"name": name, "role": "primary", "baseline": before, "candidate": after,
                  "delta": {"point": delta, "low": low, "high": high},
                  "relative": {"point": relative, "low": low / before, "high": high / before},
                  "excludes_zero": low > 0 or high < 0}],
    }  # fmt: skip
    if gate:
        settle = 400 if gate == "INCONCLUSIVE" else None
        entry["gate"] = {"outcome": gate, "clusters_to_settle": settle}
    return entry


def test_small_against_large_reads_the_comparison_file(two_systems):
    large, small = two_systems.run("whisper-large-v3"), two_systems.run("whisper-small")
    slices = {
        "ja/cv": a_paired("cer", 0.11, 0.15, 0.02, 0.06),
        "ja/fleurs": a_paired("cer", 0.10, 0.11, -0.01, 0.03, clusters=12, low_n=True),
    }
    data = some(two_systems.runs, comparisons=[a_comparison(large, small, slices)])
    (table,) = tables.system_pairs(data)
    assert table.title == "whisper-small against whisper-large-v3"
    assert cells(table, "`ja/cv`") == {
        "Slice": "`ja/cv`", "Row": "cer", "Baseline, %": "11.0", "Candidate, %": "15.0",
        "Change, points": "+4.0", "95% CI": "+2.0 to +6.0", "Relative, %": "+36.4",
        "Separated from 0": "yes", "n": "40 speakers",
    }  # fmt: skip
    assert cells(table, "`ja/fleurs`")["Separated from 0"] == "low-n: direction only"
    assert large.run_id in table.notes[1] and small.run_id in table.notes[1]
    # A comparison of the other split is not this table's.
    other = a_comparison(large, small, slices, split="dev")
    assert tables.system_pairs(some(two_systems.runs, comparisons=[other])) == []


def test_the_detected_languages_are_listed_for_reported_slices_only():
    """A supplement slice is never reported on its own, and a comparability slice never
    appears in the main tables. An auto run holds both, with what it detected
    in each: the table of detected languages leaves them out, as the paired table does."""

    def chinese(**more):
        return an_entry("zh", "cer", [a_row("cer", 50, 1000)], **more)

    names = ("zh-en/ascend/zh", "es-es/smassive/unvalidated", "zh-en/ascend-official")
    forced = a_run("whisper-large-v3", "test", {name: chinese() for name in names})
    auto = a_run(
        "whisper-large-v3",
        "test",
        {name: chinese(detected={"zh": 250, "en": 50}) for name in names},
        lang="auto",
    )
    paired = {name: a_paired("cer", 0.05, 0.06, 0.00, 0.02) for name in names}
    data = some([forced, auto], comparisons=[a_comparison(forced, auto, paired)])
    detected = next(
        table
        for table in tables.forced_against_auto(data)
        if table.title == "whisper-large-v3: the languages it detected"
    )
    assert [row[0] for row in detected.rows] == ["`zh-en/ascend/zh`"]
    assert detected.rows[0][1:] == ("300", "zh 83.3%, en 16.7%")


def test_a_rule_that_is_only_the_default_is_marked_as_such():
    """A language with fewer than 10 judged clips is frozen on drop, and the report says
    so. The same holds for a number rule that is as written because nobody read the
    pairs: it is the default, and must not read as a finding."""
    from asr_eval.config import Tallies

    unjudged = Tallies()
    french = an_entry(
        "fr", "wer", [a_row("wer", 5, 100, numbers="normalized")], numbers="normalized"
    )
    assert tables.flags(french, unjudged) == ["parentheses: default"]
    japanese_ = an_entry("ja", "cer", [a_row("cer", 5, 100)], numbers="as_written")
    assert tables.flags(japanese_, unjudged) == ["as written, not judged", "parentheses: default"]
    judged = Tallies(
        parentheses={"fr": {"yes": 12, "no": 1}},
        parentheses_by_script={"zh": {"cjk": {"yes": 12, "no": 1}, "latin": {"yes": 1, "no": 14}}},
        numbers={"ja": {"yes": 20, "no": 3}},
    )
    assert tables.flags(french, judged) == []
    assert tables.flags(japanese_, judged) == ["as written, by its rule", "parentheses: default"]
    chinese = an_entry("zh", "cer", [a_row("cer", 5, 100)], numbers="as_written")
    assert tables.flags(chinese, judged) == ["as written, not judged"]
    # Nine answers are under the minimum: still the default.
    few = Tallies(parentheses={"fr": {"yes": 9, "no": 0}})
    assert tables.flags(french, few) == ["parentheses: default"]
    for flag in ("parentheses: default", "as written, not judged"):
        assert tables.flag_notes([flag]) and "default" in tables.flag_notes([flag])[0]
    # A slice whose rules are not frozen yet has no default to mark.
    assert tables.flags(an_entry("fr", "wer", [a_row("wer", 5, 100)]), unjudged) == [
        "number rule not frozen"
    ]


def every_table(data):
    return [table for section in sections(data) for table in section.tables]


def test_a_low_n_slice_is_marked_wherever_the_report_shows_its_numbers():
    """`low-n` is marked wherever the slice appears: in the sensitivity tables, the number
    table and the sanity table too, where such a slice is shown with its interval."""
    data = repo_data("test")
    low = {
        name
        for run in data.runs
        if run.split == "test"
        for name, entry in run.scores["slices"].items()
        if entry["n"]["low_n"] and entry["role"] != "supplement"
    }
    assert {"es/slr/ar", "es-es/smassive/born-spain", "zh-en/ascend-official"} <= low
    seen = 0
    for table in every_table(data):
        for row in table.rows:
            if any(cell.startswith(f"`{name}`") for name in low for cell in row):
                seen += 1
                assert any("low-n" in cell for cell in row), (table.title, row[0])
        if any(f"`{name}`" in table.title for name in low):
            assert any("low-n" in note for note in table.notes), table.title
    assert seen > 50  # the check found rows to look at


def test_a_slices_note_stands_under_every_table_of_the_report_that_shows_it():
    """A slice's note is stated beside its results wherever they appear: under every table
    that shows the slice, not under the headline and the every-system tables only."""
    data = repo_data("test")
    noted = [spec for spec in SLICES.slices if spec.note]
    assert any(spec.name == "es-es/smassive" for spec in noted)
    seen = 0
    for table in every_table(data):
        for spec in noted:
            shown = any(cell.startswith(f"`{spec.name}`") for row in table.rows for cell in row)
            if shown or f"`{spec.name}`" in table.title:
                seen += 1
                assert f"`{spec.name}`: {spec.note}" in table.notes, (table.title, spec.name)
    assert seen > 20


def test_a_comparison_that_is_not_what_its_runs_score_files_say_is_refused():
    """A comparison records no rule, and the normalizer version does not move when a rule
    does. One made before a rule changed, beside score files made after, passed every
    check and showed its old rates in the paired tables."""
    from asr_eval.report.data import _check_scores, check_comparison

    def run_with(model, wrong):
        entry = an_entry("ja", "cer", [a_row("cer", wrong, 1000)])
        return a_run(model, "test", {"ja/cv": entry})

    large, small = run_with("whisper-large-v3", 110), run_with("whisper-small", 150)
    runs = {run.run_id: run for run in (large, small)}
    comparison = a_comparison(large, small, {"ja/cv": a_paired("cer", 0.11, 0.15, 0.02, 0.06)})
    comparison["settings"].update(resamples=10_000, confidence=0.95)
    check_comparison("a--b.json", comparison, runs, METRICS)
    # The score files were made again and the comparison was not.
    rescored = {**runs, small.run_id: run_with("whisper-small", 140)}
    with pytest.raises(ReportError, match=r"ja/cv `cer` is not what .* score file says"):
        check_comparison("a--b.json", comparison, rescored, METRICS)
    # A row the score file no longer has: a rule renamed it.
    renamed = a_comparison(large, small, {"ja/cv": a_paired("cer_old", 0.11, 0.15, 0.02, 0.06)})
    renamed["settings"].update(resamples=10_000, confidence=0.95)
    with pytest.raises(ReportError, match="asr-eval compare"):
        check_comparison("a--b.json", renamed, runs, METRICS)
    # Other bootstrap settings, or another gate margin, than today's.
    fewer = {**comparison, "settings": {**comparison["settings"], "resamples": 1000}}
    with pytest.raises(ReportError, match="other bootstrap settings"):
        check_comparison("a--b.json", fewer, runs, METRICS)
    gated = {
        **comparison,
        "settings": {**comparison["settings"], "gate": True, "error_rate_margin": 0.10},
    }
    with pytest.raises(ReportError, match=r"another margin.*--gate"):
        check_comparison("a--b.json", gated, runs, METRICS)
    # A score file's own intervals are held to the same settings.
    stale = an_entry("ja", "cer", [{**a_row("cer", 110, 1000), "resamples": 1000}])
    scores = {"format": 3, "versions": versions(), "slices": {"ja/cv": stale}}
    with pytest.raises(ReportError, match="other bootstrap settings"):
        _check_scores("r1", scores, METRICS)


def test_the_duration_table_does_not_depend_on_the_last_system():
    buckets = {"0-2": {"rate": 0.2, "utterances": 40}, "2+": {"rate": 0.1, "utterances": 60}}
    ascend = an_entry("zh", "cer", [a_row("cer", 50, 1000)], duration_buckets=buckets)
    runs = [
        a_run("whisper-small", "test", {"zh-en/ascend/zh": ascend}),
        a_run("whisper-large-v3", "test", {"ja/cv": japanese(100)}),  # no ASCEND slice
    ]
    (table,) = tables.by_duration(some(runs))
    assert table.rows == (("whisper-small", "20.0", "10.0"), ("Recordings", "40", "60"))


def test_the_figures_follow_the_rules_the_report_states():
    from asr_eval.report import charts

    # A market scored in two units gets a panel per unit: never CER and WER on one axis.
    chinese = an_entry("zh", "cer", [a_row("cer", 100, 1000)], decode="zh")
    english = an_entry("en", "wer", [a_row("wer", 800, 1000)], decode="zh")
    mixed = {"zh-en/ascend/zh": chinese, "zh-en/ascend/en": english}
    data = some([a_run("whisper-small", split, mixed) for split in ("dev", "test")])
    svg = charts.headline(data).svg
    assert "Mandarin–English code-switching, CER" in svg
    assert "Mandarin–English code-switching, WER" in svg
    # In the pairs figure the colour says what the drawn interval shows: the relative
    # change's. Here the absolute change is recorded as separated and the relative is not.
    large = a_run("whisper-large-v3", "test", {"ja/cv": japanese(110)})
    small = a_run("whisper-small", "test", {"ja/cv": japanese(150)})
    paired = a_paired("cer", 0.11, 0.15, 0.02, 0.06)
    paired["rows"][0]["relative"] = {"point": 0.36, "low": -0.05, "high": 0.60}
    figure = charts.pairs(
        some([large, small], comparisons=[a_comparison(large, small, {"ja/cv": paired})])
    )
    assert figure.svg.count('r="5" class="accent"') == 1  # the legend's, and no data dot
    # In the numbers figure a low-n slice is hollow, as in every other figure.
    spanish_ = an_entry("es", "wer", [a_row("wer", 40, 1000, digits=10)], clusters=10, low_n=True)
    one = {"es/slr/ar": spanish_}
    svg = charts.numbers(some([a_run("whisper-small", s, one) for s in ("dev", "test")])).svg
    assert 'class="hollow before"' in svg


def test_a_gated_comparison_shows_the_outcome_and_what_would_settle_it(two_systems):
    large, small = two_systems.run("whisper-large-v3"), two_systems.run("whisper-small")
    slices = {
        "ja/cv": a_paired("cer", 0.11, 0.15, 0.02, 0.06, gate="FAIL"),
        "ja/fleurs": a_paired("cer", 0.10, 0.11, -0.01, 0.03, gate="INCONCLUSIVE"),
    }
    comparison = a_comparison(large, small, slices, gate=True)
    (table,) = tables.system_pairs(some(two_systems.runs, comparisons=[comparison]))
    assert cells(table, "`ja/cv`")["Gate"] == "FAIL"
    # The gate reads the relative change's interval, so the table shows that one too:
    # 0.02 and 0.06 points on a baseline of 0.11.
    assert cells(table, "`ja/cv`")["Relative, 95% CI"] == "+18.2 to +54.5"
    open_risk = cells(table, "`ja/fleurs`")
    assert (open_risk["Gate"], open_risk["Clusters that would settle it"]) == (
        "INCONCLUSIVE",
        "about 400",
    )
    assert any("rules out a regression beyond 5.0%" in note for note in table.notes)
    assert any("rough" in note for note in table.notes)


# --- What the builder refuses, and the report as a whole -------------------------------------


def test_a_score_file_from_other_versions_or_other_rules_is_refused():
    from asr_eval.report.data import _check_scores

    scores = {"format": 3, "versions": versions(), "slices": {"ja/cv": japanese(100)}}
    _check_scores("r1", scores, METRICS)
    fix = re.escape("other versions. Make it again: `asr-eval score r1`")
    with pytest.raises(ReportError, match=fix):
        _check_scores("r1", {**scores, "versions": {**versions(), "norm": "1"}}, METRICS)
    with pytest.raises(ReportError, match="other versions"):
        _check_scores("r1", {**scores, "format": 2}, METRICS)
    # The rules were frozen after this file was scored: it has to be scored again.
    frozen = MetricsConfig.model_validate(
        {**METRICS.model_dump(), "parentheses": {"ja": "drop"}, "numbers": {"ja": "normalized"}}
    )
    with pytest.raises(ReportError, match="ja/cv was scored under other rules than today's"):
        _check_scores("r1", scores, frozen)


def test_no_run_on_the_split_is_no_report(two_systems):
    with pytest.raises(ReportError, match="no system has a full test run"):
        render(some([run for run in two_systems.runs if run.split == "dev"]))


def test_the_report_is_the_same_text_every_time_and_leaves_empty_sections_out(two_systems):
    text = render(two_systems)
    assert text == render(two_systems)
    assert text.startswith("# REPORT\n")
    assert "Do not edit it" in text
    assert "**Split:** test." in text and "dev rendering" not in text
    titles = [section.title for section in sections(two_systems)]
    assert titles[0] == "Headline" and "Japanese" in titles
    assert "Small against large" not in titles  # no comparison file, no section
    assert "Sanity check" not in titles  # nothing published is configured in this data
    assert [line for line in text.splitlines() if line.startswith("## ")][1] == "## 1. Headline"
    dev = render(some(two_systems.runs, split="dev"))
    assert "This is a dev rendering" in dev


def test_writing_the_report_twice_changes_nothing_and_a_stale_figure_goes(two_systems, tmp_path):
    from asr_eval.report.build import Figure

    figures = [Figure("headline", "What it shows.", "<svg/>\n")]
    paths = {"report_path": tmp_path / "REPORT.md", "figures_dir": tmp_path / "figures"}
    assert differing(two_systems, figures, **paths)  # nothing is written yet
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "old.svg").write_text("<svg/>")
    written = write(two_systems, figures, **paths)
    assert [path.name for path in written] == ["REPORT.md", "headline.svg"]
    assert not (tmp_path / "figures" / "old.svg").exists()
    assert differing(two_systems, figures, **paths) == []
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "![What it shows.](figures/headline.svg)" in text
    (tmp_path / "REPORT.md").write_text(text.replace("15.0", "14.9"), encoding="utf-8")  # typed
    assert differing(two_systems, figures, **paths) == [tmp_path / "REPORT.md"]


# --- The repo's own results --------------------------------------------------------------------


def repo_data(split):
    return load(settings.RESULTS_DIR, slices=SLICES, metrics=load_metrics_config(), models=MODELS,
                published=load_published_config(), split=split)  # fmt: skip


def test_the_committed_results_load_and_every_kept_score_file_is_current():
    data = repo_data("dev")
    assert data.runs and all(run.kind == "full" for run in data.runs)
    assert all(run.kind == "experiment" for run in data.experiments)
    for comparison in data.comparisons:
        assert data.by_id(comparison["baseline"]["run_id"]) is not None


def test_no_recording_is_named_in_a_rendering_of_the_repos_results():
    """The report is read from files that hold totals only; this pins that it stays so."""
    for split in ("dev", "test"):
        data = repo_data(split)
        if not data.systems():
            continue
        text = render(data)
        assert not re.search(r"(fleurs|openslr|common_voice|speech-massive|slurp)/\S*\d", text)
        assert "client_id" not in text and "audio16k" not in text
        assert all("born-" not in table.title for table in tables.by_duration(data))


def test_the_committed_report_is_what_the_results_give():
    """Every number in docs/REPORT.md comes from `make report`. The report
    and its figures are built again here from the committed results and compared with the
    committed files: a number typed into either fails."""
    from asr_eval.report.charts import figures

    path = settings.DOCS_DIR / "REPORT.md"
    if not path.exists():
        pytest.skip("docs/REPORT.md is not built yet: it needs the test runs")
    data = repo_data("test")
    assert (
        differing(data, figures(data), report_path=path, figures_dir=path.parent / "figures") == []
    )


# --- The figures -------------------------------------------------------------------------------


def test_the_figures_are_wellformed_and_the_same_bytes_every_time(two_systems):
    from xml.etree import ElementTree

    from asr_eval.report.charts import figures

    made = figures(two_systems)
    assert [figure.name for figure in made] == ["headline", "numbers"]  # no Spanish, no pair
    assert [figure.svg for figure in made] == [figure.svg for figure in figures(two_systems)]
    for figure in made:
        root = ElementTree.fromstring(figure.svg)
        assert root.tag.endswith("svg") and root.get("role") == "img"
        assert root.find("{http://www.w3.org/2000/svg}title").text
        assert figure.caption and figure.svg.endswith("</svg>\n")


def test_the_headline_figure_draws_the_dev_best_system_in_blue_and_the_others_in_gray(two_systems):
    from asr_eval.report.charts import headline

    svg = headline(two_systems).svg
    # Two slices, two systems each: one blue mark with its interval and one gray per slice.
    assert svg.count('r="5" class="accent"') == 2 + 1  # and the legend's own key
    assert svg.count('class="context"') == 2 + 1
    assert svg.count('class="accent-line"') == 2 + 2  # two rows, two keys in the legend
    assert "ja/cv · CER" in svg and ">15.0<" in svg  # whisper-small's test rate, printed
    assert "ko/fleurs · CER" in svg and ">6.0<" in svg  # whisper-large-v3's


def test_a_low_n_slice_is_drawn_hollow():
    from asr_eval.report.charts import headline

    thin = an_entry("ja", "cer", [a_row("cer", 100, 1000)], low_n=True, clusters=12)
    data = some([a_run("whisper-small", split, {"ja/cv": thin}) for split in ("dev", "test")])
    svg = headline(data).svg
    assert svg.count('class="hollow accent"') == 1 + 1  # the slice, and the legend's key


def test_no_text_in_a_figure_wears_a_series_color(two_systems):
    from asr_eval.report.charts import figures

    for figure in figures(two_systems):
        classes = set(re.findall(r'<text [^>]*class="([^"]+)"', figure.svg))
        assert classes <= {"ink", "ink2", "muted"}, figure.name


def test_ticks_are_round_and_cover_the_data():
    from asr_eval.report.charts import ticks

    assert ticks(0, 38.2) == [0, 10, 20, 30, 40]
    assert ticks(0, 24.0) == [0, 5, 10, 15, 20, 25]
    assert ticks(0, 9.8) == [0, 2, 4, 6, 8, 10]
    assert ticks(0, 92.8) == [0, 20, 40, 60, 80, 100]
    # A scale of changes: 95 points wide, so steps of 20 (five of 10 would not cover it).
    assert ticks(-60, 35) == [-60, -40, -20, 0, 20, 40]
    assert all(len(ticks(0, high)) <= 6 for high in (1, 3, 7, 13, 26, 51, 130, 400))


def test_the_report_command_writes_a_dev_rendering_under_data_and_checks_it(tmp_path):
    from typer.testing import CliRunner

    from asr_eval.cli import app

    runner = CliRunner()
    made = runner.invoke(app, ["report", "--split", "dev", "--data-dir", str(tmp_path)])
    assert made.exit_code == 0, made.output
    report = tmp_path / "review" / "report-dev" / "REPORT.md"
    assert "This is a dev rendering" in report.read_text(encoding="utf-8")
    assert sorted(path.name for path in (report.parent / "figures").iterdir())[0] == "headline.svg"
    check = runner.invoke(app, ["report", "--split", "dev", "--check", "--data-dir", str(tmp_path)])
    assert check.exit_code == 0 and "up to date" in check.output
    report.write_text(report.read_text(encoding="utf-8") + "typed\n", encoding="utf-8")
    stale = runner.invoke(app, ["report", "--split", "dev", "--check", "--data-dir", str(tmp_path)])
    assert stale.exit_code == 1 and "not what the results give now" in stale.output
    assert runner.invoke(app, ["report", "--split", "train"]).exit_code == 1
