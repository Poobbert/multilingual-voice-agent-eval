"""Scoring one utterance and aggregating many. Every expected value is written out in the test."""

from fractions import Fraction

import pytest

from asr_eval.metrics.align import EditCounts
from asr_eval.metrics.rates import (
    UNITS,
    MetricSpec,
    aggregate,
    metrics_for,
    score_tokens,
    score_utterance,
    tokens_for,
)
from asr_eval.normalize import NormOptions

WER = MetricSpec("wer", "word")
CER = MetricSpec("cer", "char")
MER = MetricSpec("mer", "mixed")


def counts(ref: str, hyp: str, language: str, spec: MetricSpec) -> tuple[int, int, int, int]:
    c = score_utterance(ref, hyp, language, spec).counts
    return c.hits, c.subs, c.dels, c.ins


# --- one utterance ---------------------------------------------------------------------------


def test_wer_counts_after_normalization():
    # "¿Dónde duerme el búho?" against "donde duerme el buho": two accents are missing
    assert counts("¿Dónde duerme el búho?", "donde duerme el buho", "es", WER) == (2, 2, 0, 0)
    # punctuation and case alone are no error
    assert counts("¿Dónde duerme el búho?", "dónde duerme el búho", "es", WER) == (4, 0, 0, 0)


def test_cer_counts_characters():
    # 東京都 against 京都: one character missing of three
    assert counts("東京都。", "京都", "ja", CER) == (2, 0, 1, 0)
    # Korean spacing is not counted
    assert counts("할 수 있다", "할수있다", "ko", CER) == (4, 0, 0, 0)
    # Traditional against Simplified is the same text
    assert counts("這個軟體", "这个软体", "zh", CER) == (4, 0, 0, 0)


def test_mer_counts_characters_and_words():
    """A mixed sentence of six tokens: one wrong word is one error in six."""
    score = score_utterance("我今天去 shopping mall", "我今天去 shop mall", "zh-en", MER)
    assert score.ref == ("我", "今", "天", "去", "shopping", "mall")
    assert (score.counts.hits, score.counts.subs) == (5, 1)
    assert Fraction(score.counts.errors, score.counts.ref_len) == Fraction(1, 6)


def test_empty_hypothesis_and_empty_reference():
    assert counts("uno dos tres", "", "es", WER) == (0, 0, 3, 0)
    assert counts("", "uno dos", "es", WER) == (0, 0, 0, 2)
    # a reference that is only a tag normalizes to nothing: the hypothesis is all insertions
    assert counts("[UNK]", "好的", "zh", CER) == (0, 0, 0, 2)
    assert counts("", "", "es", WER) == (0, 0, 0, 0)


def test_score_keeps_tokens_and_alignment():
    score = score_utterance("A b c", "a x c", "fr", WER)
    assert score.ref == ("a", "b", "c")
    assert score.hyp == ("a", "x", "c")
    assert [op.kind for op in score.ops] == ["match", "sub", "match"]
    assert score_tokens(["a"], ["a"]).counts == EditCounts(hits=1)


def test_reading_level_cer_forgives_spelling_and_nothing_else():
    """子供 against こども (kodomo, "child"): two characters against three on the surface,
    the same three kana at the reading level. Readings are machine-made."""
    surface = MetricSpec("cer", "char")
    reading = MetricSpec("reading_cer", "char", reading=True)
    assert score_utterance("子供", "こども", "ja", surface).counts.errors == 3
    assert score_utterance("子供", "こども", "ja", reading).counts == EditCounts(hits=3)
    # a different word is still an error: 子供 (kodomo) against 大人 (otona, "adult")
    assert score_utterance("子供", "大人", "ja", reading).counts.errors > 0


def test_reading_level_known_limit_is_scored_as_an_error():
    """明日 against あした: the dictionary reads the first asu, so ashita, which is what was
    said, does not match (docs/METRICS.md)."""
    reading = MetricSpec("reading_cer", "char", reading=True)
    score = score_utterance("明日", "あした", "ja", reading)
    assert score.ref == ("ア", "ス")
    assert score.hyp == ("ア", "シ", "タ")
    assert score.counts.errors == 2


def test_reading_is_only_for_japanese():
    with pytest.raises(ValueError, match="Japanese"):
        tokens_for("hello", "en", MetricSpec("reading_wer", "word", reading=True))


# --- many utterances -------------------------------------------------------------------------


def test_corpus_level_is_not_the_mean_of_utterances():
    """One wrong one-word utterance and one perfect nine-word utterance: 1 error in 10
    reference words is 0.1. The mean of the two utterance rates would be 0.5."""
    short = score_utterance("no", "yes", "en", WER).counts
    long = score_utterance("a b c d e f g h i", "a b c d e f g h i", "en", WER).counts
    rates = aggregate([short, long])
    assert rates.error_rate == pytest.approx(0.1)
    per_utterance = [c.errors / c.ref_len for c in (short, long)]
    assert sum(per_utterance) / 2 == pytest.approx(0.5)


def test_aggregate_golden():
    items = [
        EditCounts(hits=2, subs=1, dels=1),  # "a b c d" against "a x c"
        EditCounts(hits=2, ins=1),  # "a b" against "a b q"
        EditCounts(hits=1),  # "a" against "a"
    ]
    rates = aggregate(items)
    assert rates.utterances == 3
    assert rates.counts == EditCounts(hits=5, subs=1, dels=1, ins=1)
    assert rates.counts.ref_len == 7
    assert rates.counts.hyp_len == 7
    assert rates.error_rate == pytest.approx(3 / 7)
    assert rates.insertion_rate == pytest.approx(1 / 7)
    assert rates.length_ratio == pytest.approx(1.0)
    assert rates.utterances_with_errors == 2
    assert rates.utterance_error_share == pytest.approx(2 / 3)


def test_an_empty_reference_adds_insertions_and_no_reference_tokens():
    rates = aggregate([EditCounts(hits=4), EditCounts(ins=2)])
    assert rates.error_rate == pytest.approx(2 / 4)
    assert rates.length_ratio == pytest.approx(6 / 4)
    assert rates.utterance_error_share == pytest.approx(1 / 2)


def test_rates_are_undefined_without_reference_tokens():
    nothing = aggregate([])
    assert nothing.utterances == 0
    assert nothing.error_rate is None
    assert nothing.utterance_error_share is None
    only_insertions = aggregate([EditCounts(ins=3)])
    assert only_insertions.error_rate is None
    assert only_insertions.insertion_rate is None
    assert only_insertions.utterance_error_share == 1.0


def test_an_error_rate_can_exceed_one():
    assert aggregate([EditCounts(subs=1, ins=4)]).error_rate == pytest.approx(5.0)


# --- which numbers a slice gets --------------------------------------------------------------


def names(language: str, metric: str, **kwargs) -> list[str]:
    return [spec.name for spec in metrics_for(language, metric, **kwargs)]


def test_units():
    assert UNITS == {"wer": "word", "cer": "char", "mer": "mixed"}


def test_every_slice_gets_its_metric_and_the_other_parentheses_variant():
    # Languages with nothing of their own to vary: no number step, no script, no accents row.
    assert names("tr", "wer") == ["wer", "wer_parentheses_keep"]
    assert names("ko", "cer") == ["cer", "cer_parentheses_keep"]
    specs = metrics_for("tr", "wer")
    assert specs[0].role == "primary"
    assert specs[0].options == NormOptions()
    assert specs[1].role == "sensitivity"
    assert specs[1].options == NormOptions(parentheses="keep")


def test_a_frozen_keep_rule_swaps_the_two_variants():
    specs = metrics_for("zh", "cer", parentheses="keep")
    assert [spec.name for spec in specs] == [
        "cer",
        "cer_no_script_fold",
        "cer_number_step",
        "cer_parentheses_drop",
        "cer_parentheses_keep_cjk",
    ]
    assert specs[0].options.parentheses == "keep"
    assert specs[1].options == NormOptions(parentheses="keep", script_fold=False)
    assert specs[2].options == NormOptions(parentheses="keep", numbers="normalized")
    assert specs[3].options == NormOptions(parentheses="drop")
    assert specs[4].options == NormOptions(parentheses="keep_cjk")


def test_chinese_frozen_on_a_mixed_rule_has_the_two_plain_ones_beside_it():
    third = metrics_for("zh", "cer", parentheses="keep_cjk")
    assert [spec.name for spec in third][-2:] == ["cer_parentheses_drop", "cer_parentheses_keep"]
    assert third[0].options.parentheses == "keep_cjk"
    # The reverse rule is not one of the three that are always shown: all three stand beside it.
    fourth = [spec.name for spec in metrics_for("zh", "cer", parentheses="keep_latin")]
    assert fourth[-3:] == [
        "cer_parentheses_drop",
        "cer_parentheses_keep",
        "cer_parentheses_keep_cjk",
    ]
    # Another language keeps its two variants, whatever its rule.
    assert names("ja", "cer")[-1] == "cer_parentheses_keep"
    # A recognizer that writes the phrase the speaker read, and skips the gloss: no error
    # under the third variant, and errors under both of the others.
    ref, hyp = "小猫（Kitty）在睡觉（睡得很香）", "小猫在睡觉睡得很香"
    rows = {spec.name: spec for spec in third}
    assert counts(ref, hyp, "zh", rows["cer"]) == (9, 0, 0, 0)
    assert counts(ref, hyp, "zh", rows["cer_parentheses_drop"]) == (5, 0, 0, 4)
    assert counts(ref, hyp, "zh", rows["cer_parentheses_keep"]) == (9, 0, 5, 0)


def test_japanese_gets_reading_level_cer_beside_surface_cer():
    specs = metrics_for("ja", "cer")
    assert [spec.name for spec in specs] == [
        "cer",
        "reading_cer",
        "cer_number_step",
        "reading_cer_number_step",
        "cer_parentheses_keep",
    ]
    assert specs[1].reading and specs[1].role == "beside"
    assert not specs[0].reading


def test_language_specific_sensitivity_rows():
    assert names("es", "wer") == [
        "wer",
        "wer_no_diacritics",
        "wer_number_step",
        "wer_parentheses_keep",
    ]
    # Chinese has three parentheses variants: the rule's own, and the two others beside it.
    assert names("zh", "cer") == [
        "cer",
        "cer_no_script_fold",
        "cer_number_step",
        "cer_parentheses_keep",
        "cer_parentheses_keep_cjk",
    ]
    assert (
        names("fr", "wer")
        == names("pt", "wer")
        == ["wer", "wer_number_step", "wer_parentheses_keep"]
    )
    assert names("ko", "cer") == ["cer", "cer_parentheses_keep"]  # no number step, no row
    assert names("zh-en", "mer") == ["mer", "mer_no_script_fold", "mer_parentheses_keep"]
    assert names("en", "wer") == ["wer", "wer_no_number_step", "wer_parentheses_keep"]


def test_english_without_the_number_step_is_like_for_like_with_other_languages():
    """A comparison across languages uses each language's as-written row (docs/METRICS.md): for
    English, while no rule is frozen, that is the row without Whisper's number step."""
    no_step = next(s for s in metrics_for("en", "wer") if s.name == "wer_no_number_step")
    assert counts("feed the heron at five", "feed the heron at 5", "en", WER) == (5, 0, 0, 0)
    assert counts("feed the heron at five", "feed the heron at 5", "en", no_step) == (4, 1, 0, 0)
    # which is what Spanish gets for the same mismatch
    assert counts("pon una alarma a las cinco", "pon una alarma a las 5", "es", WER) == (5, 1, 0, 0)


def test_a_frozen_number_rule_decides_the_headline_row_and_the_other_variant_stands_beside():
    # Spanish frozen with its step: the headline no longer charges a digit for its word.
    with_step = metrics_for("es", "wer", "drop", "normalized")
    assert [spec.name for spec in with_step] == [
        "wer",
        "wer_no_diacritics",
        "wer_no_number_step",
        "wer_parentheses_keep",
    ]
    ref, hyp = "pon una alarma a las cinco", "pon una alarma a las 5"
    assert counts(ref, hyp, "es", with_step[0]) == (6, 0, 0, 0)
    assert counts(ref, hyp, "es", with_step[2]) == (5, 1, 0, 0)
    # The step goes into the diacritic-insensitive row too: a rule is one per language.
    assert counts("dieciséis búhos", "16 buhos", "es", with_step[1]) == (2, 0, 0, 0)
    # Frozen as written, the same two rows change places.
    as_written = metrics_for("es", "wer", "drop", "as_written")
    assert [spec.name for spec in as_written][2] == "wer_number_step"
    assert counts(ref, hyp, "es", as_written[0]) == (5, 1, 0, 0)
    assert counts(ref, hyp, "es", as_written[2]) == (6, 0, 0, 0)


def test_english_frozen_as_written_loses_whispers_step_from_its_headline():
    specs = metrics_for("en", "wer", "drop", "as_written")
    assert [spec.name for spec in specs] == ["wer", "wer_number_step", "wer_parentheses_keep"]
    assert counts("feed the heron at five", "feed the heron at 5", "en", specs[0]) == (4, 1, 0, 0)
    assert counts("feed the heron at five", "feed the heron at 5", "en", specs[1]) == (5, 0, 0, 0)
    # Frozen with the step, the rows are the ones of a rule that is not frozen.
    assert names("en", "wer", numbers="normalized") == names("en", "wer")


def test_japanese_number_rows_come_at_both_levels():
    """七時 against 7時 (shichi-ji, "seven o'clock"): one character on the surface, and
    still one at the reading level without the step, because a digit has no reading."""
    specs = {spec.name: spec for spec in metrics_for("ja", "cer", "drop", "normalized")}
    assert list(specs) == [
        "cer",
        "reading_cer",
        "cer_no_number_step",
        "reading_cer_no_number_step",
        "cer_parentheses_keep",
    ]
    assert specs["reading_cer_no_number_step"].reading
    assert specs["reading_cer_no_number_step"].role == "sensitivity"
    ref, hyp = "七時に起こして", "7時に起こして"  # shichi-ji ni okoshite
    assert counts(ref, hyp, "ja", specs["cer"]) == (7, 0, 0, 0)
    assert counts(ref, hyp, "ja", specs["cer_no_number_step"]) == (6, 1, 0, 0)
    assert score_utterance(ref, hyp, "ja", specs["reading_cer"]).counts.errors == 0
    assert score_utterance(ref, hyp, "ja", specs["reading_cer_no_number_step"]).counts.errors > 0


def test_normalized_is_refused_for_a_language_with_no_number_step():
    """Its rows would be computed as written and recorded under a rule they did not use."""
    from asr_eval.metrics.rates import RuleNotApplied

    for language, metric in [("ko", "cer"), ("zh-en", "mer"), ("xx", "wer")]:
        with pytest.raises(RuleNotApplied, match=f"{language} has no number step"):
            metrics_for(language, metric, "drop", "normalized")
        # As written is what such a language is anyway: the rows of a rule not frozen.
        assert names(language, metric, numbers="as_written") == names(language, metric)
    assert names("en", "wer", numbers=None) == names("en", "wer")  # not frozen: as before


def test_exactly_one_primary_metric_per_slice():
    for language, metric in [("en", "wer"), ("ja", "cer"), ("zh-en", "mer"), ("xx", "wer")]:
        roles = [spec.role for spec in metrics_for(language, metric)]
        assert roles.count("primary") == 1 and roles[0] == "primary"
