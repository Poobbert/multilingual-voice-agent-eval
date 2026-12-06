"""The number counter, the duration buckets and the code-switching breakdown. Every
expected value follows from the alignment written out in the comment."""

import pytest

from asr_eval.metrics.align import EditCounts
from asr_eval.metrics.codeswitch import SwitchCounts, breakdown
from asr_eval.metrics.rates import (
    DigitMismatches,
    MetricSpec,
    aggregate_by,
    bucket_labels,
    digit_mismatches,
    duration_bucket,
    error_regions,
    score_tokens,
    score_utterance,
)
from asr_eval.normalize import NormOptions

WER = MetricSpec("wer", "word")
CER = MetricSpec("cer", "char")
MER = MetricSpec("mer", "mixed")
EDGES = [1, 2, 4, 8]


# --- numbers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ref", "hyp", "language", "spec", "regions", "errors"),
    [
        # cinco -> 5: one substitution
        ("trae cinco sillas azules", "trae 5 sillas azules", "es", WER, 1, 1),
        # the other direction: the reference has the digit
        ("trae 5 sillas azules", "trae cinco sillas azules", "es", WER, 1, 1),
        # 2019 -> dos, then "mil" and "diecinueve" inserted: three errors in one place
        ("en 2019", "en dos mil diecinueve", "es", WER, 1, 3),
        # shichi-ji, "seven o'clock": the kanji numeral against the digit, one character
        ("七時に起こして", "7時に起こして", "ja", CER, 1, 1),
        # jū-go nin, "fifteen people": two characters against two
        ("15人", "十五人", "ja", CER, 1, 2),
        # two separate places in one utterance
        ("de 3 a 5", "de tres a cinco", "es", WER, 2, 2),
        # a number that is simply wrong is not a formatting mismatch
        ("son 20", "son 21", "es", WER, 0, 0),
        # a dropped number is not one either: the other side is empty
        ("el 5", "el", "es", WER, 0, 0),
        # the region also holds another error (gatos -> perros): not counted, by design
        ("tengo 3 gatos", "tengo tres perros", "es", WER, 0, 0),
        # a unit in the same token: 100m is not "only digits"
        ("100m de altura", "cien metros de altura", "es", WER, 0, 0),
        # no error at all
        ("a las 5", "a las 5", "es", WER, 0, 0),
    ],
)
def test_digit_mismatches_golden(ref, hyp, language, spec, regions, errors):
    found = digit_mismatches(score_utterance(ref, hyp, language, spec))
    assert found == DigitMismatches(regions=regions, errors=errors)


def test_the_counter_does_not_check_that_the_numbers_agree():
    """`15` against `cincuenta` (fifty) counts: one side is only digits and the other has
    none. The counter measures formatting, with this known overcount."""
    found = digit_mismatches(score_utterance("son 15", "son cincuenta", "es", WER))
    assert found == DigitMismatches(regions=1, errors=1)


def test_english_number_words_meet_digits_only_with_the_number_step():
    no_step = MetricSpec("wer_no_number_step", "word", NormOptions(numbers="as_written"))
    with_step = score_utterance("wake me at five", "wake me at 5", "en", WER)
    without = score_utterance("wake me at five", "wake me at 5", "en", no_step)
    assert digit_mismatches(with_step) == DigitMismatches()
    assert digit_mismatches(without) == DigitMismatches(regions=1, errors=1)


def test_digit_mismatches_add_up():
    assert DigitMismatches(1, 3) + DigitMismatches(2, 2) == DigitMismatches(3, 5)


def test_error_regions_are_runs_between_matches():
    # a=a | b and c missing | d=d, e=e | y inserted
    score = score_tokens(["a", "b", "c", "d", "e"], ["a", "d", "e", "y"])
    regions = error_regions(score.ops)
    assert [[op.kind for op in region] for region in regions] == [["del", "del"], ["ins"]]
    assert error_regions(score_tokens(["a"], ["a"]).ops) == []


# --- duration buckets and groups -------------------------------------------------------------


def test_bucket_labels():
    assert bucket_labels(EDGES) == ["0-1", "1-2", "2-4", "4-8", "8+"]
    assert bucket_labels([0.5]) == ["0-0.5", "0.5+"]


@pytest.mark.parametrize(
    ("duration", "label"),
    [
        (0.3, "0-1"),
        (0.999, "0-1"),
        (1.0, "1-2"),  # an edge belongs to the bucket above it
        (1.99, "1-2"),
        (2.0, "2-4"),
        (7.9, "4-8"),
        (8.0, "8+"),
        (30.0, "8+"),
    ],
)
def test_duration_bucket(duration, label):
    assert duration_bucket(duration, EDGES) == label


def test_aggregate_by_group():
    """Two short clips with 1 error in 4 tokens, one long clip with 1 error in 10."""
    items = [
        (duration_bucket(0.8, EDGES), EditCounts(hits=2)),
        (duration_bucket(0.6, EDGES), EditCounts(hits=1, subs=1)),
        (duration_bucket(5.0, EDGES), EditCounts(hits=9, dels=1)),
    ]
    groups = aggregate_by(items)
    assert list(groups) == ["0-1", "4-8"]
    assert groups["0-1"].utterances == 2
    assert groups["0-1"].error_rate == pytest.approx(1 / 4)
    assert groups["4-8"].error_rate == pytest.approx(1 / 10)
    assert aggregate_by([]) == {}


def test_aggregate_by_voice_gives_per_voice_results():
    """The same grouping serves the per-voice results shown beside a synthetic number."""
    groups = aggregate_by(
        [("voice-a", EditCounts(hits=3, subs=1)), ("voice-b", EditCounts(hits=4))]
    )
    assert {voice: rates.error_rate for voice, rates in groups.items()} == {
        "voice-a": pytest.approx(0.25),
        "voice-b": pytest.approx(0.0),
    }


# --- code-switching --------------------------------------------------------------------------


def switch(ref: str, hyp: str) -> SwitchCounts:
    return breakdown(score_utterance(ref, hyp, "zh-en", MER))


def test_breakdown_one_wrong_english_word():
    """我 今 天 去 | shopping mall, with shopping -> shop. One switch point, between 去 and
    shopping; the error is on shopping, which is beside it."""
    assert switch("我今天去 shopping mall", "我今天去 shop mall") == SwitchCounts(
        cjk_tokens=4,
        latin_tokens=2,
        latin_errors=1,
        switch_points=1,
        switch_tokens=2,
        switch_errors=1,
    )


def test_breakdown_english_written_as_chinese():
    """我 去 | shopping mall against 我 去 购 物 中 心. The alignment: 我=我, 去=去, 购 and 物
    inserted, shopping -> 中, mall -> 心.

    - By script: the two inserted characters are CJK errors; the two substitutions are
      on Latin-script words.
    - Both substitutions cross scripts.
    - At the switch point (去 | shopping): the two insertions fall into the gap, and
      shopping is beside it: three errors. mall is the one error away from it.
    """
    counts = switch("我去 shopping mall", "我去购物中心")
    assert counts == SwitchCounts(
        cjk_tokens=2,
        latin_tokens=2,
        cjk_errors=2,
        latin_errors=2,
        switch_points=1,
        switch_tokens=2,
        switch_errors=3,
        cross_script_subs=2,
    )
    assert counts.errors == 4
    assert counts.cjk_error_rate == pytest.approx(1.0)
    assert counts.latin_error_rate == pytest.approx(1.0)
    assert counts.switch_error_rate == pytest.approx(3 / 2)
    assert counts.away_error_rate == pytest.approx(1 / 2)


def test_breakdown_two_switch_points_and_a_shared_neighbour():
    """好 | ok | 吗: two switch points; all three tokens are beside one. ok is deleted."""
    counts = switch("好 ok 吗", "好吗")
    assert counts == SwitchCounts(
        cjk_tokens=2,
        latin_tokens=1,
        latin_errors=1,
        switch_points=2,
        switch_tokens=3,
        switch_errors=1,
    )
    assert counts.away_error_rate is None  # no token is away from a switch


def test_breakdown_errors_away_from_any_switch():
    """我 们 去 | mall: the error is on 我, two tokens before the switch."""
    counts = switch("我们去 mall", "你们去 mall")
    assert counts == SwitchCounts(
        cjk_tokens=3, latin_tokens=1, cjk_errors=1, switch_points=1, switch_tokens=2
    )
    assert counts.switch_error_rate == pytest.approx(0.0)
    assert counts.away_error_rate == pytest.approx(1 / 2)


def test_a_number_is_not_a_switch_of_language():
    """我 有 | 3 | 个: the digit run is "other", and no switch point is counted."""
    counts = switch("我有 3 个", "我有 3 个")
    assert counts == SwitchCounts(cjk_tokens=3, other_tokens=1)


def test_breakdown_without_a_switch():
    assert switch("今天很好", "今天不好") == SwitchCounts(cjk_tokens=4, cjk_errors=1)
    assert switch("hello world", "hello") == SwitchCounts(latin_tokens=2, latin_errors=1)
    assert switch("", "") == SwitchCounts()
    assert SwitchCounts().cjk_error_rate is None


def test_breakdown_parts_add_up_to_the_whole():
    cases = [
        ("我今天去 shopping mall", "我今天 shop 去 mall 了"),
        ("okay 那我们 start 吧", "ok 那我 start 把 now"),
        ("我有 3 个 apple", "我有三个 apple"),
    ]
    total = SwitchCounts()
    for ref, hyp in cases:
        score = score_utterance(ref, hyp, "zh-en", MER)
        counts = breakdown(score)
        assert counts.errors == score.counts.errors
        assert counts.ref_tokens == score.counts.ref_len
        assert counts.switch_errors <= counts.errors
        total += counts
    assert total.ref_tokens == sum(
        score_utterance(ref, hyp, "zh-en", MER).counts.ref_len for ref, hyp in cases
    )
