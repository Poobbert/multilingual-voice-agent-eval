"""Scoring stored hypotheses: golden cases, the test-split guard, and what
may never be in a score file.

Every text is invented (tests/run_fixture.py).
"""

import dataclasses
import json
from datetime import date

import pytest
from no_rules import no_rules
from run_fixture import SHARED, SLICES, make_world

from asr_eval import scoring
from asr_eval.config import DecodingConfig, MetricsConfig, MockModelSpec
from asr_eval.data.manifest import Utterance
from asr_eval.metrics.rates import metrics_for
from asr_eval.models.mock import MockModel
from asr_eval.runner import (
    GitState,
    gather,
    identity_for,
    open_run,
    plan_batches,
    recordings_of,
    transcribe,
)
from asr_eval.runs import HYPS_FILE, HypLine, read_hyps
from asr_eval.scoring import (
    NotFrozen,
    ScoreError,
    flag_rows,
    require_frozen,
    score_run,
    score_slice,
    scores_text,
    summarize,
    unfrozen,
)

METRICS = no_rules()  # the repo's settings, with no rule frozen

# What the mock "hears". Anything not listed is heard exactly as its reference.
HEARD = {
    "fleurs/en_us/a2": "walruses borrow my umbrella twice",  # one word lost, one added
    "fleurs/en_us/a3": "",  # nothing at all
    "fleurs/en_us/a4": "the kiln needs 5 more bricks",  # a digit for a word
    "openslr/arf_1_01": "el buho azul pinta la cometa",  # an accent lost
    "common_voice/ja/c1": "ねこが窓で踊ります",  # neko in kana for the kanji; the same reading
    SHARED.id: "lanterns drift past the harbour",  # one word lost
    "ascend/ses9_spk2_L2_0.6_0.9": "我的企鹅喜欢 jazz",  # the last English word lost
}


def run_world(root, *, split="dev", limit=None, heard=HEARD, metrics=METRICS):
    """Build the world, run the mock over it, and return what scoring needs."""
    world = make_world(root, SLICES, split=split)
    works = gather(world.config, ["*"], split, limit=limit, report=world.report,
                   data_dir=world.data_dir, manifests_dir=world.manifests_dir)  # fmt: skip
    texts = {utt.id: utt.ref_text for work in works for utt in work.utterances}
    texts.update({utt_id: text for utt_id, text in heard.items() if utt_id in texts})
    identity = identity_for(
        "mock", MockModelSpec(backend="mock", batch_size=4), works, split=split, lang="forced",
        decoding=DecodingConfig(num_beams=1, max_new_tokens=440), variant=None, versions={},
        seed=world.config.seed, limit=limit,
    )  # fmt: skip
    run_dir, record = open_run(world.results_dir, identity, today=date(2026, 11, 14), log=print)
    batches = plan_batches(recordings_of(works, world.data_dir, max_audio_s=None), 4)
    record = transcribe(run_dir, record, MockModel("mock", texts), batches,
                        git=GitState("f" * 40, False), gpu_before=None, log=print)  # fmt: skip
    return world, run_dir, record


def score(world, run_dir, record, metrics=METRICS, hyps=None):
    return score_run(
        record,
        read_hyps(run_dir / HYPS_FILE) if hyps is None else hyps,
        slices_config=world.config,
        metrics_config=metrics,
        report=world.report,
        data_dir=world.data_dir,
        manifests_dir=world.manifests_dir,
    )


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    world, run_dir, record = run_world(tmp_path_factory.mktemp("scored"))
    return world, run_dir, record, score(world, run_dir, record)


def rows(scores, name):
    return {row["name"]: row for row in scores["slices"][name]["rows"]}


# --- Golden cases -----------------------------------------------------------------------


def test_english_wer_on_a_worked_example(scored):
    # a1: 7 words, all right. a2: "seldom" lost and "twice" added: 4 hits, D1, I1.
    # a3: 4 words, nothing heard: D4. a4: "5" is "five" after Whisper's number step: 6 hits.
    # Reference tokens 7+5+4+6 = 22; hits 17; S0 D5 I1; 6 errors.
    entry = scored[3]["slices"]["en/fleurs"]
    wer = rows(scored[3], "en/fleurs")["wer"]
    assert (wer["role"], wer["unit"], wer["options"], wer["reading"]) == (
        "primary", "word", "default", False,
    )  # fmt: skip
    assert (wer["hits"], wer["subs"], wer["dels"], wer["ins"]) == (17, 0, 5, 1)
    assert wer["rate"] == 6 / 22
    assert (wer["utterances_with_errors"], wer["utterance_error_share"]) == (2, 0.5)
    assert wer["insertion_rate"] == 1 / 22
    assert wer["length_ratio"] == 18 / 22  # hypothesis tokens 7+5+0+6
    assert (wer["digit_regions"], wer["digit_errors"]) == (0, 0)
    assert wer["low"] <= wer["rate"] <= wer["high"]
    assert (wer["confidence"], wer["resamples"]) == (0.95, 10_000)
    assert entry["empty_hypotheses"] == 1
    assert entry["empty_references"] == 0
    # FLEURS has no speakers: its clusters are sentences, and a3 and a4 share one.
    assert entry["n"] == {
        "utterances": 4, "clusters": 3, "cluster_kind": "sentence", "speakers": None,
        "seconds": pytest.approx(2.9), "low_n": True, "scope": None,
    }  # fmt: skip


def test_english_without_the_number_step_charges_the_digit(scored):
    # "five" against "5" is now a substitution: S1 D5 I1, and the counter sees it.
    plain = rows(scored[3], "en/fleurs")["wer_no_number_step"]
    assert plain["role"] == "sensitivity"
    assert plain["options"] == "numbers=as_written"
    assert (plain["hits"], plain["subs"], plain["dels"], plain["ins"]) == (16, 1, 5, 1)
    assert plain["rate"] == 7 / 22
    assert plain["utterances_with_errors"] == 3
    assert (plain["digit_regions"], plain["digit_errors"]) == (1, 1)


def test_spanish_wer_and_its_interval_on_a_worked_example(scored):
    # 6 + 6 + 5 words; "buho" for "búho" is the one error: 1/17. Without diacritics: none.
    es = rows(scored[3], "es/slr/ar")
    assert (es["wer"]["subs"], es["wer"]["hits"]) == (1, 16)
    assert es["wer"]["rate"] == 1 / 17
    assert es["wer_no_diacritics"]["rate"] == 0
    # Two speakers: arf_1 (1 error in 12 words) and arm_2 (0 in 5). A resample draws two
    # with replacement: both arf_1 (2/24), one of each (1/17), both arm_2 (0/10), with
    # chances 1/4, 1/2 and 1/4. So the 2.5th percentile is 0 and the 97.5th is 1/12.
    assert es["wer"]["low"] == 0
    assert es["wer"]["high"] == pytest.approx(1 / 12)
    n = scored[3]["slices"]["es/slr/ar"]["n"]
    assert (n["clusters"], n["cluster_kind"], n["speakers"], n["low_n"]) == (2, "speaker", 2, True)


def test_japanese_cer_with_reading_level_cer_beside_it(scored):
    # c1: 猫 against ねこ (both "neko"): one character substituted, one added, of 8.
    # c2: 9 characters, all right. 17 reference characters, 16 of them hit: CER 2/17.
    # The readings are equal: 11 + 11 kana, no error.
    ja = rows(scored[3], "ja/cv")
    assert list(ja) == [
        "cer",
        "reading_cer",
        "cer_number_step",
        "reading_cer_number_step",
        "cer_parentheses_keep",
    ]
    assert (ja["cer"]["hits"], ja["cer"]["subs"], ja["cer"]["dels"], ja["cer"]["ins"]) == (
        16, 1, 0, 1,
    )  # fmt: skip
    assert ja["cer"]["rate"] == 2 / 17
    reading = ja["reading_cer"]
    assert (reading["role"], reading["reading"]) == ("beside", True)
    assert (reading["hits"], reading["subs"], reading["dels"], reading["ins"]) == (22, 0, 0, 0)
    assert reading["rate"] == 0


def test_mixed_error_rate_and_the_code_switching_breakdown(scored):
    # "lanterns drift past the quiet harbour": 6 Latin words, "quiet" lost.
    # "我的企鹅喜欢 jazz music": 6 characters and 2 words, "music" lost. MER 2/14.
    official = scored[3]["slices"]["zh-en/ascend-official"]
    mer = rows(scored[3], "zh-en/ascend-official")["mer"]
    assert (mer["unit"], mer["hits"], mer["dels"]) == ("mixed", 12, 2)
    assert mer["rate"] == 2 / 14
    assert official["codeswitch"] == {
        "cjk_tokens": 6, "latin_tokens": 8, "other_tokens": 0,
        "cjk_errors": 0, "latin_errors": 2, "other_errors": 0,
        "switch_points": 1, "switch_tokens": 2, "switch_errors": 0, "cross_script_subs": 0,
    }  # fmt: skip
    assert official["n"]["cluster_kind"] == "conversation"
    assert "codeswitch" not in scored[3]["slices"]["en/fleurs"]


def test_a_recording_in_two_slices_is_scored_in_both_from_its_one_hypothesis(scored):
    _, run_dir, _, scores = scored
    assert list(read_hyps(run_dir / HYPS_FILE)).count(SHARED.id) == 1
    # As English words in one slice and as mixed tokens in the other: 1 of 6 either way.
    assert rows(scores, "zh-en/ascend/en")["wer"]["rate"] == 1 / 6
    english = scores["slices"]["zh-en/ascend/en"]
    assert (english["language"], english["decode_language"], english["metric"]) == (
        "en", "zh", "wer",
    )  # fmt: skip


def test_a_perfect_slice_scores_zero_with_a_zero_interval(scored):
    row = rows(scored[3], "es-es/smassive")["wer"]
    assert (row["rate"], row["low"], row["high"], row["hits"]) == (0, 0, 0, 16)
    assert rows(scored[3], "es-es/smassive/born-mexico")["wer"]["hits"] == 10


def test_every_recording_is_under_a_second_so_one_duration_bucket_holds_them(scored):
    buckets = scored[3]["slices"]["en/fleurs"]["duration_buckets"]
    assert buckets == {"0-1": {"utterances": 4, "rate": 6 / 22, "hits": 17, "subs": 0,
                               "dels": 5, "ins": 1}}  # fmt: skip


# --- What a score file holds, and what it never holds ------------------------------------


def test_the_file_names_its_run_its_versions_and_its_rules(scored):
    _, _, record, scores = scored
    assert scores["run_id"] == record.run_id
    assert scores["fingerprint"] == record.fingerprint
    assert (scores["kind"], scores["split"], scores["lang"], scores["limit"]) == (
        "scratch", "dev", "forced", None,
    )  # fmt: skip
    assert scores["versions"] == {
        "norm": "4",  # 2: number steps; 3: 两 beside a numeral; 4: Chinese parentheses by kind
        "metric": "1",
        "norm_pins": {"opencc": "1.4.2", "fugashi": "1.5.2", "unidic-lite": "1.0.8"},
    }
    assert scores["settings"] == {
        "seed": 1234,
        "resamples": 10_000,
        "confidence": 0.95,
        "low_n_clusters": 30,
        "duration_buckets_s": [1, 2, 4, 8],
    }
    entry = scores["slices"]["ja/cv"]
    assert entry["rule"] == {"parentheses": "drop", "parentheses_frozen": False,
                             "numbers": None, "numbers_frozen": False}  # fmt: skip
    assert entry["manifest_sha256"] == record.identity.slices["ja/cv"].manifest_sha256
    assert len(entry["references_sha256"]) == 64
    assert sorted(scores["slices"]) == sorted(SLICES)


def test_no_utterance_id_speaker_id_or_text_is_in_the_file(scored):
    world, run_dir, record, _ = scored
    text = scores_text(run_dir, record, slices_config=world.config, metrics_config=METRICS,
                       report=world.report, data_dir=world.data_dir,
                       manifests_dir=world.manifests_dir)  # fmt: skip
    for name in SLICES:
        for utt in world.utterances(name):
            assert utt.id not in text
            assert utt.ref_text not in text
            if utt.speaker_id is not None:
                assert utt.speaker_id not in text
    for heard in HEARD.values():
        if heard:
            assert heard not in text
    assert "es-es/smassive/born-mexico" in text  # a withheld slice's totals, never its list


def test_scoring_twice_gives_the_same_bytes_and_a_version_change_shows(scored, monkeypatch):
    world, run_dir, record, scores = scored
    options = {"slices_config": world.config, "metrics_config": METRICS, "report": world.report,
               "data_dir": world.data_dir, "manifests_dir": world.manifests_dir}  # fmt: skip
    first = scores_text(run_dir, record, **options)
    assert first == scores_text(run_dir, record, **options)
    assert json.loads(first) == json.loads(json.dumps(scores))
    assert first.endswith("\n")
    monkeypatch.setattr(scoring, "NORM_VERSION", "next")
    assert scores_text(run_dir, record, **options) != first


# --- What can't be scored ----------------------------------------------------------------


def test_a_missing_hypothesis_is_never_scored_as_silence(scored):
    world, run_dir, record, _ = scored
    hyps = read_hyps(run_dir / HYPS_FILE)
    del hyps["fleurs/en_us/a1"]
    with pytest.raises(ScoreError, match="en/fleurs: 1 of 4 recordings have no hypothesis"):
        score(world, run_dir, record, hyps=hyps)


def test_a_run_that_is_not_complete_is_refused(scored):
    world, run_dir, record, _ = scored
    running = record.model_copy(update={"status": "running", "totals": None})
    with pytest.raises(ScoreError, match="is not complete"):
        score(world, run_dir, running)


def test_a_manifest_that_changed_since_the_run_is_refused(tmp_path):
    _, run_dir, record = run_world(tmp_path / "a")
    other = make_world(tmp_path / "b", {**SLICES, "ja/cv": SLICES["ja/cv"][:1]})
    with pytest.raises(ScoreError, match="ja/cv: its manifest changed since the run"):
        score(other, run_dir, record)


def test_a_limited_run_scores_only_what_it_transcribed(tmp_path):
    world, run_dir, record = run_world(tmp_path, limit=1)
    scores = score(world, run_dir, record)
    assert scores["limit"] == {"n": 1, "seed": 1234}
    assert {entry["n"]["utterances"] for entry in scores["slices"].values()} == {1}


def test_a_limited_run_is_scored_on_the_sample_it_transcribed_whatever_the_seed_is_now(tmp_path):
    # Scoring reads the sample the run recorded: it does not draw it again with today's seed.
    world, run_dir, record = run_world(tmp_path, limit=1)
    reseeded = dataclasses.replace(world, config=world.config.model_copy(update={"seed": 4321}))

    def drawn(config):
        works = gather(config, ["*"], "dev", limit=1, report=world.report,
                       data_dir=world.data_dir, manifests_dir=world.manifests_dir)  # fmt: skip
        return {utt.id for work in works for utt in work.utterances}

    assert drawn(reseeded.config) != drawn(world.config)  # the new seed draws other recordings
    assert drawn(world.config) == set(read_hyps(run_dir / HYPS_FILE))
    scores = score(reseeded, run_dir, record)
    assert scores["limit"] == {"n": 1, "seed": 1234}  # the seed the run was drawn with
    assert {entry["n"]["utterances"] for entry in scores["slices"].values()} == {1}
    assert scores["hypotheses_sha256"] == score(world, run_dir, record)["hypotheses_sha256"]


def utterance(utt_id, source, speaker, seconds, **meta):
    return Utterance(id=utt_id, source=source, split="dev", language="es", locale="es",
                     slice="x/y", speaker_id=speaker, duration_s=seconds, ref_text="uno dos",
                     audio_path=f"audio16k/{utt_id}.flac", meta=meta)  # fmt: skip


def hyp(utt_id, text):
    return HypLine(id=utt_id, text=text, language="es", detected=None, duration_s=1.0)


def bucketed(lengths):
    """Score clips of the given lengths, as (seconds, hypothesis) pairs, and return the
    slice's duration buckets and its primary row. Every reference is `uno dos`."""
    utts = [
        utterance(f"x/{n:03d}", "x", f"s{n % 4}", seconds) for n, (seconds, _) in enumerate(lengths)
    ]
    hyps = {utt.id: hyp(utt.id, text) for utt, (_, text) in zip(utts, lengths, strict=True)}
    specs = metrics_for("es", "wer")
    scored = score_slice(utts, hyps, specs, language="es")
    summary = summarize(
        "x/y", specs, scored, metrics=METRICS, seed=1, low_n_clusters=30, language="es"
    )
    return summary["duration_buckets"], summary["rows"][0]


def test_buckets_of_ten_or_more_recordings_stand_and_an_edge_goes_up():
    # Twelve clips under 1 s, all right; eleven of exactly 1 s, each with a word lost.
    buckets, row = bucketed([(0.5, "uno dos")] * 12 + [(1.0, "uno")] * 11)
    assert buckets == {
        "0-1": {"utterances": 12, "rate": 0, "hits": 24, "subs": 0, "dels": 0, "ins": 0},
        "1-2": {"utterances": 11, "rate": 0.5, "hits": 11, "subs": 0, "dels": 11, "ins": 0},
    }
    assert row["rate"] == 11 / 46


def test_a_small_bucket_joins_its_neighbour_until_none_is_too_small():
    # 12 clips under 1 s, 11 of 1 to 2 s, 3 of 4 to 8 s and 1 of 9 s. The one of 9 s joins
    # the three: 4. Still under ten, so they join the eleven: "1+" with 15.
    clips = [(0.5, "uno dos")] * 12 + [(1.5, "uno dos")] * 11 + [(5.0, "uno")] * 3 + [(9.0, "")]
    buckets, _ = bucketed(clips)
    assert buckets == {
        "0-1": {"utterances": 12, "rate": 0, "hits": 24, "subs": 0, "dels": 0, "ins": 0},
        # 15 clips, 30 reference words; 3 words lost in the middle clips, 2 in the long one.
        "1+": {"utterances": 15, "rate": 5 / 30, "hits": 25, "subs": 0, "dels": 5, "ins": 0},
    }
    # No bucket says anything about fewer than ten recordings: the single 9 s clip, which
    # the committed durations would identify, is nowhere on its own.
    assert all(bucket["utterances"] >= 10 for bucket in buckets.values())


def test_a_small_bucket_in_the_middle_joins_the_smaller_side():
    # 20 short clips, 2 of 1 to 2 s, 10 of 2 to 4 s: the two join the ten, not the twenty.
    buckets, _ = bucketed([(0.5, "uno dos")] * 20 + [(1.5, "uno")] * 2 + [(3.0, "uno dos")] * 10)
    assert {label: bucket["utterances"] for label, bucket in buckets.items()} == {
        "0-1": 20,
        "1-4": 12,
    }
    assert buckets["1-4"]["dels"] == 2


def test_a_slice_of_fewer_than_ten_recordings_has_one_bucket_which_is_its_total():
    buckets, row = bucketed([(0.5, "uno dos"), (1.0, "uno"), (1.5, "uno tres")])
    assert buckets == {
        "0-2": {"utterances": 3, "rate": 2 / 6, "hits": 4, "subs": 1, "dels": 1, "ins": 0}
    }
    assert (row["rate"], row["hits"], row["subs"], row["dels"]) == (2 / 6, 4, 1, 1)


def test_a_withheld_slice_gets_its_totals_and_no_breakdown(scored):
    # Set beside the committed list of es-es/smassive, a breakdown of a birthplace slice
    # could show which recordings are in it.
    scores = scored[3]
    withheld = scores["slices"]["es-es/smassive/born-mexico"]
    assert "duration_buckets" not in withheld
    assert "codeswitch" not in withheld
    assert withheld["n"]["utterances"] == 2
    assert [row["name"] for row in withheld["rows"]] == [
        "wer", "wer_no_diacritics", "wer_number_step", "wer_parentheses_keep",
    ]  # fmt: skip
    assert "duration_buckets" in scores["slices"]["es-es/smassive"]
    assert "flag_rows" not in withheld  # a market's two extra rows are not a birthplace's
    assert scores["format"] == 3


def test_a_changed_decode_language_is_refused_and_the_file_states_what_the_run_did(tmp_path):
    world, run_dir, record = run_world(tmp_path)
    scores = score(world, run_dir, record)
    assert scores["slices"]["zh-en/ascend/en"]["decode_language"] == "zh"
    raw = world.config.model_dump()
    for spec in raw["slices"]:
        if spec["source"] == "ascend":
            spec["decode_language"] = "en"
    changed = type(world)(
        type(world.config).model_validate(raw), world.data_dir, world.manifests_dir,
        world.results_dir,
    )  # fmt: skip
    with pytest.raises(ScoreError, match=r"the run decoded it as 'zh' and .* now says 'en'"):
        score(changed, run_dir, record)


def test_a_slice_whose_utterances_cluster_two_ways_is_refused():
    utts = [utterance("x/a", "x", "s1", 0.5), utterance("fleurs/b", "fleurs", None, 0.5,
                                                        sentence_id="7")]  # fmt: skip
    hyps = {"x/a": hyp("x/a", "uno dos"), "fleurs/b": hyp("fleurs/b", "uno dos")}
    specs = metrics_for("es", "wer")
    scored = score_slice(utts, hyps, specs, language="es")
    with pytest.raises(ScoreError, match="don't share one kind of cluster"):
        summarize("x/y", specs, scored, metrics=METRICS, seed=1, low_n_clusters=30, language="es")


# --- Speech-MASSIVE's two flags ----------------------------------------------------------


def market(reported=10, unvalidated=4):
    """A market as docs/METRICS.md's example has it: 86 plain recordings, 10 whose
    transcript a speaker reported, and 4 with unvalidated audio. Every reference is `uno
    dos`. Six plain recordings and every reported one get one word wrong; an unvalidated
    one gets both wrong."""
    clips = [(f"x/p{n:02d}", f"p{n % 43}", "uno tres" if n < 6 else "uno dos", {})
             for n in range(86)]  # fmt: skip
    clips += [(f"x/r{n}", f"r{n}", "uno tres", {"is_transcript_reported": True})
              for n in range(reported)]  # fmt: skip
    extra = [(f"x/u{n}", f"u{n}", "cuatro tres", {}) for n in range(unvalidated)]
    spec = metrics_for("es", "wer")[0]

    def scored(items):
        utts = [utterance(utt_id, "x", speaker, 0.5, **meta) for utt_id, speaker, _, meta in items]
        hyps = {utt_id: hyp(utt_id, text) for utt_id, _, text, _ in items}
        return score_slice(utts, hyps, [spec], language="es")

    return spec, scored(clips), scored(extra)


def flagged(spec, validated, unvalidated, why_not=""):
    return flag_rows("x/y", spec, validated, unvalidated, why_not=why_not, metrics=METRICS,
                     seed=1, low_n_clusters=30, language="es")  # fmt: skip


def test_a_markets_two_flag_rows_on_a_worked_example():
    # The headline is scored on 96 recordings: 16 errors in 192 words.
    # Without the 10 reported ones: 86 recordings, 6 errors in 172 words.
    # With the 4 unvalidated ones: 100 recordings, 16 + 8 = 24 errors in 200 words.
    spec, validated, unvalidated = market()
    rows = flagged(spec, validated, unvalidated)
    without, with_ = rows["without_transcript_reported"], rows["with_unvalidated"]
    assert without["n"] == {"utterances": 86, "clusters": 43, "cluster_kind": "speaker",
                            "low_n": False}  # fmt: skip
    assert (without["row"]["subs"], without["row"]["hits"]) == (6, 166)
    assert without["row"]["rate"] == 6 / 172
    assert with_["n"] == {"utterances": 100, "clusters": 57, "cluster_kind": "speaker",
                          "low_n": False}  # fmt: skip
    assert (with_["row"]["subs"], with_["row"]["hits"]) == (24, 176)
    assert with_["row"]["rate"] == 24 / 200
    for row in (without["row"], with_["row"]):
        assert (row["name"], row["role"]) == ("wer", "primary")
        assert row["low"] <= row["rate"] <= row["high"]
    assert flagged(spec, validated, unvalidated) == rows  # the same bytes every time


def test_the_row_without_reported_transcripts_needs_ten_recordings_on_each_side():
    # Set beside the headline, the row gives the removed recordings' own counts by
    # subtraction. Nine of them are too few to show.
    spec, validated, unvalidated = market(reported=9)
    rows = flagged(spec, validated, unvalidated)
    assert rows["without_transcript_reported"] == {
        "omitted": "fewer than 10 recordings would be removed, or left"
    }
    assert rows["with_unvalidated"]["n"]["utterances"] == 99
    # And nine that would be left are too few as well.
    spec, validated, _ = market(reported=10)
    few = [item for item in validated if item.utterance.meta][:10] + validated[:9]
    assert "omitted" in flagged(spec, few, None)["without_transcript_reported"]


def test_a_market_without_unvalidated_recordings_says_so():
    spec, validated, _ = market()
    rows = flagged(spec, validated, None, why_not="the market has no unvalidated recordings")
    assert rows["with_unvalidated"] == {"omitted": "the market has no unvalidated recordings"}
    assert rows["without_transcript_reported"]["n"]["utterances"] == 86


def test_only_a_markets_own_slice_gets_flag_rows(scored):
    slices = scored[3]["slices"]
    assert [name for name, entry in slices.items() if "flag_rows" in entry] == ["es-es/smassive"]
    # Three recordings, and a config with no supplement slice for the market: both rows
    # say why they are missing.
    rows = slices["es-es/smassive"]["flag_rows"]
    assert set(rows) == {"without_transcript_reported", "with_unvalidated"}
    assert all(set(row) == {"omitted"} for row in rows.values())
    assert rows["with_unvalidated"]["omitted"] == "the market has no unvalidated recordings"


def test_an_auto_run_counts_the_languages_it_detected_and_pools_the_rare_ones():
    from asr_eval.scoring import detected_languages

    spec = metrics_for("es", "wer")[0]
    heard = ["es"] * 12 + ["pt"] * 9 + ["it"] * 2 + [None]
    utts = [utterance(f"x/{n:02d}", "x", f"s{n}", 0.5) for n in range(len(heard))]
    hyps = {
        utt.id: HypLine(id=utt.id, text="uno dos", language=None, detected=code, duration_s=1.0)
        for utt, code in zip(utts, heard, strict=True)
    }
    scored = score_slice(utts, hyps, [spec], language="es")
    # Portuguese (9) and Italian (2) are each under ten recordings: together, `other`.
    assert detected_languages(scored) == {"es": 12, "none": 1, "other": 11}
    assert detected_languages(scored[:12]) == {"es": 12}


def test_only_an_auto_run_says_what_was_detected(scored):
    assert all("detected" not in entry for entry in scored[3]["slices"].values())


# --- The test-split guard ----------------------------------------------------------------


def metrics_with(**rules):
    return MetricsConfig.model_validate({**METRICS.model_dump(), **rules})


def test_a_language_is_frozen_only_when_both_rules_are():
    half = metrics_with(parentheses={"es": "drop", "ja": "keep"}, numbers={"es": "as_written"})
    assert unfrozen(["es", "ja", "en", "es"], half) == ["en", "ja"]
    assert unfrozen(["es"], half) == []
    assert unfrozen(["es", "ja"], METRICS) == ["es", "ja"]  # nothing is frozen in METRICS


def test_dev_is_always_allowed_and_test_needs_every_language_frozen():
    half = metrics_with(parentheses={"es": "drop", "ja": "keep"}, numbers={"es": "as_written"})
    require_frozen("dev", ["es", "ja", "en"], METRICS)
    require_frozen("test", ["es"], half)
    with pytest.raises(NotFrozen, match="not frozen for en, ja"):
        require_frozen("test", ["es", "ja", "en"], half)  # one unfrozen language stops it all
    with pytest.raises(NotFrozen, match="not frozen for es"):
        require_frozen("test", ["es"], metrics_with(parentheses={"es": "drop"}))
    with pytest.raises(NotFrozen, match="not frozen for es"):
        require_frozen("test", ["es"], metrics_with(numbers={"es": "as_written"}))


def test_a_test_split_is_refused_until_its_rules_are_frozen_and_then_scored_under_them(tmp_path):
    world, run_dir, record = run_world(tmp_path, split="test")
    with pytest.raises(NotFrozen, match="not frozen for en, es, ja, zh-en"):
        score(world, run_dir, record)
    languages = ["en", "es", "ja", "zh-en"]
    frozen = metrics_with(parentheses=dict.fromkeys(languages, "drop"),
                          numbers=dict.fromkeys(languages, "as_written"))  # fmt: skip
    scores = score(world, run_dir, record, metrics=frozen)
    assert scores["split"] == "test"
    for entry in scores["slices"].values():
        assert entry["rule"] == {"parentheses": "drop", "parentheses_frozen": True,
                                 "numbers": "as_written", "numbers_frozen": True}  # fmt: skip
        # The file records the rule its rows were computed with: every headline row here
        # left numbers as written, English's too.
        assert entry["rows"][0]["numbers"] == "as_written"
    # a4 is "5" for "five". As written that is a substitution in the headline: the counts
    # of the golden case above for the row without the number step (S1 D5 I1), and the
    # row beside it now holds the counts with the step (S0 D5 I1).
    english = rows(scores, "en/fleurs")
    assert list(english) == ["wer", "wer_number_step", "wer_parentheses_keep"]
    wer, beside = english["wer"], english["wer_number_step"]
    assert (wer["hits"], wer["subs"], wer["dels"], wer["ins"]) == (16, 1, 5, 1)
    assert wer["options"] == "numbers=as_written"
    assert (beside["hits"], beside["subs"], beside["dels"], beside["ins"]) == (17, 0, 5, 1)
    assert beside["numbers"] == "normalized"


def test_a_frozen_number_rule_is_applied_and_recorded(tmp_path):
    # The rule is not only recorded in the file: it reaches the rows.
    world, run_dir, record = run_world(tmp_path)
    plain = score(world, run_dir, record)
    spanish = score(world, run_dir, record, metrics=metrics_with(numbers={"es": "normalized"}))
    entry = spanish["slices"]["es/slr/ar"]
    assert (entry["rule"]["numbers"], entry["rule"]["numbers_frozen"]) == ("normalized", True)
    assert [(row["name"], row["numbers"]) for row in entry["rows"]] == [
        ("wer", "normalized"),
        ("wer_no_diacritics", "normalized"),
        ("wer_no_number_step", "as_written"),
        ("wer_parentheses_keep", "normalized"),
    ]
    # Not frozen, the same slice has the two rows the other way round.
    assert [(row["name"], row["numbers"]) for row in plain["slices"]["es/slr/ar"]["rows"]] == [
        ("wer", "as_written"),
        ("wer_no_diacritics", "as_written"),
        ("wer_number_step", "normalized"),
        ("wer_parentheses_keep", "as_written"),
    ]
    # A language the rule does not name keeps the default, and says it is not frozen.
    assert spanish["slices"]["en/fleurs"]["rule"]["numbers_frozen"] is False
    assert spanish["slices"]["en/fleurs"]["rows"][0]["numbers"] == "normalized"
    # A rule for a language the run does not hold stops nothing, and nothing is recorded.
    scores = score(world, run_dir, record, metrics=metrics_with(numbers={"ko": "as_written"}))
    for entry in scores["slices"].values():
        assert (entry["rule"]["numbers"], entry["rule"]["numbers_frozen"]) == (None, False)


def test_a_number_rule_that_a_language_cannot_follow_stops_the_score_file(tmp_path):
    # Mixed Mandarin–English has no number step. A file that said "normalized" beside rows
    # computed as written would misstate them, so no file is written.
    world, run_dir, record = run_world(tmp_path, split="test")
    languages = ["en", "es", "ja", "zh-en"]
    numbers = {**dict.fromkeys(languages, "as_written"), "zh-en": "normalized"}
    mixed = metrics_with(parentheses=dict.fromkeys(languages, "drop"), numbers=numbers)
    with pytest.raises(ScoreError, match=r"zh-en/ascend-official: .*zh-en has no number step"):
        score(world, run_dir, record, metrics=mixed)


def test_a_frozen_parentheses_rule_is_applied_and_recorded(tmp_path):
    # The rows change with the rule, and the file says so.
    world, run_dir, record = run_world(tmp_path)
    scores = score(world, run_dir, record, metrics=metrics_with(parentheses={"ja": "keep"}))
    entry = scores["slices"]["ja/cv"]
    assert entry["rule"] == {"parentheses": "keep", "parentheses_frozen": True,
                             "numbers": None, "numbers_frozen": False}  # fmt: skip
    assert [row["name"] for row in entry["rows"]] == [
        "cer",
        "reading_cer",
        "cer_number_step",
        "reading_cer_number_step",
        "cer_parentheses_drop",
    ]
    assert scores["slices"]["en/fleurs"]["rule"]["parentheses_frozen"] is False


def test_the_hypotheses_digest_follows_the_text(tmp_path):
    _, first_dir, first = run_world(tmp_path / "a")
    world, same_dir, same = run_world(tmp_path / "b")
    other_world, other_dir, other = run_world(
        tmp_path / "c", heard={**HEARD, "openslr/arm_2_01": "mi abuela colecciona relojes"}
    )
    digest = score(world, same_dir, same)["hypotheses_sha256"]
    assert digest == score(world, first_dir, first)["hypotheses_sha256"]  # the same texts
    assert digest != score(other_world, other_dir, other)["hypotheses_sha256"]  # one word less


def test_low_n_is_fewer_clusters_than_the_limit_not_as_many():
    utts = [utterance("x/a", "x", "s1", 0.5), utterance("x/b", "x", "s2", 0.5)]
    hyps = {"x/a": hyp("x/a", "uno dos"), "x/b": hyp("x/b", "uno dos")}
    specs = metrics_for("es", "wer")
    scored = score_slice(utts, hyps, specs, language="es")

    def low_n(limit):
        summary = summarize(
            "x/y", specs, scored, metrics=METRICS, seed=1, low_n_clusters=limit, language="es"
        )
        return summary["n"]["low_n"]

    assert (low_n(2), low_n(3)) == (False, True)  # two clusters


def test_a_run_that_is_kept_never_writes_a_file_that_gives_a_withheld_slice_away(tmp_path):
    # The fixture's birthplace slice is two of its parent's three recordings: its totals
    # alone would show which two. A scratch run may score it (it is never committed); a run
    # that is kept refuses to.
    from asr_eval.runs import RunRecord, fingerprint

    world, run_dir, record = run_world(tmp_path)
    assert "es-es/smassive/born-mexico" in score(world, run_dir, record)["slices"]  # scratch
    identity = record.identity.model_copy(update={"kind": "full"})
    kept = RunRecord.model_validate(
        {**record.model_dump(), "identity": identity, "kind": "full",
         "fingerprint": fingerprint(identity)}
    )  # fmt: skip
    with pytest.raises(ScoreError, match="would let a withheld slice's recordings be worked out"):
        score(world, run_dir, kept)
