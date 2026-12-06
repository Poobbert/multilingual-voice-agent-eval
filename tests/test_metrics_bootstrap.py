"""The cluster bootstrap. Cases are chosen so that the right answer is known without
running anything: one cluster, clusters with equal rates, two clusters at 0 and 1."""

import numpy as np
import pytest

from asr_eval.config import load_metrics_config, load_slices_config
from asr_eval.data.ascend import AscendAdapter
from asr_eval.data.fleurs import FleursAdapter
from asr_eval.data.manifest import Utterance
from asr_eval.metrics import bootstrap
from asr_eval.metrics.bootstrap import (
    SYNTHETIC_SCOPE,
    Clustering,
    bootstrap_ci,
    cluster_of,
    cluster_sums,
    paired_bootstrap,
    seed_for,
)

SPEAKER = Clustering("speaker")


def ci(clusters, **changes):
    settings = {
        "clustering": SPEAKER,
        "seed": 1234,
        "namespace": "test/slice",
        "resamples": 2000,
        "confidence": 0.95,
        "low_n_clusters": 30,
    }
    return bootstrap_ci(clusters, **{**settings, **changes})


def paired(clusters, **changes):
    settings = {
        "clustering": SPEAKER,
        "seed": 1234,
        "namespace": "test/slice",
        "resamples": 2000,
        "confidence": 0.95,
        "low_n_clusters": 30,
    }
    return paired_bootstrap(clusters, **{**settings, **changes})


def many(n: int, seed: int = 0) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    return {
        f"spk{i:03d}": (float(rng.integers(0, 6)), float(rng.integers(8, 40))) for i in range(n)
    }


# --- one run ---------------------------------------------------------------------------------


def test_the_point_estimate_is_corpus_level():
    """3 errors in 10 tokens and 1 in 30: 4 / 40 = 0.1, not the mean of 0.3 and 0.033."""
    assert ci({"a": (3, 10), "b": (1, 30)}).point == pytest.approx(0.1)


def test_one_cluster_has_no_spread():
    result = ci({"only": (3, 12)})
    assert (result.point, result.low, result.high) == (0.25, 0.25, 0.25)
    assert result.n_clusters == 1


def test_clusters_with_the_same_rate_have_no_spread():
    result = ci({"a": (1, 4), "b": (2, 8), "c": (5, 20)})
    assert (result.point, result.low, result.high) == (0.25, 0.25, 0.25)


def test_two_clusters_at_zero_and_one():
    """A resample is aa, ab, ba or bb: rates 0, 0.5, 0.5 and 1, each draw one in four.
    So 25% of resamples are 0 and 25% are 1: the 95% interval is [0, 1], and the middle
    40% of the resamples are all 0.5."""
    clusters = {"a": (0, 10), "b": (10, 10)}
    wide = ci(clusters)
    assert (wide.point, wide.low, wide.high) == (0.5, 0.0, 1.0)
    narrow = ci(clusters, confidence=0.4)
    assert (narrow.low, narrow.high) == (0.5, 0.5)


def test_the_interval_contains_the_point_and_narrows_with_more_clusters():
    few, lots = ci(many(20)), ci(many(500))
    for result in (few, lots):
        assert result.low < result.point < result.high
    assert (lots.high - lots.low) < (few.high - few.low)


def test_same_inputs_same_interval():
    clusters = many(40)
    assert ci(clusters) == ci(clusters)


def test_input_order_does_not_matter():
    clusters = many(40)
    backwards = dict(reversed(list(clusters.items())))
    assert list(backwards) != list(clusters)
    assert ci(backwards) == ci(clusters)


def test_namespace_and_seed_change_the_draws():
    clusters = many(40)
    base = ci(clusters)
    other_slice = ci(clusters, namespace="another/slice")
    other_seed = ci(clusters, seed=99)
    assert base.point == other_slice.point == other_seed.point
    assert (base.low, base.high) != (other_slice.low, other_slice.high)
    assert (base.low, base.high) != (other_seed.low, other_seed.high)


def test_block_size_does_not_change_the_result(monkeypatch):
    """Draws are made in blocks to bound memory; the stream is consumed in the same order."""
    clusters = many(40)
    whole = ci(clusters, resamples=1000)
    monkeypatch.setattr(bootstrap, "_BLOCK", 40 * 7)  # seven resamples per block
    assert ci(clusters, resamples=1000) == whole


def test_seed_is_a_hash_of_seed_and_namespace():
    assert seed_for(1234, "a") == seed_for(1234, "a")
    assert seed_for(1234, "a") != seed_for(1234, "b")
    assert seed_for(1234, "a") != seed_for(1235, "a")
    assert 0 <= seed_for(1234, "a") < 2**128


def test_the_draws_are_pinned():
    """Not a hand-computed value: a tripwire. If numpy's raw stream, the seeding or the
    index rule ever changed, every interval in docs/REPORT.md would move with no visible
    cause. A change here needs a METRIC_VERSION bump."""
    result = ci({f"s{i}": (float(i % 4), 10.0) for i in range(12)}, resamples=1000)
    assert result.point == pytest.approx(0.15)
    assert (result.low, result.high) == pytest.approx((10 / 120, 25 / 120), abs=1e-12)


def test_low_n_is_under_thirty_clusters():
    assert ci(many(29)).low_n is True
    assert ci(many(30)).low_n is False
    assert ci(many(29), low_n_clusters=10).low_n is False


def test_the_repo_config_asks_for_ten_thousand_resamples():
    config = load_metrics_config()
    result = ci(
        many(40), resamples=config.bootstrap.resamples, confidence=config.bootstrap.confidence
    )
    assert result.resamples == 10_000
    assert result.confidence == 0.95
    assert load_slices_config().rules.low_n_clusters == 30


def test_resamples_without_reference_tokens_are_left_out():
    """Cluster a has no reference tokens. One resample in four draws only a, and has
    nothing to divide by: it is dropped, and the count says so."""
    result = ci({"a": (1, 0), "b": (0, 5)}, resamples=4000)
    assert result.point == pytest.approx(0.2)
    assert 0.70 < result.resamples / 4000 < 0.80
    assert result.low == 0.0


def test_nothing_to_divide_by_gives_no_interval():
    assert ci({}).point is None and ci({}).low is None and ci({}).n_clusters == 0
    nothing = ci({"a": (2, 0), "b": (1, 0)})
    assert (nothing.point, nothing.low, nothing.high, nothing.resamples) == (None, None, None, 0)


def test_excludes_zero():
    assert ci({"a": (1, 4), "b": (2, 8)}).excludes_zero  # [0.25, 0.25]
    assert not ci({"a": (0, 10), "b": (10, 10)}).excludes_zero  # [0, 1] touches 0
    assert not ci({}).excludes_zero


# --- two runs on the same utterances ---------------------------------------------------------


def test_identical_runs_have_no_difference():
    clusters = {key: (n, d, n, d) for key, (n, d) in many(40).items()}
    result = paired(clusters)
    assert result.baseline == result.candidate
    assert (result.delta.point, result.delta.low, result.delta.high) == (0.0, 0.0, 0.0)
    assert (result.relative.point, result.relative.low, result.relative.high) == (0.0, 0.0, 0.0)
    assert not result.delta.excludes_zero


def test_a_candidate_with_half_the_errors_everywhere():
    """Every cluster's errors are halved, so every resample's relative change is exactly
    -0.5, whatever it draws. The absolute change varies with the draw, and is negative."""
    clusters = {key: (n, d, n / 2, d) for key, (n, d) in many(40).items() if n > 0}
    result = paired(clusters)
    assert result.candidate == pytest.approx(result.baseline / 2)
    assert result.relative.point == pytest.approx(-0.5)
    assert result.relative.low == pytest.approx(-0.5)
    assert result.relative.high == pytest.approx(-0.5)
    assert result.delta.high < 0 and result.delta.excludes_zero


def test_paired_point_estimates_are_corpus_level():
    result = paired({"a": (3, 10, 2, 10), "b": (1, 30, 2, 30)})
    assert result.baseline == pytest.approx(4 / 40)
    assert result.candidate == pytest.approx(4 / 40)
    assert result.delta.point == pytest.approx(0.0)


def test_pairing_is_tighter_than_two_separate_intervals():
    """Clusters differ a lot from each other and the candidate differs a little from the
    baseline within each. Drawing the same clusters for both runs cancels the first."""
    base = many(60, seed=3)
    clusters = {key: (n, d, n + 0.2, d) for key, (n, d) in base.items()}
    result = paired(clusters)
    separate = ci(base)
    assert result.delta.low > 0
    assert (result.delta.high - result.delta.low) < (separate.high - separate.low) / 5


def test_relative_change_is_undefined_from_a_zero_baseline():
    result = paired({"a": (0, 5, 1, 5), "b": (0, 5, 0, 5)})
    assert result.baseline == 0.0
    assert result.delta.point == pytest.approx(0.1)
    assert (result.relative.point, result.relative.low, result.relative.high) == (None, None, None)


def test_paired_with_no_clusters():
    result = paired({})
    assert result.baseline is None and result.delta.point is None


# --- what a cluster is -----------------------------------------------------------------------


def utterance(source: str, speaker: str | None, **meta) -> Utterance:
    return Utterance(
        id=f"{source}/x",
        source=source,
        split="test",
        language="en",
        locale="en",
        slice="x/y",
        speaker_id=speaker,
        duration_s=1.0,
        ref_text="hello",
        audio_path="audio16k/x.flac",
        meta=meta,
    )


def test_the_speaker_is_the_cluster_by_default():
    for source in ("openslr", "common_voice", "speech_massive", "slurp"):
        assert cluster_of(utterance(source, "spk7", massive_id="12")) == ("spk7", SPEAKER)


def test_fleurs_resamples_sentences():
    key, clustering = cluster_of(utterance("fleurs", None, sentence_id="1687"))
    assert (key, clustering) == ("1687", Clustering("sentence"))
    assert clustering.scope is None
    # the adapter and the bootstrap agree on where the sentence ID lives
    assert FleursAdapter.sentence_key == "sentence_id"
    assert FleursAdapter.has_speakers is False


def test_ascend_resamples_conversations_not_speakers():
    """The two sides of a conversation share a session and a topic."""
    one = utterance("ascend", "spkA", unit="spkA+spkB", conversation="conversation_03")
    other = utterance("ascend", "spkB", unit="spkA+spkB", conversation="conversation_03")
    assert cluster_of(one) == cluster_of(other) == ("spkA+spkB", Clustering("conversation"))
    assert "conversation" in AscendAdapter.disjoint_keys


def test_synthetic_speech_resamples_requests_and_says_what_that_leaves_out():
    """A market has a handful of voices, so the interval covers
    request sampling only, with the voices held fixed, and carries that label."""
    voices = ["voice-a", "voice-b", "voice-c", "voice-d"]
    recordings = [
        utterance("synth", voice, synthetic=True, massive_id="412", voice=voice) for voice in voices
    ]
    # request 412 spoken by four voices is one cluster: a resample takes all four recordings
    assert {cluster_of(recording) for recording in recordings} == {
        ("412", Clustering("request", synthetic=True))
    }
    clustering = cluster_of(recordings[0])[1]
    sums = cluster_sums((cluster_of(r)[0], 1, 4) for r in recordings)
    assert sums == {"412": (4.0, 16.0)}
    assert clustering.scope == SYNTHETIC_SCOPE == "request sampling only, voices held fixed"
    assert SPEAKER.scope is None
    with pytest.raises(ValueError, match="massive_id"):
        cluster_of(utterance("synth", "voice-a", synthetic=True))


def test_the_scope_label_travels_with_the_interval():
    result = ci({"412": (1, 4), "413": (0, 4)}, clustering=Clustering("request", synthetic=True))
    assert result.clustering.scope == SYNTHETIC_SCOPE


def test_no_speaker_and_no_rule_is_an_error():
    with pytest.raises(ValueError, match="no speaker ID"):
        cluster_of(utterance("openslr", None))


def test_cluster_sums_keep_a_clusters_utterances_together():
    """docs/METRICS.md's FLEURS example: sentence A has three recordings and B has one."""
    sums = cluster_sums([("A", 1, 10), ("B", 0, 12), ("A", 2, 10), ("A", 0, 10)])
    assert sums == {"A": (3.0, 30.0), "B": (0.0, 12.0)}
    assert cluster_sums([]) == {}
