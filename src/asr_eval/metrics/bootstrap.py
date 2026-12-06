"""Confidence intervals from a cluster bootstrap (docs/METRICS.md).

A rate here is a ratio of sums: errors over reference tokens, or successes over requests.
Utterances are not independent: one speaker's clips share a voice, a microphone and an
accent. So the bootstrap resamples whole clusters, and a drawn cluster brings all of its
utterances along.

**What a cluster is** (`cluster_of`):

- the speaker, for most sources;
- the sentence for FLEURS, which has no speaker IDs;
- the conversation for ASCEND, whose two speakers share a session and a topic;
- the request for synthetic speech. A market has only a few voices, so a synthetic
  interval covers request sampling only, with the voices held fixed, and says so
  (`Clustering.scope`).

**How it is computed.** Each cluster is reduced to two sums first, so a resample is a
draw of cluster indices and two additions, and 10,000 resamples stay fast. The interval is
the percentile interval of the resampled rates. A paired comparison uses the same draws
for both runs.

**Reproducibility.** The draws come from numpy's raw PCG64 stream, which numpy guarantees
not to change between versions, seeded from `sha256("<seed>/bootstrap/<namespace>")`. The
namespace is the slice's name, so a slice's interval does not depend on which other
slices are scored. Clusters are sorted by key first, so input order does not matter.
"""

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np

from asr_eval.data.manifest import Utterance

ClusterKind = Literal["speaker", "sentence", "conversation", "request"]

# What a synthetic interval covers, stated wherever one is shown.
SYNTHETIC_SCOPE = "request sampling only, voices held fixed"

# Sources whose cluster is not the speaker: the manifest's meta key and what it names.
_CLUSTER_META: dict[str, tuple[str, ClusterKind]] = {
    "fleurs": ("sentence_id", "sentence"),
    # The connected group of speakers; in dev and test it is one two-person conversation.
    "ascend": ("unit", "conversation"),
}
# The meta key of the request an assistant utterance speaks (Speech-MASSIVE, SLURP, and
# the synthetic sets).
REQUEST_KEY = "massive_id"

# Draws are made in blocks of about this many indices, to bound memory. The block size
# does not change the result: the stream is consumed in the same order either way.
_BLOCK = 2_000_000


@dataclass(frozen=True)
class Clustering:
    """What the bootstrap resamples for a set of utterances."""

    kind: ClusterKind
    synthetic: bool = False

    @property
    def scope(self) -> str | None:
        """What the interval leaves out, to be stated beside it. Synthetic speech
        resamples requests, so the interval says nothing about voice-to-voice variation."""
        return SYNTHETIC_SCOPE if self.synthetic else None


def cluster_of(utterance: Utterance) -> tuple[str, Clustering]:
    """An utterance's cluster key and what kind of cluster it is."""
    if utterance.meta.get("synthetic"):
        request = utterance.meta.get(REQUEST_KEY)
        if request is None:
            raise ValueError(f"{utterance.id}: synthetic speech needs meta[{REQUEST_KEY!r}]")
        return str(request), Clustering("request", synthetic=True)
    if utterance.source in _CLUSTER_META:
        key, kind = _CLUSTER_META[utterance.source]
        return str(utterance.meta[key]), Clustering(kind)
    if utterance.speaker_id is None:
        raise ValueError(f"{utterance.id}: no speaker ID and no cluster rule for its source")
    return utterance.speaker_id, Clustering("speaker")


def cluster_sums(items: Iterable[tuple[str, float, float]]) -> dict[str, tuple[float, float]]:
    """Per-cluster sums from (cluster key, numerator, denominator) per utterance: for an
    error rate, the utterance's errors and its reference tokens."""
    sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for key, numerator, denominator in items:
        sums[key][0] += numerator
        sums[key][1] += denominator
    return {key: (pair[0], pair[1]) for key, pair in sums.items()}


@dataclass(frozen=True)
class Interval:
    """A rate or a change in one, with its bootstrap interval."""

    point: float | None  # from the data itself, not the mean of the resamples
    low: float | None
    high: float | None
    n_clusters: int
    clustering: Clustering
    # The low-n flag: under `low_n_clusters` clusters the interval is too narrow to carry a
    # PASS, a FAIL or a headline claim.
    low_n: bool
    confidence: float
    resamples: int  # the resamples the interval rests on (those with a defined rate)

    @property
    def excludes_zero(self) -> bool:
        if self.low is None or self.high is None:
            return False
        return self.low > 0 or self.high < 0


@dataclass(frozen=True)
class Paired:
    """A candidate run against a baseline on the same utterances."""

    baseline: float | None
    candidate: float | None
    delta: Interval  # candidate - baseline
    relative: Interval  # (candidate - baseline) / baseline; undefined when the baseline is 0


def seed_for(seed: int, namespace: str) -> int:
    digest = hashlib.sha256(f"{seed}/bootstrap/{namespace}".encode()).digest()
    return int.from_bytes(digest[:16], "big")


def _draws(seed: int, namespace: str, n_clusters: int, resamples: int) -> Iterable[np.ndarray]:
    """Blocks of resampled cluster indices, each of shape (rows, n_clusters)."""
    stream = np.random.PCG64(seed_for(seed, namespace))
    rows_per_block = max(1, _BLOCK // n_clusters)
    done = 0
    while done < resamples:
        rows = min(rows_per_block, resamples - done)
        raw = stream.random_raw(rows * n_clusters)
        # A 64-bit draw modulo the number of clusters: the bias is under n / 2**64.
        yield (raw % np.uint64(n_clusters)).astype(np.int64).reshape(rows, n_clusters)
        done += rows


def _resampled_sums(
    columns: np.ndarray, *, seed: int, namespace: str, resamples: int
) -> np.ndarray:
    """For each resample, the sum of every column over the drawn clusters.

    `columns` has one row per cluster; the result has one row per resample.
    """
    blocks = [
        columns[index].sum(axis=1) for index in _draws(seed, namespace, columns.shape[0], resamples)
    ]
    return np.concatenate(blocks)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise numerator / denominator, NaN where the denominator is 0."""
    out = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


def _interval(
    point: float | None,
    stats: np.ndarray,
    *,
    n_clusters: int,
    clustering: Clustering,
    confidence: float,
    low_n_clusters: int,
) -> Interval:
    defined = stats[~np.isnan(stats)]
    low = high = None
    if point is not None and defined.size:
        tail = (1 - confidence) / 2
        low, high = (float(q) for q in np.quantile(defined, [tail, 1 - tail]))
    return Interval(
        point=point,
        low=low,
        high=high,
        n_clusters=n_clusters,
        clustering=clustering,
        low_n=n_clusters < low_n_clusters,
        confidence=confidence,
        resamples=int(defined.size),
    )


def _point(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def bootstrap_ci(
    clusters: Mapping[str, tuple[float, float]],
    *,
    clustering: Clustering,
    seed: int,
    namespace: str,
    resamples: int,
    confidence: float,
    low_n_clusters: int,
) -> Interval:
    """A corpus-level rate and its interval, from per-cluster (numerator, denominator) sums."""
    keys = sorted(clusters)
    interval = partial(
        _interval,
        n_clusters=len(keys),
        clustering=clustering,
        confidence=confidence,
        low_n_clusters=low_n_clusters,
    )
    if not keys:
        return interval(None, np.empty(0))
    columns = np.array([clusters[key] for key in keys], dtype=np.float64)
    point = _point(float(columns[:, 0].sum()), float(columns[:, 1].sum()))
    sums = _resampled_sums(columns, seed=seed, namespace=namespace, resamples=resamples)
    return interval(point, _ratio(sums[:, 0], sums[:, 1]))


def paired_bootstrap(
    clusters: Mapping[str, tuple[float, float, float, float]],
    *,
    clustering: Clustering,
    seed: int,
    namespace: str,
    resamples: int,
    confidence: float,
    low_n_clusters: int,
) -> Paired:
    """A candidate against a baseline, from per-cluster sums
    (baseline numerator, baseline denominator, candidate numerator, candidate denominator).

    Both runs must cover the same utterances; the caller checks that. Every resample draws
    the clusters once and uses them for both runs, so what the two runs share cancels.
    """
    keys = sorted(clusters)
    interval = partial(
        _interval,
        n_clusters=len(keys),
        clustering=clustering,
        confidence=confidence,
        low_n_clusters=low_n_clusters,
    )
    if not keys:
        empty = interval(None, np.empty(0))
        return Paired(None, None, empty, empty)
    columns = np.array([clusters[key] for key in keys], dtype=np.float64)
    totals = columns.sum(axis=0)
    baseline = _point(float(totals[0]), float(totals[1]))
    candidate = _point(float(totals[2]), float(totals[3]))
    sums = _resampled_sums(columns, seed=seed, namespace=namespace, resamples=resamples)
    base = _ratio(sums[:, 0], sums[:, 1])
    cand = _ratio(sums[:, 2], sums[:, 3])
    delta = None if baseline is None or candidate is None else candidate - baseline
    relative = None if delta is None or not baseline else delta / baseline
    return Paired(
        baseline=baseline,
        candidate=candidate,
        delta=interval(delta, cand - base),
        relative=interval(relative, _ratio(cand - base, base)),
    )
