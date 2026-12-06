"""Scoring a run's stored hypotheses: transcribe once, score many times.

`score_run` reads nothing but the run's `run.json` and `hyps.jsonl` and the local
manifests, and it writes no timestamp: scoring the same hypotheses again gives the same
bytes. The score file holds totals per slice. It never holds an utterance ID, a speaker ID
or any text, and no figure that rests on fewer than `MIN_BUCKET_UTTERANCES` recordings
unless it is the slice's own total. A withheld slice gets its totals and nothing finer: a
breakdown of it, set beside the committed list of the slice it is cut from, could show which
recordings are in it.

A test split is scored only once the normalization rules of every language in it are frozen
(docs/METRICS.md): `require_frozen` is the guard, and `asr-eval run` and `asr-eval import-hyps`
apply it before they store anything. A rule that is frozen and that scoring can't apply
stops the score file (`metrics_for`): the file records only rules its rows were computed
with.
"""

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from asr_eval.config import (
    MetricsConfig,
    NumberHandling,
    Parentheses,
    SlicesConfig,
    SliceSpec,
    SpeechMassiveSlice,
)
from asr_eval.data.build import report_split
from asr_eval.data.manifest import Split, Utterance, dump_json
from asr_eval.metrics import METRIC_VERSION
from asr_eval.metrics.bootstrap import Clustering, bootstrap_ci, cluster_of, cluster_sums
from asr_eval.metrics.codeswitch import SwitchCounts, breakdown
from asr_eval.metrics.rates import (
    DigitMismatches,
    MetricSpec,
    RuleNotApplied,
    UtteranceScore,
    aggregate,
    aggregate_by,
    bucket_labels,
    digit_mismatches,
    duration_bucket,
    metrics_for,
    score_utterance,
)
from asr_eval.normalize import NORM_PINS, NORM_VERSION, numbers_applied
from asr_eval.runner import SliceWork, gather
from asr_eval.runs import HYPS_FILE, SCORES_FILE, HypLine, RunRecord, read_hyps

# 2: duration buckets are merged up to a minimum size; none for a withheld slice.
# 3: each row says what it did with numbers; a Speech-MASSIVE market has its two flag rows;
#    an auto-language run has the languages that were detected, per slice.
SCORES_FORMAT = 3
# The fewest recordings a duration bucket may rest on. A smaller one is merged with its
# neighbour: with the committed durations of a slice, a bucket of one recording would be
# that recording's own error counts and reference length.
MIN_BUCKET_UTTERANCES = 10
# Speech-MASSIVE's flag for a recording whose speaker found the text itself wrong.
REPORTED_KEY = "is_transcript_reported"


# What a score file may say about a withheld slice: its totals, and nothing that splits it.
WITHHELD_KEYS = frozenset(
    {
        "language", "decode_language", "metric", "role", "manifest_sha256", "references_sha256",
        "rule", "n", "empty_hypotheses", "empty_references", "rows",
    }
)  # fmt: skip
# A withheld slice's totals have to fit at least this many groups of its parent slice's
# recordings (`fitting_groups_log10`), as a power of ten: a million.
MIN_FITTING_GROUPS_LOG10 = 6.0
MAX_TOKENS_PER_CLIP = 500  # more than any 30 s clip's reference holds, in words or characters


class NotFrozen(RuntimeError):
    """A test split was asked for while a language's normalization rules are not frozen."""


class ScoreError(RuntimeError):
    """A run can't be scored as it stands."""


def unfrozen(languages: Iterable[str], metrics: MetricsConfig) -> list[str]:
    """The languages with no frozen parentheses rule or no frozen number rule."""
    return sorted(
        language
        for language in set(languages)
        if language not in metrics.parentheses or language not in metrics.numbers
    )


def require_frozen(split: Split, languages: Iterable[str], metrics: MetricsConfig) -> None:
    """Refuse a test split while any of its languages has a rule that is not frozen.

    All or nothing: one such language stops the whole command, so a test run is never
    scored in part.
    """
    if split != "test":
        return
    missing = unfrozen(languages, metrics)
    if missing:
        raise NotFrozen(
            f"the parentheses rule or the number rule is not frozen for {', '.join(missing)}:"
            " a test split is transcribed and scored only once both are in"
            " configs/metrics.yaml, from what a person heard or read on dev (docs/METRICS.md)"
        )


# --- Withheld slices --------------------------------------------------------------------


def parent_of(spec: SliceSpec, config: SlicesConfig) -> SliceSpec:
    """The committed slice a withheld slice is cut from: for a birthplace slice of
    Speech-MASSIVE, the validated recordings of its market."""
    if isinstance(spec, SpeechMassiveSlice) and spec.born is not None:
        for other in config.slices:
            if isinstance(other, SpeechMassiveSlice) and (
                other.market,
                other.recordings,
                other.born,
            ) == (spec.market, "validated", None):
                return other
    raise ScoreError(f"{spec.name} is withheld, and no rule says which slice it is cut from")


def fitting_groups_log10(group: int, parent: int, parent_seconds: float) -> float:
    """How many groups of `group` recordings, out of a parent slice's `parent`, fit what a
    file says about a withheld slice, as a power of ten. An estimate with a wide margin, not
    a strict lower bound: see what it leaves out, below.

    The parent's list is committed, with each recording's duration, and its reference texts
    may be public too (MASSIVE's are). So a figure about the withheld slice is an equation in
    who belongs to it. There are C(parent, group) candidate groups. What the file gives can
    tell them apart no finer than a total of seconds to the millisecond and a total of
    reference tokens to the unit. Dividing the first by the second leaves the number of
    groups that fit. When that is small, membership can be worked out, which is the thing
    withheld. It is small for a small group, for a group that is nearly the whole parent,
    and for any breakdown into cells of a few recordings.

    What it leaves out: a withheld slice's entry gives one total of reference tokens per
    row, and the rows are normalized differently, so each further row is another equation
    (two such totals usually differ by a handful of tokens), and so is its count of empty
    references. One total is counted here. The threshold of a million groups is there to
    leave room for that: a slice that only just passes it should be looked at by hand.
    """
    if not 0 < group < parent:
        return -math.inf  # nobody, or everybody: no doubt is left about any recording
    ways = math.lgamma(parent + 1) - math.lgamma(group + 1) - math.lgamma(parent - group + 1)
    outcomes = math.log(max(parent_seconds * 1000, 1.0)) + math.log(parent * MAX_TOKENS_PER_CLIP)
    return (ways - outcomes) / math.log(10)


def withheld_problems(
    scores: Mapping[str, object], config: SlicesConfig, report: Mapping[str, object]
) -> list[str]:
    """Why a score file says too much about a withheld slice; empty when it doesn't.

    A withheld slice may show its totals only, and those totals have to fit at least a
    million groups of its parent's recordings. The parent's size comes from the file when
    the parent is in it, and from the build report otherwise.
    """
    slices: Mapping[str, Mapping[str, object]] = scores["slices"]  # type: ignore[assignment]
    problems = []
    for spec in config.slices:
        if not spec.withheld or spec.name not in slices:
            continue
        entry = slices[spec.name]
        extra = sorted(set(entry) - WITHHELD_KEYS)
        if extra:
            problems.append(f"{spec.name}: holds {extra} beyond its totals")
        parent = parent_of(spec, config).name
        if parent in slices:
            whole: Mapping[str, object] = slices[parent]["n"]  # type: ignore[assignment]
        else:
            whole = report_split(report, parent, str(scores["split"]))
        if "utterances" not in whole:
            problems.append(f"{spec.name}: nothing says how large {parent} is, to judge it by")
            continue
        own: Mapping[str, object] = entry["n"]  # type: ignore[assignment]
        fit = fitting_groups_log10(
            int(own["utterances"]),  # type: ignore[call-overload]
            int(whole["utterances"]),  # type: ignore[call-overload]
            float(whole["seconds"]),  # type: ignore[arg-type]
        )
        if fit < MIN_FITTING_GROUPS_LOG10:
            problems.append(
                f"{spec.name}: its totals rest on {own['utterances']} of {parent}'s"
                f" {whole['utterances']} recordings, too few or too many to hide which they are"
            )
    return problems


# --- One slice --------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoredUtterance:
    utterance: Utterance
    hyp: HypLine
    scores: Mapping[str, UtteranceScore]  # by the metric row's name


def score_slice(
    utterances: Sequence[Utterance],
    hyps: Mapping[str, HypLine],
    specs: Sequence[MetricSpec],
    *,
    language: str,
) -> list[ScoredUtterance]:
    """Every utterance of a slice scored on every metric row.

    A recording with no hypothesis raises. It is never scored as if the model had written
    nothing: an empty hypothesis is a result, a missing one is an unfinished run.
    """
    missing = [utt.id for utt in utterances if utt.id not in hyps]
    if missing:
        raise ScoreError(
            f"{len(missing)} of {len(utterances)} recordings have no hypothesis; resume the run"
        )
    return [
        ScoredUtterance(
            utt,
            hyps[utt.id],
            {
                spec.name: score_utterance(utt.ref_text, hyps[utt.id].text, language, spec)
                for spec in specs
            },
        )
        for utt in utterances
    ]


def clustering_of(name: str, scored: Sequence[ScoredUtterance]) -> tuple[list[str], Clustering]:
    keys, kinds = [], set()
    for item in scored:
        key, clustering = cluster_of(item.utterance)
        keys.append(key)
        kinds.add(clustering)
    if len(kinds) != 1:
        raise ScoreError(f"{name}: its utterances don't share one kind of cluster: {kinds}")
    return keys, kinds.pop()


def _counts(counts: object) -> dict[str, int]:
    return {name: getattr(counts, name) for name in ("hits", "subs", "dels", "ins")}


def duration_buckets(
    scored: Sequence[ScoredUtterance], primary: Sequence[UtteranceScore], edges: Sequence[float]
) -> dict[str, dict[str, object]]:
    """The primary row by the recording's length, in buckets of at least
    `MIN_BUCKET_UTTERANCES` recordings.

    A bucket with fewer is merged with the neighbour that has fewer recordings, again and
    again until none is too small or one bucket is left, which is then the slice's own
    total. Leaving a small bucket out would not hide it: it is the total less the others.
    A merged bucket is named by its range: `4+` for `4-8` and `8+` together.
    """
    bounds = [0.0, *edges]
    upper: list[float | None] = [*edges, None]
    by_label = aggregate_by(
        (duration_bucket(item.utterance.duration_s, edges), score.counts)
        for item, score in zip(scored, primary, strict=True)
    )
    cells = [
        (low, high, by_label[label].utterances, by_label[label].counts)
        for label, low, high in zip(bucket_labels(edges), bounds, upper, strict=True)
        if label in by_label
    ]
    while len(cells) > 1 and min(cell[2] for cell in cells) < MIN_BUCKET_UTTERANCES:
        # The smallest bucket, the later one on a tie, joins its smaller neighbour.
        index = min(range(len(cells)), key=lambda i: (cells[i][2], -i))
        near = [i for i in (index - 1, index + 1) if 0 <= i < len(cells)]
        other = min(near, key=lambda i: (cells[i][2], -i))
        first, second = sorted((index, other))
        merged = (
            cells[first][0],
            cells[second][1],
            cells[first][2] + cells[second][2],
            cells[first][3] + cells[second][3],
        )
        cells[first : second + 1] = [merged]
    return {
        (f"{low:g}+" if high is None else f"{low:g}-{high:g}"): {
            "utterances": utterances,
            "rate": counts.errors / counts.ref_len if counts.ref_len else None,
            **_counts(counts),
        }
        for low, high, utterances, counts in cells
    }


def _row(
    spec: MetricSpec,
    scored: Sequence[ScoredUtterance],
    keys: Sequence[str],
    clustering: Clustering,
    *,
    namespace: str,
    metrics: MetricsConfig,
    seed: int,
    low_n_clusters: int,
    language: str,
) -> dict[str, object]:
    """One metric row over a set of scored utterances: the rate, its interval, the counts."""
    each = [item.scores[spec.name] for item in scored]
    rates = aggregate(score.counts for score in each)
    interval = bootstrap_ci(
        cluster_sums(
            (key, score.counts.errors, score.counts.ref_len)
            for key, score in zip(keys, each, strict=True)
        ),
        clustering=clustering,
        seed=seed,
        namespace=namespace,
        resamples=metrics.bootstrap.resamples,
        confidence=metrics.bootstrap.confidence,
        low_n_clusters=low_n_clusters,
    )
    digits = sum((digit_mismatches(score) for score in each), DigitMismatches())
    return {
        "name": spec.name,
        "role": spec.role,
        "unit": spec.unit,
        "options": spec.options.label(),
        # What the row did with numbers, whatever the rule: a comparison across
        # languages reads each language's as-written row (docs/METRICS.md).
        "numbers": numbers_applied(language, spec.options),
        "reading": spec.reading,
        "rate": rates.error_rate,
        "low": interval.low,
        "high": interval.high,
        "confidence": interval.confidence,
        "resamples": interval.resamples,
        **_counts(rates.counts),
        "utterances_with_errors": rates.utterances_with_errors,
        "utterance_error_share": rates.utterance_error_share,
        "insertion_rate": rates.insertion_rate,
        "length_ratio": rates.length_ratio,
        "digit_regions": digits.regions,
        "digit_errors": digits.errors,
    }


def summarize(
    name: str,
    specs: Sequence[MetricSpec],
    scored: Sequence[ScoredUtterance],
    *,
    metrics: MetricsConfig,
    seed: int,
    low_n_clusters: int,
    language: str,
    breakdowns: bool = True,
) -> dict[str, object]:
    """A slice's totals: n and one row per metric. With `breakdowns`, also the primary
    row by duration and, for mixed text, by script. A withheld slice gets none."""
    keys, clustering = clustering_of(name, scored)
    speakers = {item.utterance.speaker_id for item in scored}
    rows = [
        _row(
            spec,
            scored,
            keys,
            clustering,
            namespace=name,
            metrics=metrics,
            seed=seed,
            low_n_clusters=low_n_clusters,
            language=language,
        )
        for spec in specs
    ]
    primary = [item.scores[specs[0].name] for item in scored]
    summary: dict[str, object] = {
        "n": {
            "utterances": len(scored),
            "clusters": len(set(keys)),
            "cluster_kind": clustering.kind,
            "speakers": None if None in speakers else len(speakers),
            "seconds": sum(item.utterance.duration_s for item in scored),
            "low_n": len(set(keys)) < low_n_clusters,
            "scope": clustering.scope,
        },
        "empty_hypotheses": sum(1 for item in scored if not item.hyp.text.strip()),
        "empty_references": sum(1 for score in primary if not score.ref),
        "rows": rows,
    }
    if not breakdowns:
        return summary
    # The primary row again, by the recording's length (short utterances).
    summary["duration_buckets"] = duration_buckets(scored, primary, metrics.duration_buckets_s)
    if specs[0].unit == "mixed":
        switch = sum((breakdown(score) for score in primary), SwitchCounts())
        summary["codeswitch"] = {
            field: getattr(switch, field)
            for field in (
                "cjk_tokens",
                "latin_tokens",
                "other_tokens",
                "cjk_errors",
                "latin_errors",
                "other_errors",
                "switch_points",
                "switch_tokens",
                "switch_errors",
                "cross_script_subs",
            )
        }
    return summary


def detected_languages(scored: Sequence[ScoredUtterance]) -> dict[str, int]:
    """How many of a slice's recordings an auto-language run took for each language. A
    language detected for fewer than `MIN_BUCKET_UTTERANCES` recordings is counted under
    `other`, and a recording with no detection under `none`."""
    counts: dict[str, int] = {}
    for item in scored:
        language = item.hyp.detected or "none"
        counts[language] = counts.get(language, 0) + 1
    shown = {
        language: count
        for language, count in sorted(counts.items())
        if count >= MIN_BUCKET_UTTERANCES or language == "none"
    }
    rest = sum(count for language, count in counts.items() if language not in shown)
    return {**shown, "other": rest} if rest else shown


# --- Speech-MASSIVE's two flags ----------------------------------------------------------

WITHOUT_REPORTED = "without_transcript_reported"
WITH_UNVALIDATED = "with_unvalidated"


def supplement_of(spec: SliceSpec, config: SlicesConfig) -> SliceSpec | None:
    """The slice that holds a Speech-MASSIVE market's unvalidated recordings; None for any
    other slice, and for a market that has no such recordings."""
    if not isinstance(spec, SpeechMassiveSlice) or spec.born is not None:
        return None
    if spec.recordings != "validated":
        return None
    for other in config.slices:
        if isinstance(other, SpeechMassiveSlice) and (other.market, other.recordings) == (
            spec.market,
            "unvalidated",
        ):
            return other
    return None


def is_market(spec: SliceSpec) -> bool:
    """A Speech-MASSIVE market's own slice: its validated recordings, by no birthplace."""
    return (
        isinstance(spec, SpeechMassiveSlice)
        and spec.recordings == "validated"
        and spec.born is None
    )


def flag_rows(
    name: str,
    spec: MetricSpec,
    scored: Sequence[ScoredUtterance],
    unvalidated: Sequence[ScoredUtterance] | None,
    *,
    why_not: str,
    metrics: MetricsConfig,
    seed: int,
    low_n_clusters: int,
    language: str,
) -> dict[str, object]:
    """A market's headline row twice more: without the recordings whose transcript a
    speaker reported, and with the recordings whose audio was not validated.

    The rule that leaves the first in and the second out is a judgment, so each market
    shows what the other choice would have given (docs/METRICS.md). `unvalidated` is the
    market's supplement slice as scored in this run, or None with `why_not` saying why
    there is none.

    The first row, set beside the headline, is the reported recordings' own counts by
    subtraction. So it is written only when at least `MIN_BUCKET_UTTERANCES` recordings
    are removed and as many stay. The second adds nothing that the supplement slice's own
    entry does not already say.
    """

    def variant(kind: str, items: Sequence[ScoredUtterance]) -> dict[str, object]:
        keys, clustering = clustering_of(name, items)
        return {
            "n": {
                "utterances": len(items),
                "clusters": len(set(keys)),
                "cluster_kind": clustering.kind,
                "low_n": len(set(keys)) < low_n_clusters,
            },
            "row": _row(
                spec,
                items,
                keys,
                clustering,
                namespace=f"{name}#{kind}",
                metrics=metrics,
                seed=seed,
                low_n_clusters=low_n_clusters,
                language=language,
            ),
        }

    rows: dict[str, object] = {}
    kept = [item for item in scored if not item.utterance.meta.get(REPORTED_KEY)]
    if min(len(kept), len(scored) - len(kept)) < MIN_BUCKET_UTTERANCES:
        rows[WITHOUT_REPORTED] = {
            "omitted": f"fewer than {MIN_BUCKET_UTTERANCES} recordings would be removed, or left"
        }
    else:
        rows[WITHOUT_REPORTED] = variant(WITHOUT_REPORTED, kept)
    if unvalidated is None:
        rows[WITH_UNVALIDATED] = {"omitted": why_not}
    else:
        rows[WITH_UNVALIDATED] = variant(WITH_UNVALIDATED, [*scored, *unvalidated])
    return rows


# --- A run ------------------------------------------------------------------------------


def digest_of(pairs: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for utt_id, text in sorted(pairs):
        digest.update(f"{utt_id}\t{text}\n".encode())
    return digest.hexdigest()


def run_works(
    record: RunRecord,
    *,
    slices_config: SlicesConfig,
    report: Mapping[str, object],
    data_dir: Path,
    manifests_dir: Path,
) -> list[SliceWork]:
    """The run's slices as they are now, refusing any that changed since it ran."""
    identity = record.identity
    works = gather(
        slices_config,
        sorted(identity.slices),
        identity.split,
        limit=identity.limit.n if identity.limit else None,
        seed=identity.limit.seed if identity.limit else None,
        report=report,
        data_dir=data_dir,
        manifests_dir=manifests_dir,
        log=lambda message: None,
    )
    found = {work.spec.name: work for work in works}
    for name, ref in identity.slices.items():
        work = found.get(name)
        if work is None:
            raise ScoreError(f"{name} has no {identity.split} manifest any more")
        if (work.manifest_sha256, len(work.utterances)) != (ref.manifest_sha256, ref.utterances):
            raise ScoreError(
                f"{name}: its manifest changed since the run; these hypotheses can't be"
                " scored against it"
            )
        if work.spec.forced_language != ref.decode_language:
            raise ScoreError(
                f"{name}: the run decoded it as {ref.decode_language!r} and"
                f" configs/slices.yaml now says {work.spec.forced_language!r}. The transcripts"
                " are what they are: put the config back, or run it again."
            )
    return [found[name] for name in sorted(identity.slices)]


def score_run(
    record: RunRecord,
    hyps: Mapping[str, HypLine],
    *,
    slices_config: SlicesConfig,
    metrics_config: MetricsConfig,
    report: Mapping[str, object],
    data_dir: Path,
    manifests_dir: Path,
) -> dict[str, object]:
    """The score file of a complete run, as a JSON-ready dict."""
    if record.status != "complete":
        raise ScoreError(f"run {record.run_id} is not complete: resume it before scoring it")
    identity = record.identity
    works = run_works(
        record,
        slices_config=slices_config,
        report=report,
        data_dir=data_dir,
        manifests_dir=manifests_dir,
    )
    require_frozen(identity.split, (work.spec.language for work in works), metrics_config)
    low_n_clusters = slices_config.rules.low_n_clusters
    rules: dict[str, tuple[Parentheses, NumberHandling | None]] = {}
    specs_of: dict[str, tuple[MetricSpec, ...]] = {}
    scored_of: dict[str, list[ScoredUtterance]] = {}
    for work in works:
        spec = work.spec
        parentheses = metrics_config.parentheses.get(spec.language, "drop")
        numbers = metrics_config.numbers.get(spec.language)
        try:
            # Both rules go to the code that builds the rows. A rule it can't apply stops
            # the file: what `rule` records below is what the rows were computed with.
            specs = metrics_for(spec.language, spec.metric, parentheses, numbers)
            scored = score_slice(work.utterances, hyps, specs, language=spec.language)
        except (ScoreError, RuleNotApplied) as exc:
            raise ScoreError(f"{spec.name}: {exc}") from exc
        rules[spec.name], specs_of[spec.name], scored_of[spec.name] = (
            (parentheses, numbers),
            specs,
            scored,
        )
    slices: dict[str, dict[str, object]] = {}
    for work in works:
        spec = work.spec
        parentheses, numbers = rules[spec.name]
        specs, scored = specs_of[spec.name], scored_of[spec.name]
        settings_ = {
            "metrics": metrics_config,
            "seed": slices_config.seed,
            "low_n_clusters": low_n_clusters,
            "language": spec.language,
        }
        slices[spec.name] = {
            "language": spec.language,
            # What the run was decoded as, from its own record, not from today's config.
            "decode_language": identity.slices[spec.name].decode_language,
            "metric": spec.metric,
            "role": spec.role,
            "manifest_sha256": work.manifest_sha256,
            "references_sha256": digest_of((utt.id, utt.ref_text) for utt in work.utterances),
            "rule": {
                "parentheses": parentheses,
                "parentheses_frozen": spec.language in metrics_config.parentheses,
                "numbers": numbers,
                "numbers_frozen": spec.language in metrics_config.numbers,
            },
            **summarize(spec.name, specs, scored, breakdowns=not spec.withheld, **settings_),  # type: ignore[arg-type]
        }
        if identity.lang == "auto" and not spec.withheld:
            slices[spec.name]["detected"] = detected_languages(scored)
        if is_market(spec):
            supplement = supplement_of(spec, slices_config)
            if supplement is None:
                unvalidated, why_not = None, "the market has no unvalidated recordings"
            else:
                unvalidated = scored_of.get(supplement.name)
                why_not = f"the run does not hold {supplement.name}"
            slices[spec.name]["flag_rows"] = flag_rows(
                spec.name,
                specs[0],
                scored,
                unvalidated,
                why_not=why_not,
                **settings_,  # type: ignore[arg-type]
            )
    scores = _score_file(record, hyps, slices, slices_config, metrics_config, low_n_clusters)
    if record.kind != "scratch":
        # A file that is kept never says too much about a withheld slice. A scratch run is
        # never committed, and with --limit its slices are too small to pass.
        problems = withheld_problems(scores, slices_config, report)
        if problems:
            raise ScoreError(
                "this score file would let a withheld slice's recordings be worked out: "
                + "; ".join(problems)
            )
    return scores


def _score_file(
    record: RunRecord,
    hyps: Mapping[str, HypLine],
    slices: Mapping[str, object],
    slices_config: SlicesConfig,
    metrics_config: MetricsConfig,
    low_n_clusters: int,
) -> dict[str, object]:
    identity = record.identity
    return {
        "format": SCORES_FORMAT,
        "run_id": record.run_id,
        "fingerprint": record.fingerprint,
        "kind": record.kind,
        "split": identity.split,
        "lang": identity.lang,
        "limit": identity.limit.model_dump() if identity.limit else None,
        "versions": {"norm": NORM_VERSION, "metric": METRIC_VERSION, "norm_pins": dict(NORM_PINS)},
        "settings": {
            "seed": slices_config.seed,
            "resamples": metrics_config.bootstrap.resamples,
            "confidence": metrics_config.bootstrap.confidence,
            "low_n_clusters": low_n_clusters,
            "duration_buckets_s": list(metrics_config.duration_buckets_s),
        },
        "hypotheses_sha256": digest_of((utt_id, line.text) for utt_id, line in hyps.items()),
        "slices": slices,
    }


def scores_text(
    run_dir: Path,
    record: RunRecord,
    *,
    slices_config: SlicesConfig,
    metrics_config: MetricsConfig,
    report: Mapping[str, object],
    data_dir: Path,
    manifests_dir: Path,
) -> str:
    """`scores.json` for a run folder, as text: the same bytes every time."""
    if not (run_dir / HYPS_FILE).is_file():
        raise ScoreError(
            f"run {record.run_id}: its {HYPS_FILE} is not on this machine. Hypotheses are never"
            " committed, so a run can be scored only where it was transcribed."
        )
    scores = score_run(
        record,
        read_hyps(run_dir / HYPS_FILE),
        slices_config=slices_config,
        metrics_config=metrics_config,
        report=report,
        data_dir=data_dir,
        manifests_dir=manifests_dir,
    )
    return dump_json(scores)


def scores_path(run_dir: Path) -> Path:
    return run_dir / SCORES_FILE
