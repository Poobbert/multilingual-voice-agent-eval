"""From a reference and a hypothesis to counts, and from counts to rates (docs/METRICS.md).

- `metrics_for` says what is counted for a slice: its headline metric, anything reported
  beside it, and the sensitivity rows.
- `score_utterance` normalizes both sides the same way, tokenizes, aligns and counts.
- `aggregate` turns the counts of many utterances into corpus-level rates: total errors
  over total reference tokens, never a mean of per-utterance rates.
- `digit_mismatches` counts the errors that are a number written as digits on one side and
  as words on the other. `duration_bucket` and `aggregate_by` give results by group.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal

from asr_eval.config import Metric, NumberHandling, Parentheses
from asr_eval.metrics import tokenize
from asr_eval.metrics.align import EditCounts, Op, align, count
from asr_eval.normalize import DEFAULT, NUMBER_STEPS, NormOptions, normalize, numbers_applied

Unit = Literal["word", "char", "mixed"]
# "primary" is the slice's headline metric. "beside" is reported next to it in every table
# (Japanese reading-level CER). A "sensitivity" row shows what another normalization
# choice would have given.
Role = Literal["primary", "beside", "sensitivity"]

UNITS: dict[Metric, Unit] = {"wer": "word", "cer": "char", "mer": "mixed"}
_TOKENIZERS: dict[Unit, Callable[[str], list[str]]] = {
    "word": tokenize.words,
    "char": tokenize.chars,
    "mixed": tokenize.mixed,
}


@dataclass(frozen=True)
class MetricSpec:
    """One number to compute for a slice: how to normalize and what a token is."""

    name: str  # its key in a score file: "wer", "reading_cer", "wer_no_number_step", ...
    unit: Unit
    options: NormOptions = DEFAULT
    reading: bool = False  # Japanese only: count on the katakana reading
    role: Role = "primary"


# The parentheses variants a language's slices are scored with: the rule's own in the
# headline, the others as sensitivity rows. Chinese has a third, which keeps what is in
# Chinese characters and drops a Latin-script gloss (docs/METRICS.md).
PARENTHESES_VARIANTS: dict[str, tuple[Parentheses, ...]] = {"zh": ("drop", "keep", "keep_cjk")}


class RuleNotApplied(ValueError):
    """A rule is frozen in configs/metrics.yaml and scoring has no code that applies it."""


def metrics_for(
    language: str,
    metric: Metric,
    parentheses: Parentheses = "drop",
    numbers: NumberHandling | None = None,
) -> tuple[MetricSpec, ...]:
    """What is computed for a slice with this language and metric (configs/slices.yaml).

    `parentheses` is the language's rule (configs/metrics.yaml; "drop" until one is
    frozen). The other variant always comes along as a sensitivity row; Chinese has three
    variants, so two others.

    `numbers` is the language's frozen number rule; None until one is frozen, which leaves
    English with its number step and every other language as written. In a language that
    has a number step the other variant comes along as a sensitivity row:
    `<metric>_no_number_step` beside a headline with the step, `<metric>_number_step`
    beside one without. Japanese gets the same row for its reading-level metric, because
    a digit has no reading.

    `normalized` for a language with no number step is refused: its rows would be computed
    as written and recorded under a rule they did not use.
    """
    if numbers == "normalized" and language not in NUMBER_STEPS:
        raise RuleNotApplied(
            f"the number rule for {language} is frozen as 'normalized' in configs/metrics.yaml,"
            f" and {language} has no number step: a score file would record a rule that its"
            " rows did not use. Freeze it as 'as_written'."
        )
    unit = UNITS[metric]
    options = NormOptions(parentheses=parentheses, numbers=numbers)
    specs = [MetricSpec(metric, unit, options)]
    if language == "ja":
        specs.append(MetricSpec(f"reading_{metric}", unit, options, reading=True, role="beside"))

    def sensitivity(suffix: str, *, reading: bool = False, **changes: object) -> None:
        changed = replace(options, **changes)  # type: ignore[arg-type]
        name = f"reading_{metric}_{suffix}" if reading else f"{metric}_{suffix}"
        specs.append(MetricSpec(name, unit, changed, reading=reading, role="sensitivity"))

    if language == "es":
        sensitivity("no_diacritics", fold_diacritics=True)
    if language in ("zh", "zh-en"):
        sensitivity("no_script_fold", script_fold=False)
    if language in NUMBER_STEPS:
        # The as-written row is also the form every comparison across languages uses:
        # one of the two rows here is always that form.
        if numbers_applied(language, options) == "normalized":
            suffix, other = "no_number_step", "as_written"
        else:
            suffix, other = "number_step", "normalized"
        sensitivity(suffix, numbers=other)
        if language == "ja":
            sensitivity(suffix, reading=True, numbers=other)
    for other in PARENTHESES_VARIANTS.get(language, ("drop", "keep")):
        if other != parentheses:
            sensitivity(f"parentheses_{other}", parentheses=other)
    return tuple(specs)


def tokens_for(text: str, language: str, spec: MetricSpec) -> list[str]:
    """A reference or a hypothesis as the tokens this metric counts."""
    text = normalize(text, language, spec.options)
    if spec.reading:
        if language != "ja":
            raise ValueError(f"reading-level scoring is for Japanese, not {language!r}")
        from asr_eval.normalize.ja_reading import reading  # loads the dictionary

        text = reading(text)
    return _TOKENIZERS[spec.unit](text)


@dataclass(frozen=True)
class UtteranceScore:
    ref: tuple[str, ...]
    hyp: tuple[str, ...]
    ops: tuple[Op, ...]
    counts: EditCounts


def score_tokens(ref: Iterable[str], hyp: Iterable[str]) -> UtteranceScore:
    ref, hyp = tuple(ref), tuple(hyp)
    ops = tuple(align(ref, hyp))
    return UtteranceScore(ref, hyp, ops, count(ops))


def score_utterance(ref: str, hyp: str, language: str, spec: MetricSpec) -> UtteranceScore:
    """Score one raw reference against one raw hypothesis."""
    return score_tokens(tokens_for(ref, language, spec), tokens_for(hyp, language, spec))


@dataclass(frozen=True)
class Rates:
    """Corpus-level results over a set of utterances."""

    utterances: int
    utterances_with_errors: int
    counts: EditCounts

    def _per_ref_token(self, value: int) -> float | None:
        return value / self.counts.ref_len if self.counts.ref_len else None

    @property
    def error_rate(self) -> float | None:
        """Total errors over total reference tokens: WER, CER or MER. None when the
        references hold no tokens at all, which leaves nothing to divide by."""
        return self._per_ref_token(self.counts.errors)

    @property
    def insertion_rate(self) -> float | None:
        return self._per_ref_token(self.counts.ins)

    @property
    def length_ratio(self) -> float | None:
        """Hypothesis tokens over reference tokens. Well above 1 points to hallucination."""
        return self._per_ref_token(self.counts.hyp_len)

    @property
    def utterance_error_share(self) -> float | None:
        """The share of utterances with at least one error."""
        return self.utterances_with_errors / self.utterances if self.utterances else None


def aggregate(counts: Iterable[EditCounts]) -> Rates:
    """Corpus-level rates from per-utterance counts.

    An utterance whose reference normalizes to nothing adds its hypothesis tokens as
    insertions and no reference tokens: what a recognizer writes over noise still counts.
    """
    total = EditCounts()
    utterances = with_errors = 0
    for item in counts:
        total += item
        utterances += 1
        with_errors += item.errors > 0
    return Rates(utterances, with_errors, total)


def aggregate_by(items: Iterable[tuple[str, EditCounts]]) -> dict[str, Rates]:
    """Corpus-level rates per group, sorted by group name: by duration bucket, by voice."""
    groups: dict[str, list[EditCounts]] = defaultdict(list)
    for key, counts in items:
        groups[key].append(counts)
    return {key: aggregate(groups[key]) for key in sorted(groups)}


# --- numbers ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class DigitMismatches:
    """Errors that are a number in digits on one side and in words on the other."""

    regions: int = 0  # how many such places
    errors: int = 0  # the substitutions, deletions and insertions inside them

    def __add__(self, other: "DigitMismatches") -> "DigitMismatches":
        return DigitMismatches(self.regions + other.regions, self.errors + other.errors)


def error_regions(ops: Sequence[Op]) -> list[list[Op]]:
    """The alignment's errors, grouped into runs with no match between them."""
    regions: list[list[Op]] = []
    run: list[Op] = []
    for op in ops:
        if op.kind == "match":
            if run:
                regions.append(run)
                run = []
        else:
            run.append(op)
    if run:
        regions.append(run)
    return regions


def _only_digits(tokens: Sequence[str]) -> bool:
    return bool(tokens) and all(token.isdigit() for token in tokens)


def _no_digit(tokens: Sequence[str]) -> bool:
    return bool(tokens) and not any(ch.isdigit() for token in tokens for ch in token)


def digit_mismatches(score: UtteranceScore) -> DigitMismatches:
    """Count the error regions where one side is only digits and the other has no digit:
    `5` against `cinco`, `2019` against `dos mil diecinueve`, `15` against `十五`.

    It is a count of formatting, read with two cautions. It does not check that the two
    sides name the same number, so `15` against `cincuenta` counts too. And it misses a
    number whose region also holds another error (`3 gatos` against `tres perros`), or
    that carries a unit in the same token (`100m`).
    """
    found = DigitMismatches()
    for region in error_regions(score.ops):
        ref = [score.ref[op.ref] for op in region if op.ref is not None]
        hyp = [score.hyp[op.hyp] for op in region if op.hyp is not None]
        if (_only_digits(ref) and _no_digit(hyp)) or (_only_digits(hyp) and _no_digit(ref)):
            found += DigitMismatches(regions=1, errors=len(region))
    return found


# --- duration buckets ------------------------------------------------------------------------


def bucket_labels(edges: Sequence[float]) -> list[str]:
    """The names of the buckets that `edges` (ascending, in seconds) cut: for 1, 2, 4, 8
    they are `0-1`, `1-2`, `2-4`, `4-8` and `8+`."""
    bounds = [0.0, *edges]
    labels = [f"{low:g}-{high:g}" for low, high in pairwise(bounds)]
    return [*labels, f"{bounds[-1]:g}+"]


def duration_bucket(duration_s: float, edges: Sequence[float]) -> str:
    """The bucket a duration falls in. An edge belongs to the bucket above it: with edges
    1, 2, 4, 8 a clip of exactly 2 s is in `2-4`."""
    index = sum(duration_s >= edge for edge in edges)
    return bucket_labels(edges)[index]
