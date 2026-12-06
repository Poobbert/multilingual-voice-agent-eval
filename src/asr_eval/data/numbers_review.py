"""`asr-eval data numbers-review`: what a number step makes equal, for a person to read.

Number handling is frozen per language from what a person reads on dev, never from which
variant gives the lower error rate (docs/METRICS.md). A number step is right when the things it
makes equal are the same number. So the export lists exactly those: every place where a
reference and a recognizer wrote a number differently, and the language's step writes it
the same way for both and counts no error there. A person reads a seeded sample of the
distinct pairs and writes yes, no or unclear in the `same` column. `numbers_rule` then
gives the rule, by a threshold fixed before anyone read a pair.

The pairs are found in the tokens that scoring counts. A pair is a number that matches
between reference and hypothesis with the step, that the step rewrote on at least one
side, and that the two sides had written differently. What a number was written from comes
from the step itself for Spanish, French, Portuguese, Japanese and Chinese. Whisper's
English step can't say, so there the text before and after it is aligned.

For Japanese and Chinese the text before the step is shown as the step reads it, with a
period or colon between digits still in place (`3.5`). The as-written rows count `35`.

The files hold dataset text and recognizer output. They stay under data/.
"""

import html
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from asr_eval.config import NumberHandling
from asr_eval.data.listen import MIN_JUDGED, AnswersExist, SaidTally, answered_rows
from asr_eval.data.manifest import write_text_atomic
from asr_eval.data.splits import ranked
from asr_eval.metrics.align import align
from asr_eval.metrics.rates import MetricSpec, tokens_for
from asr_eval.normalize import ja, zh
from asr_eval.normalize.numbers import number_words

PAIRS_FILE = "pairs.tsv"
# A language is `normalized` when at most one judged pair in this many is a "no".
NO_AT_MOST_ONE_IN = 20
NOTE = (
    "Each row is a number that a dev reference and a recognizer wrote differently, and"
    " that the number step writes the same way for both, so that no error is counted. Do"
    " the two sides say the same number? Write yes, no or unclear in the `same` column of"
    " pairs.tsv. `count` is how often the pair occurred over the dev runs, and `systems` how"
    " many recognizers wrote it."
)
_DIGITS = re.compile(r"[0-9.:]+")
# The steps that are ours, and so can say what they wrote from what.
_WORD_STEPS = frozenset({"es", "fr", "pt"})
_NUMERAL_STEPS = {"ja": ja.number_pieces, "zh": zh.number_pieces}


@dataclass(frozen=True, order=True)
class Pair:
    """One thing a number step makes equal."""

    reference: str  # as the reference has it, as written
    recognizer: str  # as a recognizer wrote it, as written
    becomes: str  # what the step writes for both


def _blocks(before: Sequence[str], after: Sequence[str]) -> list[tuple[range, range]]:
    """What a step did to a token sequence, as blocks of (tokens before, tokens after):
    each token it left alone is a block, and each stretch it rewrote is one."""
    blocks: list[tuple[range, range]] = []
    i = j = 0
    rewriting = False
    for op in align(before, after):
        step_i, step_j = int(op.ref is not None), int(op.hyp is not None)
        if op.kind == "match" or not rewriting:
            blocks.append((range(i, i + step_i), range(j, j + step_j)))
        else:
            was, now = blocks[-1]
            blocks[-1] = (range(was.start, i + step_i), range(now.start, j + step_j))
        rewriting = op.kind != "match"
        i, j = i + step_i, j + step_j
    return blocks


@dataclass(frozen=True)
class _Side:
    """One side of an utterance: its tokens before the step and with it, and which tokens
    the step wrote from which, as blocks of (positions before, positions after)."""

    before: Sequence[str]
    after: Sequence[str]
    blocks: Sequence[tuple[range, range]]

    @classmethod
    def of(cls, text: str, language: str, as_written: MetricSpec, step: MetricSpec) -> "_Side":
        """Our own steps say what they wrote from what. For Whisper's English step the
        text before and after it is aligned instead, which can be off by a word where the
        same word stands twice near a number."""
        after = tokens_for(text, language, step)
        if language in _WORD_STEPS:
            before = tokens_for(text, language, as_written)
            written = number_words(" ".join(before), language)
            sizes = [(used, 1) for _, used in written]
            made = [token for token, _ in written]
        elif language in _NUMERAL_STEPS:
            pieces = _NUMERAL_STEPS[language](text, step.options)
            before = [ch for source, _ in pieces for ch in source]
            sizes = [(len(source), len(digits)) for source, digits in pieces]
            made = [ch for _, digits in pieces for ch in digits]
        else:
            before = tokens_for(text, language, as_written)
            return cls(before, after, _blocks(before, after))
        if made != list(after):
            raise ValueError(f"the {language} number step and its own account of it differ")
        blocks, i, j = [], 0, 0
        for was, now in sizes:
            blocks.append((range(i, i + was), range(j, j + now)))
            i, j = i + was, j + now
        return cls(before, after, blocks)

    def source(self, positions: Sequence[int], joiner: str) -> tuple[str, bool]:
        """The text behind these positions of the step's tokens, as it was before the
        step, and whether the step rewrote any of it."""
        wanted = set(positions)
        tokens: list[str] = []
        rewritten = False
        for was, now in self.blocks:
            if wanted.intersection(now):
                tokens += [self.before[index] for index in was]
                rewritten |= [self.before[i] for i in was] != [self.after[j] for j in now]
        return joiner.join(tokens), rewritten

    def whole(self, positions: Sequence[int]) -> bool:
        """Whether these positions take in all of every piece the step wrote that they
        touch. `200m` becomes `200 m`: a match on `200` alone is half of that piece, and
        the `m` is still an error, so it is no pair."""
        wanted = set(positions)
        return all(wanted.issuperset(now) for _, now in self.blocks if wanted.intersection(now))


def _places(ref: Sequence[str], hyp: Sequence[str], chars: bool) -> list[tuple[range, range]]:
    """Where the two sides, with the step, hold the same number: positions in each.

    For words, a stretch of tokens that match one after another. For characters, a whole
    run of digits on each side matched to the other from end to end: `2024` against `2023`
    shares three digits and is no place at all.
    """
    matched = {op.ref: op.hyp for op in align(ref, hyp) if op.kind == "match"}
    places: list[tuple[range, range]] = []
    if chars:
        runs = {match.start(): match.end() for match in _DIGITS.finditer("".join(hyp))}
        for match in _DIGITS.finditer("".join(ref)):
            start = matched.get(match.start())
            if start is None or runs.get(start) != start + len(match.group()):
                continue
            there = range(start, start + len(match.group()))
            if [matched.get(i) for i in range(match.start(), match.end())] == list(there):
                places.append((range(match.start(), match.end()), there))
        return places
    stretch: list[int] = []
    for position in range(len(ref) + 1):
        joins = (
            position in matched and stretch and matched[position] == matched[stretch[-1]] + 1  # type: ignore[operator]
        )
        if stretch and not joins:
            first = matched[stretch[0]]
            places.append(
                (range(stretch[0], stretch[-1] + 1), range(first, first + len(stretch)))  # type: ignore[arg-type, operator]
            )
            stretch = []
        if position in matched:
            stretch.append(position)
    return places


def step_pairs(
    reference: str, hypothesis: str, language: str, as_written: MetricSpec, step: MetricSpec
) -> list[Pair]:
    """What the step makes equal between one reference and one hypothesis.

    For words, a stretch of matching tokens is cut into the runs of tokens that the step
    rewrote on either side: the words around a number, and between two numbers, are not
    part of a pair.
    """
    ref = _Side.of(reference, language, as_written, step)
    hyp = _Side.of(hypothesis, language, as_written, step)
    if ref.before == ref.after and hyp.before == hyp.after:
        return []  # the step touched neither side
    chars = step.unit != "word"
    joiner = "" if chars else " "
    runs: list[list[tuple[int, int]]] = []
    for there, here in _places(ref.after, hyp.after, chars):
        positions = list(zip(there, here, strict=True))
        if chars:
            runs.append(positions)
            continue
        run: list[tuple[int, int]] = []
        for i, j in positions:
            if ref.source([i], joiner)[1] or hyp.source([j], joiner)[1]:
                run.append((i, j))
            elif run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
    pairs = []
    for positions in runs:
        there, here = [i for i, _ in positions], [j for _, j in positions]
        if not (ref.whole(there) and hyp.whole(here)):
            continue
        ref_text, ref_rewritten = ref.source(there, joiner)
        hyp_text, hyp_rewritten = hyp.source(here, joiner)
        if (ref_rewritten or hyp_rewritten) and ref_text != hyp_text:
            becomes = joiner.join(ref.after[i] for i, _ in positions)
            pairs.append(Pair(ref_text, hyp_text, becomes))
    return pairs


@dataclass
class Found:
    """The pairs of one language over every dev run read."""

    counts: Counter[Pair]
    systems: dict[Pair, set[str]]

    @classmethod
    def empty(cls) -> "Found":
        return cls(Counter(), defaultdict(set))

    def add(self, pairs: Sequence[Pair], system: str) -> None:
        for pair in pairs:
            self.counts[pair] += 1
            self.systems[pair].add(system)


def sample(found: Found, count: int, *, seed: int, language: str) -> list[Pair]:
    """A seeded sample of the distinct pairs: each distinct pair is as likely as another,
    however often it occurred, so the common easy ones do not crowd out the rest."""
    by_key = {f"{pair.reference}\t{pair.recognizer}\t{pair.becomes}": pair for pair in found.counts}
    order = ranked(by_key, seed=seed, namespace=f"numbers-review/{language}")
    return [by_key[key] for key in order[:count]]


def export_pairs(
    chosen: Sequence[Pair],
    found: Found,
    *,
    dest: Path,
    language: str,
    reading: Callable[[str], str] | None = None,
) -> Path:
    """Write `pairs.tsv` and `index.html` to `dest`. The last column of the first, `same`,
    is empty: only a person fills it in. A folder that already holds answers is never
    written over (`AnswersExist`). `reading` adds a machine-made romaji column per side."""
    filled = answered_rows(dest / PAIRS_FILE)
    if filled:
        raise AnswersExist(
            f"{dest / PAIRS_FILE} holds {filled} answer(s) written by a person. Nothing was"
            " exported. Move that folder away first for a fresh export."
        )
    dest.mkdir(parents=True, exist_ok=True)
    romaji = ["reference_romaji", "recognizer_romaji"] if reading else []
    columns = ["n", "reference", "recognizer", "becomes", "count", "systems", *romaji, "same"]
    lines = ["\t".join(columns)]
    cells = []
    for number, pair in enumerate(chosen, start=1):
        read = [reading(pair.reference), reading(pair.recognizer)] if reading else []
        row = [
            str(number),
            pair.reference,
            pair.recognizer,
            pair.becomes,
            str(found.counts[pair]),
            str(len(found.systems[pair])),
            *read,
        ]
        lines.append("\t".join([*row, ""]))
        cells.append("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>")
    write_text_atomic(dest / PAIRS_FILE, "\n".join(lines) + "\n")
    title = f"Number pairs to read: {language} (dev)"
    head = ["#", "Reference", "Recognizer", "Both become", "Count", "Systems"]
    if reading:
        head += ["Reference, read (machine-made)", "Recognizer, read (machine-made)"]
    page = (
        "<!DOCTYPE html><meta charset='utf-8'><title>" + html.escape(title) + "</title>"
        "<style>body{font-family:sans-serif;max-width:70rem;margin:2rem auto}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.3rem .6rem;"
        "text-align:left}td{font-family:monospace}</style>"
        f"<h1>{html.escape(title)}</h1>"
        "<p><b>This page holds dataset text. It stays under data/: never commit or share"
        f" it.</b></p><p>{html.escape(NOTE)}</p>"
        f"<p>{len(chosen)} of {len(found.counts)} distinct pairs, in seeded order."
        + (" Readings are machine-made and sometimes wrong for numbers." if reading else "")
        + "</p><table><tr>"
        + "".join(f"<th>{html.escape(name)}</th>" for name in head)
        + f"</tr>{''.join(cells)}</table>\n"
    )
    write_text_atomic(dest / "index.html", page)
    return dest / "index.html"


def numbers_rule(tally: SaidTally, min_judged: int = MIN_JUDGED) -> NumberHandling:
    """The rule a tally gives: `normalized` when at least `min_judged` pairs were judged
    yes or no and at most one in twenty of them is a "no"; `as_written` otherwise.

    A "no" says the step made two different numbers equal, which is a defect of the step,
    so the bar is high. With too few pairs judged the language stays as written, the
    default. The threshold was fixed before anyone read a pair, and nothing
    here looks at an error rate.
    """
    if tally.judged < min_judged:
        return "as_written"
    return "normalized" if tally.no * NO_AT_MOST_ONE_IN <= tally.judged else "as_written"


def collect(
    works: Sequence[tuple[str, str, Sequence[tuple[str, str]]]],
    hypotheses: Mapping[str, Mapping[str, str]],
    specs: Callable[[str, str], tuple[MetricSpec, MetricSpec]],
) -> dict[str, Found]:
    """The pairs of every language, over every system's hypotheses.

    `works` holds, per slice, its language, its metric and its (utterance ID, reference
    text) pairs. `hypotheses` maps a system's name to its text per utterance ID; a system
    that did not transcribe an utterance is skipped for it. `specs` gives the as-written
    and the with-step metric of a language and metric.
    """
    found: dict[str, Found] = {}
    for language, metric, utterances in works:
        as_written, step = specs(language, metric)
        into = found.setdefault(language, Found.empty())
        for utt_id, reference in utterances:
            for system, texts in hypotheses.items():
                if utt_id in texts:
                    pairs = step_pairs(reference, texts[utt_id], language, as_written, step)
                    into.add(pairs, system)
    return found
