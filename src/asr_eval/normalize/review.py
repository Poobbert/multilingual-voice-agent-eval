"""What the normalizers do to real references, laid out for a person to spot-check.

`scripts/show_normalization.py` writes the page. It shows dev references only:
normalization may not be tuned on test, so test text is never displayed. The
one thing read from test is a count of the references that normalize to nothing.

For each slice the page has a seeded sample of references, before and after, and then the
references on which a special rule fired: a tag, text-to-speech markup, parentheses (shown
both ways), a digit group, a number step. Japanese rows add the katakana reading
that reading-level CER counts and a romaji reading of the raw text, both machine-made.
"""

import html
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from asr_eval.data.splits import ranked
from asr_eval.normalize import DEFAULT, NUMBER_STEPS, NormOptions, normalize, numbers_applied
from asr_eval.normalize.base import (
    has_tag,
    join_digit_groups,
    lowercase,
    nfkc,
    parenthesized,
    start,
)
from asr_eval.normalize.es import unwrap_tts_markup

KEEP = NormOptions(parentheses="keep")
AS_WRITTEN = NormOptions(numbers="as_written")
NUMBER_STEP = NormOptions(numbers="normalized")

# The special rules, in the order the page shows them, and what each one means.
RULES: dict[str, str] = {
    "empty": "The reference normalizes to nothing.",
    "tag": "A [..] or <..> tag is removed with what is inside.",
    "tts-markup": "Text-to-speech markup (a_letter, He_es) is unwrapped. Spanish only.",
    "parentheses": "Words in parentheses: dropped or kept by the language's rule; the third"
    " column shows the other way.",
    "digit-group": "A number written in groups of three is joined.",
    "number-step": "The language's number step rewrote something: Whisper's for English.",
}


def fired(raw: str, language: str) -> tuple[str, ...]:
    """The special rules that change this reference."""
    text = nfkc(raw)
    rules = []
    if not normalize(raw, language):
        rules.append("empty")
    if has_tag(text):
        rules.append("tag")
    if language == "es" and unwrap_tts_markup(text) != text:
        rules.append("tts-markup")
    if parenthesized(text):
        rules.append("parentheses")
    if language != "en":
        lowered = lowercase(start(raw, KEEP))
        if join_digit_groups(lowered) != lowered:
            rules.append("digit-group")
    if language in NUMBER_STEPS and (
        normalize(raw, language, NUMBER_STEP) != normalize(raw, language, AS_WRITTEN)
    ):
        rules.append("number-step")
    return tuple(rules)


@dataclass(frozen=True)
class Row:
    raw: str
    normalized: str  # under the language's rules: the frozen ones, when the caller gives them
    # With the words in parentheses handled the other way, where that differs: kept where
    # the rule drops them, dropped where it keeps any.
    parentheses: str | None
    # With numbers handled the other way, where that differs: without the number step
    # where the rule applies it, with it where the rule leaves numbers as written.
    numbers: str | None
    reading: str | None  # Japanese: the katakana that reading-level CER counts
    romaji: str | None  # Japanese: a machine-made reading of the raw text
    rules: tuple[str, ...]


def make_row(raw: str, language: str, rule: NormOptions = DEFAULT) -> Row:
    """One reference under `rule`, the language's normalization rules: the frozen ones of
    configs/metrics.yaml when the caller passes them, the defaults otherwise."""
    normalized = normalize(raw, language, rule)
    turned = "keep" if rule.parentheses == "drop" else "drop"
    parentheses = normalize(raw, language, replace(rule, parentheses=turned))
    numbers = None
    if language in NUMBER_STEPS:
        other = "as_written" if numbers_applied(language, rule) == "normalized" else "normalized"
        numbers = normalize(raw, language, replace(rule, numbers=other))
    reading = romaji = None
    if language == "ja":
        from asr_eval.normalize import ja_reading  # loads the dictionary

        reading = ja_reading.reading(normalized)
        romaji = ja_reading.romaji(raw)
    return Row(
        raw=raw,
        normalized=normalized,
        parentheses=parentheses if parentheses != normalized else None,
        numbers=numbers if numbers != normalized else None,
        reading=reading,
        romaji=romaji,
        rules=fired(raw, language),
    )


@dataclass(frozen=True)
class SliceReview:
    name: str
    language: str
    metric: str
    references: int  # dev references
    distinct: int  # distinct dev reference texts
    sample: list[Row]
    by_rule: dict[str, list[Row]]  # up to `per_rule` rows for each rule that fired
    rule_counts: dict[str, int]  # distinct dev references each rule fired on
    empty: dict[str, int] = field(default_factory=dict)  # split -> references left empty


def review_slice(
    name: str,
    language: str,
    metric: str,
    texts: Mapping[str, Sequence[str]],
    *,
    n: int,
    per_rule: int,
    seed: int,
    rule: NormOptions = DEFAULT,
) -> SliceReview:
    """Review one slice. `texts` maps a split to its reference texts; only `dev` is shown.
    `rule` is the language's normalization rule: the page shows what scoring does."""
    dev = list(texts.get("dev", ()))
    distinct = sorted(set(dev))
    order = ranked(distinct, seed=seed, namespace=f"show-normalization/{name}")
    by_rule: dict[str, list[str]] = {rule: [] for rule in RULES}
    for raw in order:
        for fired_rule in fired(raw, language):
            by_rule[fired_rule].append(raw)
    return SliceReview(
        name=name,
        language=language,
        metric=metric,
        references=len(dev),
        distinct=len(distinct),
        sample=[make_row(raw, language, rule) for raw in order[:n]],
        by_rule={
            fired_rule: [make_row(raw, language, rule) for raw in raws[:per_rule]]
            for fired_rule, raws in by_rule.items()
            if raws
        },
        rule_counts={fired_rule: len(raws) for fired_rule, raws in by_rule.items() if raws},
        empty={
            split: sum(not normalize(raw, language, rule) for raw in split_texts)
            for split, split_texts in texts.items()
        },
    )


def summary_table(reviews: Sequence[SliceReview]) -> str:
    """One line per slice for the terminal: counts only, no dataset text."""
    header = (
        f"{'slice':<32}{'lang':<7}{'dev refs':>9}{'distinct':>9}"
        + "".join(f"{rule:>13}" for rule in RULES if rule != "empty")
        + f"{'empty dev':>11}{'empty test':>12}"
    )
    lines = [header, "-" * len(header)]
    for review in reviews:
        lines.append(
            f"{review.name:<32}{review.language:<7}{review.references:>9}{review.distinct:>9}"
            + "".join(f"{review.rule_counts.get(rule, 0):>13}" for rule in RULES if rule != "empty")
            + f"{review.empty.get('dev', 0):>11}"
            + (f"{review.empty['test']:>12}" if "test" in review.empty else f"{'-':>12}")
        )
    return "\n".join(lines)


_STYLE = (
    "body{font-family:sans-serif;max-width:90rem;margin:2rem auto;padding:0 1rem}"
    "table{border-collapse:collapse;margin:.5rem 0 1.5rem}"
    "td,th{border:1px solid #ccc;padding:.25rem .5rem;text-align:left;vertical-align:top}"
    "td.t{font-family:monospace;white-space:pre-wrap}"
    "h2{margin-top:2.5rem;border-top:2px solid #888;padding-top:1rem}"
    ".empty{color:#b00}"
)


def _cell(text: str | None) -> str:
    if text is None:
        return '<td class="t"></td>'
    if not text:
        return '<td class="t empty">(nothing)</td>'
    return f'<td class="t">{html.escape(text)}</td>'


def _table(rows: Sequence[Row], *, japanese: bool) -> str:
    head = (
        "<tr><th>Reference as it is</th><th>Normalized, by the language's rules</th>"
        "<th>Parentheses the other way</th><th>Numbers the other way</th>"
    )
    if japanese:
        head += "<th>Reading counted (machine-made)</th><th>Romaji (machine-made)</th>"
    head += "<th>Rules</th></tr>"
    body = []
    for row in rows:
        cells = _cell(row.raw) + _cell(row.normalized) + _cell(row.parentheses) + _cell(row.numbers)
        if japanese:
            cells += _cell(row.reading) + _cell(row.romaji)
        body.append(f"<tr>{cells}<td>{html.escape(', '.join(row.rules))}</td></tr>")
    return f"<table>{head}{''.join(body)}</table>"


def render_html(reviews: Sequence[SliceReview], *, n: int) -> str:
    parts = [
        "<!DOCTYPE html><meta charset='utf-8'><title>Normalization samples (dev)</title>",
        f"<style>{_STYLE}</style><h1>Normalization samples (dev references only)</h1>",
        "<p><b>This page holds dataset text. It stays under data/: never commit or share"
        " it.</b></p>",
        f"<p>For each slice: up to {n} seeded dev references, before and after normalization,"
        " and then the references a special rule fired on. Check that nothing that was said"
        " is lost and that nothing unsaid survives. The second column is the reference under"
        " the language's rules in configs/metrics.yaml, as scoring uses them. The third shows"
        " the words in parentheses handled the other way (kept where the rule drops them,"
        " dropped where it keeps any), and the fourth shows numbers handled the other way"
        " (without the number step where the rule applies it, with it where the rule leaves"
        " numbers as written); empty means no difference."
        " Japanese readings and romaji are machine-made"
        " and sometimes wrong for names and numbers.</p><ul>",
    ]
    parts += [
        f'<li><a href="#{html.escape(review.name)}">{html.escape(review.name)}</a></li>'
        for review in reviews
    ]
    parts.append("</ul>")
    for review in reviews:
        japanese = review.language == "ja"
        counts = ", ".join(f"{rule}: {count}" for rule, count in review.rule_counts.items())
        parts.append(
            f'<h2 id="{html.escape(review.name)}">{html.escape(review.name)}</h2>'
            f"<p>Language {html.escape(review.language)}, metric {html.escape(review.metric)}."
            f" {review.references} dev references, {review.distinct} distinct."
            f" Rules fired on: {html.escape(counts) or 'none'}.</p>"
            f"<h3>Sample</h3>{_table(review.sample, japanese=japanese)}"
        )
        for rule, rows in review.by_rule.items():
            parts.append(
                f"<h3>{html.escape(rule)}: {review.rule_counts[rule]} references"
                f" (showing {len(rows)})</h3><p>{html.escape(RULES[rule])}</p>"
                f"{_table(rows, japanese=japanese)}"
            )
    return "".join(parts) + "\n"
