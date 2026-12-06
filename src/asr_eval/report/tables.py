"""The report's tables, as pure functions of what `data.load` read.

Every number comes from a score file, a run record, a comparison file or, in the sanity
table only, `configs/published.yaml`. Nothing is computed here beyond a share of two
counts, the difference of two rates, and how a number is written out.

A table that has nothing to show is None, and the report leaves its section out.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from asr_eval.config import DecodingConfig, SliceSpec, Tallies, Tally
from asr_eval.data.listen import MIN_JUDGED
from asr_eval.normalize import NUMBER_STEPS
from asr_eval.report.data import (
    Data,
    Entry,
    ReportError,
    Row,
    Run,
    errors,
    number_rows,
    primary,
    row,
)

# Where one of ours is this many times a published rate, or that fraction of it, the entry
# in configs/published.yaml has to say why.
EXPLAIN_BEYOND = 2.0
NO_VALUE = "–"
AS_WRITTEN_MARK = "as written ‡"
LOW_N = "low-n"
NUMBERS_NOT_JUDGED = "as written, not judged"
PARENTHESES_DEFAULT = "parentheses: default"


@dataclass(frozen=True)
class Table:
    title: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    intro: str = ""
    notes: tuple[str, ...] = ()

    def markdown(self) -> str:
        lines = [f"### {self.title}", ""]
        if self.intro:
            lines += [self.intro, ""]
        lines.append("| " + " | ".join(self.columns) + " |")
        lines.append("|" + "|".join("---" for _ in self.columns) + "|")
        lines += ["| " + " | ".join(cells) + " |" for cells in self.rows]
        if self.notes:
            lines.append("")
            lines += [f"- {note}" for note in self.notes]
        return "\n".join(lines) + "\n"


# --- How a number is written ---------------------------------------------------------------


def pct(value: float | None) -> str:
    """A rate or a share, in percent with one decimal."""
    return NO_VALUE if value is None else f"{100 * value:.1f}"


def signed(value: float | None) -> str:
    """A change, in points with one decimal and its sign."""
    return NO_VALUE if value is None else f"{100 * value:+.1f}"


def span(low: float | None, high: float | None) -> str:
    return NO_VALUE if low is None or high is None else f"{pct(low)} to {pct(high)}"


def signed_span(low: float | None, high: float | None) -> str:
    return NO_VALUE if low is None or high is None else f"{signed(low)} to {signed(high)}"


def rate_ci(item: Row | None) -> str:
    """`12.3 (11.0 to 13.7)`: a rate with its 95% interval."""
    if item is None or item["rate"] is None:
        return NO_VALUE
    return f"{pct(item['rate'])} ({span(item['low'], item['high'])})"


def share(part: int, whole: int) -> str:
    return NO_VALUE if not whole else pct(part / whole)


def count(value: int) -> str:
    return f"{value:,}"


def clock(seconds: float) -> str:
    whole = round(seconds)
    return f"{whole} s" if whole < 60 else f"{whole // 60} min {whole % 60:02d} s"


def metric_label(entry: Entry) -> str:
    return str(entry["metric"]).upper()


def clusters(n: Mapping[str, Any]) -> str:
    return f"{count(n['clusters'])} {n['cluster_kind']}s"


# --- What a slice is flagged with ----------------------------------------------------------


def _judged(tally: Tally | None) -> bool:
    """Whether enough answers stand behind a rule for it to be a person's: a rule read from
    fewer than `MIN_JUDGED` is the default."""
    return tally is not None and tally.yes + tally.no >= MIN_JUDGED


def clips_judged(tallies: Tallies, language: str) -> bool:
    by_script = tallies.parentheses_by_script.get(language)
    if by_script is not None:
        return _judged(by_script.cjk) or _judged(by_script.latin)
    return _judged(tallies.parentheses.get(language))


def flags(entry: Entry, tallies: Tallies | None = None) -> list[str]:
    """What has to be said beside a slice's numbers, wherever they appear.

    `tallies` are the answers behind the frozen rules (configs/metrics.yaml). With them a
    rule that is only the default, because too few clips or pairs were judged, is told
    apart from one that a person's answers gave: the report has to say so."""
    out = []
    language = entry["language"]
    if entry["n"]["low_n"]:
        out.append(LOW_N)
    if language not in NUMBER_STEPS:
        out.append(AS_WRITTEN_MARK)
    elif not entry["rule"]["numbers_frozen"]:
        out.append("number rule not frozen")
    elif primary(entry)["numbers"] == "as_written":
        read = tallies is None or _judged(tallies.numbers.get(language))
        out.append("as written, by its rule" if read else NUMBERS_NOT_JUDGED)
    frozen = tallies is not None and entry["rule"]["parentheses_frozen"]
    if frozen and not clips_judged(tallies, language):
        out.append(PARENTHESES_DEFAULT)
    if entry["decode_language"] != entry["language"]:
        out.append(f"decoded as {entry['decode_language']}")
    return out


FLAG_NOTES: dict[str, str] = {
    "low-n": "`low-n`: the interval rests on fewer than 30 clusters and is too narrow to trust."
    " Such a slice shows a direction, never a headline claim.",
    AS_WRITTEN_MARK: "‡ This language has no number step, so its rate includes"
    " digits-against-words differences that the other languages have had removed. The column"
    " beside it says how much of its error that is.",
    "number rule not frozen": "`number rule not frozen`: English is scored with its number"
    " step and every other language without, until each language's rule is frozen from dev.",
    "as written, by its rule": "`as written, by its rule`: the language has a number step,"
    " and its rule, frozen from what was read on dev, leaves it out of the headline.",
    NUMBERS_NOT_JUDGED: f"`{NUMBERS_NOT_JUDGED}`: the language has a number step, but fewer"
    f" than {MIN_JUDGED} of its dev pairs were read, so the step stays out of the headline:"
    " the default, not a finding. The sensitivity tables give the rate with the step.",
    PARENTHESES_DEFAULT: f"`{PARENTHESES_DEFAULT}`: fewer than {MIN_JUDGED} of this language's"
    " dev clips with words in parentheses were judged by ear, or its dev references have"
    " none. So those words are dropped, which is the default and not something anyone heard."
    " The sensitivity tables give the rate with them kept.",
}


def flag_notes(used: Sequence[str]) -> list[str]:
    return [note for flag, note in FLAG_NOTES.items() if flag in used]


def slice_notes(data: Data, specs: Sequence[SliceSpec]) -> list[str]:
    """Each slice's note from configs/slices.yaml, to stand beside its results."""
    return [f"`{spec.name}`: {spec.note}" for spec in specs if spec.note]


def notes_for(data: Data, names: Iterable[str]) -> list[str]:
    """The notes of the slices a table shows, in the config's order: a note stands under
    every table that shows its slice, not only the first."""
    shown = set(names)
    return slice_notes(data, [spec for spec in data.slices.slices if spec.name in shown])


def slice_cell(name: str, entry: Entry | None) -> str:
    """A slice's name in a table with no Flags column. `low-n` goes with the slice wherever
    its numbers appear, so here it goes into the cell."""
    return f"`{name}` ({LOW_N})" if entry is not None and entry["n"]["low_n"] else f"`{name}`"


def low_n_note(rows: Iterable[Sequence[str]]) -> list[str]:
    """The `low-n` note, when a row of the table carries the mark."""
    marked = any(f"({LOW_N})" in cell for cells in rows for cell in cells[:2])
    return [FLAG_NOTES[LOW_N]] if marked else []


# --- The headline ----------------------------------------------------------------------------


def headline(data: Data) -> Table | None:
    """One row per reported slice: the system that was best on the slice's dev split, with
    its result on the report's split."""
    rows, used, noted = [], [], []
    for market, specs in data.markets():
        for spec in specs:
            model = data.headline_system(spec.name)
            run = data.run(model) if model else None
            entry = run.entry(spec.name) if run else None
            if entry is None or model is None:
                continue
            head, n = primary(entry), entry["n"]
            marks = flags(entry, data.metrics.tallies)
            used += marks
            noted.append(spec)
            rows.append(
                (
                    market.title,
                    f"`{spec.name}`",
                    metric_label(entry),
                    model,
                    pct(head["rate"]),
                    span(head["low"], head["high"]),
                    share(head["digit_errors"], errors(head)),
                    count(n["utterances"]),
                    clusters(n),
                    f"{n['seconds'] / 3600:.2f}",
                    ", ".join(marks),
                )
            )
    if not rows:
        return None
    return Table(
        title="Headline: the best system per slice",
        columns=(
            "Market",
            "Slice",
            "Metric",
            "System",
            "Rate, %",
            "95% CI",
            "Number formatting, % of its errors",
            "Utterances",
            "Clusters",
            "Hours",
            "Flags",
        ),
        rows=tuple(rows),
        intro=(
            "The system shown for a slice is the one with the lowest error rate on that slice's"
            f" dev split; the numbers are its result on the {data.split} split. Picking the best"
            " on test would be selection on test. A market's slices are never pooled."
        ),
        notes=(
            "Number formatting: the share of the row's errors that are a number in digits on"
            " one side and in words on the other. The counter does not check that both sides"
            " name the same number.",
            *flag_notes(used),
            "FLEURS has no speaker IDs: its intervals resample sentences, and are probably a"
            " bit too narrow.",
            *slice_notes(data, noted),
        ),
    )


def by_system(data: Data) -> list[Table]:
    """Per market: every system's headline rate on every slice."""
    systems = data.systems()
    tables = []
    for market, specs in data.markets():
        rows, used = [], []
        for spec in specs:
            entries = [run.entry(spec.name) if run else None for run in map(data.run, systems)]
            first = next((entry for entry in entries if entry), None)
            if first is None:
                continue
            marks = flags(first, data.metrics.tallies)
            used += marks
            cells = [rate_ci(primary(entry)) if entry else NO_VALUE for entry in entries]
            rows.append((f"`{spec.name}`", metric_label(first), *cells, ", ".join(marks)))
        if rows:
            tables.append(
                Table(
                    title=f"{market.title}: every system",
                    columns=("Slice", "Metric", *systems, "Flags"),
                    rows=tuple(rows),
                    intro="Error rate in percent, with its 95% interval.",
                    notes=(*flag_notes(used), *slice_notes(data, specs)),
                )
            )
    return tables


# --- Two runs compared ---------------------------------------------------------------------


def _sides(data: Data, comparison: Mapping[str, Any]) -> tuple[Run, Run]:
    before = data.by_id(comparison["baseline"]["run_id"])
    after = data.by_id(comparison["candidate"]["run_id"])
    if before is None or after is None:
        raise ReportError("a comparison names a run that is not under results/")
    return before, after


def _ordered(data: Data, names: Sequence[str]) -> list[str]:
    """Slice names in the report's order: by market, then as the market lists them."""
    order = [spec.name for spec in data.reported()]
    return sorted(names, key=lambda name: order.index(name) if name in order else len(order))


def _paired_rows(
    data: Data, comparison: Mapping[str, Any], *, row_names: Sequence[str] | None = None
) -> tuple[list[tuple[str, ...]], bool]:
    """A comparison's rows for the report, and whether it carries the gate."""
    gated = bool(comparison["settings"]["gate"])
    out = []
    for name in _ordered(data, list(comparison["slices"])):
        entry = comparison["slices"][name]
        if entry["role"] != "reported":
            continue
        for item in entry["rows"]:
            wanted = item["role"] == "primary" if row_names is None else item["name"] in row_names
            if not wanted:
                continue
            low_n = entry["n"]["low_n"]
            settled = (
                "low-n: direction only" if low_n else ("yes" if item["excludes_zero"] else "no")
            )
            cells = [
                f"`{name}`",
                str(item["name"]),
                pct(item["baseline"]),
                pct(item["candidate"]),
                signed(item["delta"]["point"]),
                signed_span(item["delta"]["low"], item["delta"]["high"]),
                signed(item["relative"]["point"]),
                settled,
            ]
            if gated:
                # The gate reads the relative change's interval, so the table shows it.
                relative = item["relative"]
                cells.append(signed_span(relative["low"], relative["high"]))
                gate = entry.get("gate") if item["role"] == "primary" else None
                cells.append(gate["outcome"] if gate else NO_VALUE)
                settle = gate["clusters_to_settle"] if gate else None
                cells.append(f"about {count(settle)}" if settle else NO_VALUE)
            cells.append(clusters(entry["n"]))
            out.append(tuple(cells))
    return out, gated


PAIRED_COLUMNS = (
    "Slice",
    "Row",
    "Baseline, %",
    "Candidate, %",
    "Change, points",
    "95% CI",
    "Relative, %",
    "Separated from 0",
)


def _paired_table(
    data: Data,
    comparison: Mapping[str, Any],
    title: str,
    intro: str,
    *,
    row_names: Sequence[str] | None = None,
) -> Table | None:
    rows, gated = _paired_rows(data, comparison, row_names=row_names)
    if not rows:
        return None
    columns = [*PAIRED_COLUMNS]
    notes = [
        "Change: the candidate's rate less the baseline's, on the same recordings, with a"
        " paired bootstrap interval. Positive means the candidate makes more errors.",
        "Runs: baseline"
        f" `{comparison['baseline']['run_id']}`, candidate `{comparison['candidate']['run_id']}`.",
    ]
    if gated:
        margin = pct(comparison["settings"]["error_rate_margin"])
        columns += ["Relative, 95% CI", "Gate", "Clusters that would settle it"]
        notes += [
            f"Gate: PASS when the interval of the relative change rules out a regression beyond"
            f" {margin}%; FAIL when it excludes 0 on the worse side and the change is beyond"
            " that margin; INCONCLUSIVE otherwise, and for every `low-n` slice.",
            "The cluster counts are rough: they assume the observed change and spread hold.",
        ]
    shown = [name for name, entry in comparison["slices"].items() if entry["role"] == "reported"]
    notes += notes_for(data, shown)
    return Table(title, (*columns, "n"), tuple(rows), intro=intro, notes=tuple(notes))


def system_pairs(data: Data) -> list[Table]:
    """Each comparison of two systems on the report's split: small against large."""
    tables = []
    for comparison in data.comparisons:
        before, after = _sides(data, comparison)
        same_way = (before.lang, before.variant) == (after.lang, after.variant) == ("forced", None)
        if comparison["split"] != data.split or before.model == after.model or not same_way:
            continue
        table = _paired_table(
            data,
            comparison,
            f"{after.model} against {before.model}",
            f"What it costs, slice by slice, to run {after.model} in place of {before.model}.",
        )
        if table:
            tables.append(table)
    return tables


def forced_against_auto(data: Data) -> list[Table]:
    """A system told the language against the same system left to detect it."""
    tables = []
    for comparison in data.comparisons:
        before, after = _sides(data, comparison)
        if comparison["split"] != data.split or before.model != after.model:
            continue
        if (before.lang, after.lang) != ("forced", "auto"):
            continue
        table = _paired_table(
            data,
            comparison,
            f"{after.model}: language detected against language forced",
            "The baseline is told each slice's language; the candidate detects it. Every ASCEND"
            " slice is forced to Chinese, the English-tagged one included: the tag is a gold"
            " label a deployed system would not have.",
        )
        if table:
            tables.append(table)
        # Reported slices only, as in the paired table above: a supplement slice is never
        # reported on its own, and a comparability slice stays out of the main tables.
        reported = {spec.name for spec in data.reported()}
        detected = []
        for name in _ordered(data, [name for name in after.scores["slices"] if name in reported]):
            entry = after.entry(name)
            if entry and entry.get("detected"):
                total = sum(entry["detected"].values())
                found = sorted(entry["detected"].items(), key=lambda kv: (-kv[1], kv[0]))
                detected.append(
                    (
                        slice_cell(name, entry),
                        count(total),
                        ", ".join(f"{language} {share(n, total)}%" for language, n in found),
                    )
                )
        if detected:
            tables.append(
                Table(
                    title=f"{after.model}: the languages it detected",
                    columns=("Slice", "Recordings", "Detected"),
                    rows=tuple(detected),
                    notes=(
                        "A language detected for fewer than 10 of a slice's recordings is"
                        " counted under `other`. A withheld slice is not broken down.",
                        *low_n_note(detected),
                        *notes_for(data, (cells[0].split("`")[1] for cells in detected)),
                    ),
                )
            )
    return tables


def decoding(data: Data) -> list[Table]:
    """The decoding experiment on dev: a variant against greedy, with what each cost."""
    tables = []
    for comparison in data.comparisons:
        before, after = _sides(data, comparison)
        if before.model != after.model or before.variant == after.variant:
            continue
        names = [before.variant or "greedy", after.variant or "greedy"]
        table = _paired_table(
            data,
            comparison,
            f"{after.model}, {comparison['split']}: {names[1]} against {names[0]}",
            "Decoding is greedy for every system, because two of them can do nothing else."
            " This is what greedy gives up, measured on dev. A decoding variant never runs on"
            " test.",
            row_names=None,
        )
        if table is None:
            continue
        tables.append(table)
        cost = [
            (
                f"`{run.run_id}`",
                run.variant or "greedy",
                str(run.batch_size),
                *_speed_cells(run),
                count(run.totals["truncated"]),
            )
            for run in (before, after)
        ]
        tables.append(
            Table(
                title=f"{after.model}: what each decoding cost",
                columns=(
                    "Run",
                    "Decoding",
                    "Batch",
                    "Wall-clock",
                    "RTFx",
                    "Peak VRAM, MiB (allocated / reserved)",
                    "Hypotheses at the token limit",
                ),
                rows=tuple(cost),
                notes=(
                    "A hypothesis at the token limit is a repetition loop. The fallback"
                    " heuristics that usually break such loops are off for every run.",
                ),
            )
        )
    return tables


# --- English as the yardstick ----------------------------------------------------------------

# The English slice that a market's slice is set beside, by the market slice's source.
CONTROLS = {"fleurs": "en/fleurs", "speech_massive": "en/slurp/native"}


def gap_to_english(data: Data) -> Table | None:
    """Each word-scored market slice beside the English control from the same kind of
    source, both as written."""
    rows, shown = [], []
    for spec in data.reported():
        control = CONTROLS.get(spec.source)
        if control is None or spec.language == "en" or spec.metric != "wer" or spec.withheld:
            continue
        for model in data.systems():
            run = data.run(model)
            entry, english = (run.entry(spec.name), run.entry(control)) if run else (None, None)
            if not entry or not english:
                continue
            ours, theirs = number_rows(entry)[0], number_rows(english)[0]
            gap = None
            if ours["rate"] is not None and theirs["rate"] is not None:
                gap = ours["rate"] - theirs["rate"]
            shown += [spec.name, control]
            rows.append(
                (
                    slice_cell(spec.name, entry),
                    slice_cell(control, english),
                    model,
                    rate_ci(ours),
                    rate_ci(theirs),
                    signed(gap),
                )
            )
    if not rows:
        return None
    return Table(
        title="The gap to English, as written",
        columns=(
            "Slice",
            "English control",
            "System",
            "Slice WER, %",
            "English WER, %",
            "Difference, points",
        ),
        rows=tuple(rows),
        intro=(
            "Word error rates only, and both sides as written: no number step on either, so"
            " that a language with a step is not set beside one without. A read-speech slice"
            " stands beside English FLEURS, and an assistant slice beside SLURP's native"
            " speakers."
        ),
        notes=(
            "The two slices hold different recordings and different speakers, so the"
            " difference has no paired interval. Each rate has its own.",
            "Japanese, Korean and Chinese are scored by character. A character error rate and"
            " a word error rate count different things, so no gap is computed for them.",
            "SLURP was recorded on one headset setup, and Speech-MASSIVE on crowd workers' own"
            " devices.",
            *low_n_note(rows),
            *notes_for(data, shown),
        ),
    )


# --- Japanese --------------------------------------------------------------------------------


def japanese(data: Data) -> Table | None:
    rows = []
    for spec in data.reported():
        if spec.language != "ja":
            continue
        for model in data.systems():
            run = data.run(model)
            entry = run.entry(spec.name) if run else None
            if entry:
                reading = row(entry, f"reading_{entry['metric']}")
                rows.append(
                    (slice_cell(spec.name, entry), model, rate_ci(primary(entry)), rate_ci(reading))
                )
    if not rows:
        return None
    return Table(
        title="Japanese: surface and reading-level CER",
        columns=("Slice", "System", "CER, %", "Reading-level CER, %"),
        rows=tuple(rows),
        intro=(
            "Reading-level CER counts both sides as kana readings, which takes out the"
            " difference between kanji and kana spellings of the same word."
        ),
        notes=(
            "The readings are machine-made (fugashi with unidic-lite), one per word, and"
            " sometimes wrong for names and numbers. A digit has no reading.",
            *low_n_note(rows),
            *notes_for(data, (spec.name for spec in data.reported() if spec.language == "ja")),
        ),
    )


# --- Code-switching --------------------------------------------------------------------------


def code_switching(data: Data) -> Table | None:
    rows = []
    runs = [run for run in data.runs if run.split == data.split]
    order = list(data.models.models)
    for run in sorted(runs, key=lambda run: (order.index(run.model), run.lang)):
        for name, entry in run.scores["slices"].items():
            parts = entry.get("codeswitch")
            if not parts or entry["role"] != "reported":
                continue
            rows.append(
                (
                    slice_cell(name, entry),
                    run.model,
                    run.lang,
                    rate_ci(primary(entry)),
                    share(parts["cjk_errors"], parts["cjk_tokens"]),
                    share(parts["latin_errors"], parts["latin_tokens"]),
                    share(parts["switch_errors"], parts["switch_tokens"]),
                    count(parts["cross_script_subs"]),
                )
            )
    if not rows:
        return None
    return Table(
        title="Code-switching: where the errors are",
        columns=(
            "Slice",
            "System",
            "Language",
            "MER, %",
            "Chinese characters: errors per 100",
            "Latin-script words: errors per 100",
            "Tokens at a switch: errors per 100",
            "Substitutions across scripts",
        ),
        rows=tuple(rows),
        intro=(
            "Mixed utterances only. A token is one Chinese character or one Latin-script word."
            " Each column is the errors of one kind over 100 reference tokens of that kind: a"
            " substitution or a deletion belongs to the script of the reference token, an"
            " insertion to the script of what was inserted. A switch is a place where a"
            " Chinese character and a Latin-script word stand side by side; its errors are"
            " those on the two tokens and the insertions between them."
        ),
        notes=(
            *low_n_note(rows),
            *notes_for(data, (cells[0].split("`")[1] for cells in rows)),
        ),
    )


def by_duration(data: Data) -> list[Table]:
    """The ASCEND slices by the recording's length (short utterances)."""
    tables = []
    for spec in data.reported():
        if spec.source != "ascend":
            continue
        rows, labels, sizes, shown = [], None, None, None
        for model in data.systems():
            run = data.run(model)
            entry = run.entry(spec.name) if run else None
            buckets = entry.get("duration_buckets") if entry else None
            if not entry or not buckets:
                continue
            # The sizes and the metric come from the first system that has the slice: a
            # later system without it must not take the table away.
            if labels is None:
                labels, shown = list(buckets), entry
                sizes = [count(bucket["utterances"]) for bucket in buckets.values()]
            if list(buckets) != labels:
                raise ReportError(f"{spec.name}: two runs cut its durations differently")
            rows.append((model, *(pct(bucket["rate"]) for bucket in buckets.values())))
        if rows and labels and sizes and shown:
            tables.append(
                Table(
                    title=f"`{spec.name}` by the recording's length",
                    columns=("System", *(f"{label} s" for label in labels)),
                    rows=(*rows, ("Recordings", *sizes)),
                    intro=f"{metric_label(shown)} in percent. ASCEND's turns are short.",
                    notes=(
                        "A bucket rests on at least 10 recordings; a smaller one is merged"
                        " with its neighbour.",
                        *([FLAG_NOTES[LOW_N]] if shown["n"]["low_n"] else []),
                        *notes_for(data, [spec.name]),
                    ),
                )
            )
    return tables


# --- Normalization ---------------------------------------------------------------------------

VARIANTS = {
    "no_script_fold": "without the fold of Traditional into Simplified",
    "no_diacritics": "without diacritics",
    "no_number_step": "without the number step",
    "number_step": "with the number step",
    "parentheses_keep": "with the words in parentheses kept",
    "parentheses_drop": "with the words in parentheses dropped",
    "parentheses_keep_cjk": "with parentheses in Chinese characters kept and Latin-script ones"
    " dropped",
    "parentheses_keep_latin": "with Latin-script parentheses kept and ones in Chinese characters"
    " dropped",
}


def sensitivity(data: Data) -> list[Table]:
    """What another normalization choice would have given, for the headline system."""
    found: dict[str, list[tuple[str, ...]]] = {suffix: [] for suffix in VARIANTS}
    names: dict[str, list[str]] = {suffix: [] for suffix in VARIANTS}
    unchanged: dict[str, int] = dict.fromkeys(VARIANTS, 0)
    for spec in data.reported():
        model = data.headline_system(spec.name)
        run = data.run(model) if model else None
        entry = run.entry(spec.name) if run else None
        if not entry or not model:
            continue
        head = primary(entry)
        for suffix in VARIANTS:
            other = row(entry, f"{entry['metric']}_{suffix}")
            if other is None:
                continue
            same = all(other[key] == head[key] for key in ("hits", "subs", "dels", "ins"))
            if same:
                unchanged[suffix] += 1
                continue
            gap = None
            if other["rate"] is not None and head["rate"] is not None:
                gap = other["rate"] - head["rate"]
            names[suffix].append(spec.name)
            found[suffix].append(
                (slice_cell(spec.name, entry), model, rate_ci(head), rate_ci(other), signed(gap))
            )
    tables = []
    for suffix, rows in found.items():
        if rows:
            tables.append(
                Table(
                    title=f"Sensitivity: {VARIANTS[suffix]}",
                    columns=(
                        "Slice",
                        "System",
                        "Headline, %",
                        "The other way, %",
                        "Difference, points",
                    ),
                    rows=tuple(rows),
                    notes=(
                        f"{unchanged[suffix]} more slice(s) have this row with the headline's"
                        " own counts: the choice changes nothing there.",
                        *low_n_note(rows),
                        *notes_for(data, names[suffix]),
                    ),
                )
            )
    return tables


def number_counter(data: Data) -> Table | None:
    """How much of each slice's error is number formatting, as written and with the step."""
    rows = []
    for spec in data.reported():
        model = data.headline_system(spec.name)
        run = data.run(model) if model else None
        entry = run.entry(spec.name) if run else None
        if not entry or not model:
            continue
        plain, stepped = number_rows(entry)
        cells = [
            slice_cell(spec.name, entry),
            model,
            str(primary(entry)["numbers"]).replace("_", " "),
            count(errors(plain)),
            count(plain["digit_errors"]),
            share(plain["digit_errors"], errors(plain)),
        ]
        if stepped is None:
            cells += ["no step", NO_VALUE, NO_VALUE]
        else:
            cells += [
                count(errors(stepped)),
                count(stepped["digit_errors"]),
                share(stepped["digit_errors"], errors(stepped)),
            ]
        rows.append(tuple(cells))
    if not rows:
        return None
    return Table(
        title="Numbers: digits against words",
        columns=(
            "Slice",
            "System",
            "Headline numbers",
            "As written: errors",
            "As written: digits against words",
            "As written: %",
            "With the step: errors",
            "With the step: digits against words",
            "With the step: %",
        ),
        rows=tuple(rows),
        intro=(
            "An error counts here when one side of it is only digits and the other has none."
            " The counter does not check that both sides name the same number: with the step"
            " applied, most of what it still finds is a homophone of a number, a number the"
            " step does not cover, or a wrong number."
        ),
        notes=(
            *low_n_note(rows),
            *notes_for(data, (cells[0].split("`")[1] for cells in rows)),
        ),
    )


# --- Speech-MASSIVE's flags ------------------------------------------------------------------


def _flag_cell(item: Mapping[str, Any]) -> str:
    if "omitted" in item:
        return f"{NO_VALUE} ({item['omitted']})"
    return f"{rate_ci(item['row'])}, n = {count(item['n']['utterances'])}"


def flag_rows(data: Data) -> Table | None:
    rows = []
    for spec in data.reported():
        for model in data.systems():
            run = data.run(model)
            entry = run.entry(spec.name) if run else None
            extra = entry.get("flag_rows") if entry else None
            if entry and extra:
                rows.append(
                    (
                        slice_cell(spec.name, entry),
                        model,
                        f"{rate_ci(primary(entry))}, n = {count(entry['n']['utterances'])}",
                        _flag_cell(extra["without_transcript_reported"]),
                        _flag_cell(extra["with_unvalidated"]),
                    )
                )
    if not rows:
        return None
    return Table(
        title="Speech-MASSIVE: what its two flags change",
        columns=(
            "Slice",
            "System",
            "Headline, %",
            "Without the recordings whose transcript was reported, %",
            "With the recordings whose audio was not validated, %",
        ),
        rows=tuple(rows),
        intro=(
            "A reported transcript means a speaker found the text itself wrong; the recording"
            " still says what the text says, so it stays in the headline. Unvalidated audio may"
            " not match the text, so it is left out. Each market shows what the other choice"
            " would have given."
        ),
        notes=(
            *low_n_note(rows),
            *notes_for(data, (cells[0].split("`")[1] for cells in rows)),
        ),
    )


# --- Speed -----------------------------------------------------------------------------------


def _speed_cells(run: Run) -> tuple[str, str, str]:
    """Wall-clock, RTFx and peak memory. A time is quoted only from a run with nothing
    against it: `totals.speed_caveats` is an empty list."""
    totals = run.totals
    vram = totals.get("vram")
    memory = NO_VALUE
    if vram:
        memory = f"{count(vram['allocated_mib'])} / {count(vram['reserved_mib'])}"
    if totals.get("speed_caveats") != []:
        return "not quotable", "not quotable", memory
    rtfx = NO_VALUE if totals["rtfx"] is None else f"{totals['rtfx']:.0f}"
    return clock(totals["wall_s"]), rtfx, memory


def speed(data: Data) -> Table | None:
    order = list(data.models.models)
    runs = sorted(data.runs, key=lambda run: (order.index(run.model), run.split, run.lang))
    rows, caveats = [], []
    for run in runs:
        totals = run.totals
        rows.append(
            (
                run.model,
                run.split,
                run.lang,
                count(totals["recordings"]),
                f"{totals['audio_s'] / 3600:.2f}",
                *_speed_cells(run),
                str(run.batch_size),
                f"`{run.run_id}`",
            )
        )
        if totals.get("speed_caveats"):
            caveats.append(f"`{run.run_id}`: {'; '.join(totals['speed_caveats'])}")
        elif totals.get("speed_caveats") is None:
            caveats.append(f"`{run.run_id}`: its speed was not judged")
    if not rows:
        return None
    return Table(
        title="Speed and memory",
        columns=(
            "System",
            "Split",
            "Language",
            "Recordings",
            "Audio, h",
            "Wall-clock",
            "RTFx",
            "Peak VRAM, MiB (allocated / reserved)",
            "Batch",
            "Run",
        ),
        rows=tuple(rows),
        intro=(
            "One RTX 4090. Wall-clock covers every session of a run, loading included; RTFx is"
            " audio time over model time. A time is quoted only from a run that had the GPU to"
            " itself at its start and at its end."
        ),
        notes=tuple(caveats),
    )


# --- The sanity check ------------------------------------------------------------------------


def as_printed(percent: float, printed: str | None = None) -> str:
    """A published rate with the decimals its source printed: 15.0, 6.1, 4.08. A number
    alone can't say that its source printed a final zero (5.20), so an entry whose source
    did gives the text itself as `printed`."""
    if printed is not None:
        return printed
    text = f"{percent:.2f}"
    return text[:-1] if text.endswith("0") else text


def our_decoding(decoding_config: DecodingConfig) -> str:
    beams = "greedy" if decoding_config.num_beams == 1 else f"beam {decoding_config.num_beams}"
    return (
        f"{beams}, language forced, no timestamps, no temperature fallback and none of Whisper's"
        f" thresholds, at most {decoding_config.max_new_tokens} new tokens"
    )


def sanity(data: Data) -> Table | None:
    """Ours beside what others published for the same system, each with how it was decoded
    and scored. A rate more than twice or less than half the published one needs its entry
    to say why, in `beyond_twofold`: the report is not built without that. A `note` about
    something else that differs does not count as the explanation."""
    rows, shown = [], []
    for item in data.published.published:
        run = data.run(item.system)
        entry = run.entry(item.slice) if run else None
        ours = row(entry, item.row) if entry else None
        if entry is None or ours is None or ours["rate"] is None:
            continue
        ratio = 100 * ours["rate"] / item.percent if item.percent else None
        far = ratio is not None and not 1 / EXPLAIN_BEYOND <= ratio <= EXPLAIN_BEYOND
        if far and not item.beyond_twofold:
            raise ReportError(
                f"{item.system} on {item.slice}: ours is {ratio:.2f} times the published rate,"
                " and its entry in configs/published.yaml has no `beyond_twofold` that explains"
                " it"
            )
        said = [text for text in (item.note, item.beyond_twofold) if text]
        shown.append(item.slice)
        rows.append(
            (
                item.system,
                slice_cell(item.slice, entry),
                as_printed(item.percent, item.printed) + (f" ({item.whose})" if item.whose else ""),
                f"{rate_ci(ours)} `{item.row}`",
                NO_VALUE if ratio is None else f"{ratio:.2f}" + (" **" if far else ""),
                item.decoding,
                item.normalizer,
                f"[{item.source}]({item.url})" + (". " + " ".join(said) if said else ""),
            )
        )
    if not rows:
        return None
    return Table(
        title="Sanity check against published numbers",
        columns=(
            "System",
            "Slice",
            "Published, %",
            "Ours, %",
            "Ours over published",
            "The source's decoding",
            "The source's normalizer",
            "Source and what else differs",
        ),
        rows=tuple(rows),
        intro=(
            "The published rates are typed into `configs/published.yaml` with their sources;"
            " they are the only numbers in this report that this repo did not compute. Ours:"
            f" {our_decoding(data.models.decoding)}. The row of ours that is shown is the one"
            " scored most like the source. A published rate with a system's name in brackets"
            " is that other system's on the same test set: a reference point, not a check on"
            " our run."
        ),
        notes=(
            f"`**`: more than {EXPLAIN_BEYOND:g} times the published rate, or less than"
            f" 1/{EXPLAIN_BEYOND:g} of it. The last column says why.",
            *low_n_note(cells[1:] for cells in rows),
            *notes_for(data, shown),
        ),
    )


# --- The rules and the systems ---------------------------------------------------------------


def _answers(tally: Tally | None) -> str:
    if tally is None:
        return "not judged"
    return f"{tally.yes} yes, {tally.no} no, {tally.unclear} unclear"


def _heard(tallies: Tallies, language: str) -> str:
    """What was heard for a language's parentheses: one tally, or for a language judged by
    what the parentheses hold, one per kind."""
    by_script = tallies.parentheses_by_script.get(language)
    if by_script is None:
        return _answers(tallies.parentheses.get(language))
    return (
        f"in Chinese characters: {_answers(by_script.cjk)}; in Latin script:"
        f" {_answers(by_script.latin)}"
    )


def rules(data: Data) -> Table | None:
    languages = sorted({spec.language for spec in data.reported()})
    if not languages:
        return None
    metrics = data.metrics
    rows = []
    for language in languages:
        numbers = metrics.numbers.get(language)
        rows.append(
            (
                language,
                metrics.parentheses.get(language, "not frozen (drop)").replace("_", " "),
                _heard(metrics.tallies, language),
                (numbers or "not frozen").replace("_", " "),
                _answers(metrics.tallies.numbers.get(language))
                if language in NUMBER_STEPS
                else "no number step",
            )
        )
    return Table(
        title="The normalization rules, and what each was frozen from",
        columns=(
            "Language",
            "Words in parentheses",
            "Clips heard on dev",
            "Numbers",
            "Number pairs read on dev",
        ),
        rows=tuple(rows),
        intro=(
            "A rule is frozen per language from what a person heard or read on dev, never from"
            " which variant gives the lower error rate, and it is the same for every system."
            " The other variant is in the sensitivity tables."
        ),
        notes=(
            "Parentheses: kept when the words were said in more than half of the clips judged"
            " yes or no, with at least 10 judged; dropped otherwise, and when under 10 were"
            " judged. Chinese is judged twice, by what the parentheses hold, because a phrase"
            " in Chinese characters is mostly read aloud and a Latin-script gloss mostly"
            " skipped: `keep cjk` keeps the first kind and drops the second.",
            "Numbers: normalized when at least 10 pairs were judged and at most 1 in 20 of"
            " them was not the same number; as written otherwise, and where there is no step.",
        ),
    )


def systems(data: Data) -> Table | None:
    rows = []
    for model in data.systems():
        run = data.run(model)
        spec = data.models.models[model]
        if run is None:
            continue
        rows.append(
            (
                model,
                f"`{getattr(spec, 'repo_id', NO_VALUE)}`",
                str(getattr(spec, "dtype", NO_VALUE)),
                str(run.batch_size),
                f"`{run.run_id}`",
                data.note(model) or "",
            )
        )
    if not rows:
        return None
    return Table(
        title="The systems",
        columns=("System", "Model", "Precision", "Batch", f"The {data.split} run", "Note"),
        rows=tuple(rows),
        intro=f"Decoding, for every system: {our_decoding(data.models.decoding)}.",
        notes=(
            "Newer models may have seen public test sets in training. Nothing here can rule"
            " that out.",
        ),
    )
