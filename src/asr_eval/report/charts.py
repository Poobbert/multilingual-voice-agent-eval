"""The report's figures, written directly as SVG.

No plotting library: the same data gives the same bytes on any machine, and the files are
small enough to read in a diff. Every figure draws numbers that a table of the report
also holds, so nothing has to be read off a chart.

**Form.** Rates differ in unit from market to market (WER, CER, MER) and markets hold
different recordings, so no figure puts two markets on one axis: each market is a panel
with its own scale. A row is a slice. A dot is a rate or a change, with its 95% interval
as a line through it.

**Color** does one job per figure, with the reference palette of the dataviz method:

- emphasis: the one series that is the point in blue, the others in gray;
- two shades of that blue for "before and after" (as written, with the number step).

A `low-n` slice is drawn hollow, so the mark itself says that its interval can't be
trusted. Text is never in a series color. The palette was checked with the method's
validator for the light and the dark surface; a figure follows the reader's color scheme.
"""

import html
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from asr_eval.report.build import Figure
from asr_eval.report.data import Data, errors, number_rows, primary

WIDTH = 860
GUTTER = 250  # the column of row labels
VALUES = 64  # the column of printed values, right of the plot
ROW = 20
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# Light values, then dark: surface, inks, grid and axis, the blue and its lighter shade.
STYLE = """
.viz { font-family: FONT; font-size: 12px; }
.surface { fill: #fcfcfb; }
.ink { fill: #0b0b0b; }
.ink2 { fill: #52514e; }
.muted { fill: #898781; }
.grid { stroke: #e1e0d9; stroke-width: 1; }
.axis { stroke: #c3c2b7; stroke-width: 1; }
.accent { fill: #2a78d6; stroke: #fcfcfb; stroke-width: 2; }
.accent-line { stroke: #2a78d6; stroke-width: 2; stroke-linecap: round; }
.before { fill: #86b6ef; stroke: #fcfcfb; stroke-width: 2; }
.context { fill: #898781; stroke: #fcfcfb; stroke-width: 2; }
.context-line { stroke: #898781; stroke-width: 2; stroke-linecap: round; }
.link { stroke: #c3c2b7; stroke-width: 2; stroke-linecap: round; }
.hollow { fill: #fcfcfb; stroke-width: 2; }
.hollow.accent { stroke: #2a78d6; }
.hollow.context { stroke: #898781; }
.hollow.before { stroke: #86b6ef; }
@media (prefers-color-scheme: dark) {
  .surface { fill: #1a1a19; }
  .ink { fill: #f0efec; }
  .ink2 { fill: #c3c2b7; }
  .grid { stroke: #2c2c2a; }
  .axis { stroke: #383835; }
  .accent { fill: #3987e5; stroke: #1a1a19; }
  .accent-line { stroke: #3987e5; }
  .before { fill: #184f95; stroke: #1a1a19; }
  .context { stroke: #1a1a19; }
  .link { stroke: #383835; }
  .hollow { fill: #1a1a19; }
  .hollow.accent { stroke: #3987e5; }
  .hollow.context { stroke: #898781; }
  .hollow.before { stroke: #184f95; }
}
""".replace("FONT", FONT)

Kind = Literal["accent", "context", "before"]


@dataclass(frozen=True)
class Mark:
    """A dot at `value`, with its interval as a line when it has one."""

    value: float
    kind: Kind = "accent"
    low: float | None = None
    high: float | None = None
    hollow: bool = False  # a low-n slice: the interval is not to be trusted


@dataclass(frozen=True)
class Line:
    """One row of a panel: a label, its marks, and a value printed at the right."""

    label: str
    marks: Sequence[Mark]
    shown: str = ""
    link: bool = False  # join the first and the last mark: before and after


@dataclass(frozen=True)
class Panel:
    title: str
    lines: Sequence[Line]


def num(value: float) -> str:
    """A coordinate, to a tenth of a pixel: enough to draw, and stable to print."""
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def text(
    x: float, y: float, content: str, cls: str = "ink2", anchor: str = "start", **more: str
) -> str:
    extra = "".join(f' {key.replace("_", "-")}="{value}"' for key, value in more.items())
    return (
        f'<text x="{num(x)}" y="{num(y)}" class="{cls}" text-anchor="{anchor}"{extra}>'
        f"{html.escape(content)}</text>"
    )


def ticks(low: float, high: float) -> list[float]:
    """At most six round ticks that cover low to high. Values are in percent. A panel
    whose values are all the same (every share 0) still gets an axis one unit long."""
    if high <= low:
        high = low + 1.0
    extent = high - low
    step = 10 ** math.floor(math.log10(extent / 4))
    for factor in (1, 2, 2.5, 5, 10):
        if extent / (step * factor) <= 5:
            step *= factor
            break
    first = math.floor(low / step) * step
    count = math.ceil((high - first) / step - 1e-9)
    return [round(first + index * step, 6) for index in range(count + 1)]


def tick_label(value: float) -> str:
    return f"{value:g}"


@dataclass(frozen=True)
class Scale:
    """Percent to pixels, over the plot's width."""

    low: float
    high: float
    left: float
    right: float

    def x(self, value: float) -> float:
        share = (value - self.low) / (self.high - self.low)
        return self.left + share * (self.right - self.left)


def scale_for(
    panels: Sequence[Panel], left: float, right: float, zero: bool
) -> tuple[Scale, list[float]]:
    """A scale that holds every mark and interval of the panels, on round ticks. It
    starts at 0 for rates; with `zero` it is a scale of changes and holds 0 somewhere."""
    values = [0.0]
    for panel in panels:
        for line in panel.lines:
            for mark in line.marks:
                values += [v for v in (mark.value, mark.low, mark.high) if v is not None]
    found = ticks(min(values) if zero else 0.0, max(values))
    return Scale(found[0], found[-1], left, right), found


def draw_mark(scale: Scale, y: float, mark: Mark) -> list[str]:
    out = []
    if mark.low is not None and mark.high is not None:
        out.append(
            f'<line x1="{num(scale.x(mark.low))}" y1="{num(y)}" x2="{num(scale.x(mark.high))}"'
            f' y2="{num(y)}" class="{mark.kind}-line"/>'
        )
    cls = f"hollow {mark.kind}" if mark.hollow else mark.kind
    radius = 5 if mark.kind == "accent" and not mark.hollow else 4
    out.append(
        f'<circle cx="{num(scale.x(mark.value))}" cy="{num(y)}" r="{radius}" class="{cls}"/>'
    )
    return out


def draw_panel(
    panel: Panel, top: float, scale: Scale, found: Sequence[float], *, zero: bool
) -> tuple[list[str], float]:
    """A panel's title, grid, rows and tick labels, from `top` down. Returns the SVG and
    where the panel ends."""
    out = [text(0, top + 12, panel.title, "ink", font_weight="600")]
    first = top + 24
    bottom = first + ROW * len(panel.lines)
    for tick in found:
        cls = "axis" if (zero and tick == 0) or (not zero and tick == found[0]) else "grid"
        out.append(
            f'<line x1="{num(scale.x(tick))}" y1="{num(first - 4)}" x2="{num(scale.x(tick))}"'
            f' y2="{num(bottom + 2)}" class="{cls}"/>'
        )
        out.append(
            text(scale.x(tick), bottom + 15, tick_label(tick), "muted", "middle", font_size="11")
        )
    for index, line in enumerate(panel.lines):
        y = first + ROW * index + ROW / 2
        out.append(text(GUTTER - 12, y + 4, line.label, "ink2", "end"))
        if line.link and len(line.marks) > 1:
            ends = sorted(scale.x(mark.value) for mark in (line.marks[0], line.marks[-1]))
            out.append(
                f'<line x1="{num(ends[0])}" y1="{num(y)}" x2="{num(ends[1])}" y2="{num(y)}"'
                ' class="link"/>'
            )
        # Context first, so that the mark that is the point lies on top.
        for mark in sorted(line.marks, key=lambda mark: mark.kind == "accent"):
            out += draw_mark(scale, y, mark)
        if line.shown:
            out.append(text(scale.right + VALUES, y + 4, line.shown, "ink2", "end"))
    return out, bottom + 22


def legend(items: Sequence[tuple[Mark, str]], top: float) -> tuple[list[str], float]:
    """A row of keys: a mark as it is drawn, and what it stands for."""
    out = []
    x = 0.0
    for mark, label in items:
        key = Scale(0, 1, x + 6, x + 30)
        sample = Mark(0.5, mark.kind, 0.0 if mark.low is not None else None,
                      1.0 if mark.low is not None else None, mark.hollow)  # fmt: skip
        out += draw_mark(key, top + 8, sample)
        out.append(text(x + 38, top + 12, label, "ink2"))
        x += 38 + 6.4 * len(label) + 22
    return out, top + 28


def figure_svg(
    panels: Sequence[Panel],
    *,
    title: str,
    description: str,
    keys: Sequence[tuple[Mark, str]],
    unit: str,
    zero: bool = False,
    shared: bool = False,
) -> str:
    """Panels stacked down the page, each with its own scale unless `shared`."""
    left, right = GUTTER, WIDTH - VALUES - 8
    body, y = legend(keys, 6)
    body.append(text(WIDTH, 18, f"Scale: {unit}", "muted", "end", font_size="11"))
    y += 6
    together = scale_for(panels, left, right, zero) if shared else None
    for panel in panels:
        scale, found = together or scale_for([panel], left, right, zero)
        drawn, y = draw_panel(panel, y, scale, found, zero=zero)
        body += drawn
        y += 10
    height = math.ceil(y)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH + 24} {height + 12}"'
        f' width="{WIDTH + 24}" height="{height + 12}" role="img" class="viz">\n'
        f"<title>{html.escape(title)}</title>\n<desc>{html.escape(description)}</desc>\n"
        f"<style>{STYLE}</style>\n"
        f'<rect width="{WIDTH + 24}" height="{height + 12}" class="surface"/>\n'
        '<g transform="translate(12 6)">\n' + "\n".join(body) + "\n</g>\n</svg>\n"
    )


# --- The figures ------------------------------------------------------------------------------


def _percent(value: float | None) -> float | None:
    return None if value is None else 100 * value


def headline(data: Data) -> Figure | None:
    """Per market, every slice: the system that was best on dev with its interval, and
    the other systems as gray dots."""
    panels = []
    for market, specs in data.markets():
        # A market whose slices are scored in different units gets a panel per unit: a
        # character error rate and a word error rate are never set on one axis.
        by_metric: dict[str, list[Line]] = {}
        for spec in specs:
            lines = by_metric.setdefault(spec.metric, [])
            best = data.headline_system(spec.name)
            marks, shown = [], ""
            for model in data.systems():
                run = data.run(model)
                entry = run.entry(spec.name) if run else None
                if entry is None or primary(entry)["rate"] is None:
                    continue
                head = primary(entry)
                if model == best:
                    marks.append(
                        Mark(
                            100 * head["rate"],
                            "accent",
                            _percent(head["low"]),
                            _percent(head["high"]),
                            entry["n"]["low_n"],
                        )
                    )
                    shown = f"{100 * head['rate']:.1f}"
                else:
                    marks.append(Mark(100 * head["rate"], "context"))
            if marks:
                lines.append(Line(f"{spec.name} · {spec.metric.upper()}", marks, shown))
        filled = {metric: lines for metric, lines in by_metric.items() if lines}
        for metric, lines in filled.items():
            title = market.title if len(filled) == 1 else f"{market.title}, {metric.upper()}"
            panels.append(Panel(title, lines))
    if not panels:
        return None
    caption = (
        f"Error rate by slice on the {data.split} split, one panel per market and unit, each on"
        " its own scale: markets hold different recordings and are not ranked against each"
        " other, and a character rate is never set beside a word rate. Blue:"
        " the system that was best on the slice's dev split, with its 95% interval and its rate"
        " printed at the right. Gray: the other systems. Hollow: a low-n slice."
    )
    svg = figure_svg(
        panels,
        title="Error rate by slice, market by market",
        description=caption,
        keys=(
            (Mark(0, "accent", 0, 0), "best system on dev, 95% interval"),
            (Mark(0, "context"), "the other systems"),
            (Mark(0, "accent", 0, 0, hollow=True), "low-n: direction only"),
        ),
        unit="%",
    )
    return Figure("headline", caption, svg)


def spanish(data: Data) -> Figure | None:
    """Spanish by accent, country and source: one panel per system, on one scale."""
    market = next((m for m, _ in data.markets() if m.title == "Spanish"), None)
    if market is None:
        return None
    specs = next(specs for found, specs in data.markets() if found is market)
    panels = []
    for model in data.systems():
        run = data.run(model)
        lines = []
        for spec in specs:
            entry = run.entry(spec.name) if run else None
            if entry is None or primary(entry)["rate"] is None:
                continue
            head = primary(entry)
            mark = Mark(100 * head["rate"], "accent", _percent(head["low"]),
                        _percent(head["high"]), entry["n"]["low_n"])  # fmt: skip
            lines.append(Line(spec.name, [mark], f"{100 * head['rate']:.1f}"))
        if lines:
            panels.append(Panel(model, lines))
    if not panels:
        return None
    caption = (
        f"Spanish WER on the {data.split} split by slice, one panel per system, all on one"
        " scale, with 95% intervals. Speech-MASSIVE is Spain-Spanish wording read mostly by"
        " speakers born elsewhere; its two birthplace slices say where a speaker was born, not"
        " how they sound. Hollow: a low-n slice (the OpenSLR countries have 10 speakers each)."
    )
    svg = figure_svg(
        panels,
        title="Spanish word error rate by slice and system",
        description=caption,
        keys=(
            (Mark(0, "accent", 0, 0), "WER, 95% interval"),
            (Mark(0, "accent", 0, 0, hollow=True), "low-n: direction only"),
        ),
        unit="% WER",
        shared=True,
    )
    return Figure("spanish", caption, svg)


def pairs(data: Data) -> Figure | None:
    """The first comparison of two systems on the report's split: the relative change per
    slice with its paired interval, one panel per market."""
    for comparison in data.comparisons:
        before = data.by_id(comparison["baseline"]["run_id"])
        after = data.by_id(comparison["candidate"]["run_id"])
        if before is None or after is None or comparison["split"] != data.split:
            continue
        same_way = (before.lang, before.variant) == (after.lang, after.variant) == ("forced", None)
        if before.model == after.model or not same_way:
            continue
        panels = []
        for market, specs in data.markets():
            lines = []
            for spec in specs:
                entry = comparison["slices"].get(spec.name)
                if entry is None or entry["role"] != "reported":
                    continue
                row = entry["rows"][0]
                change = row["relative"]
                if change["point"] is None:
                    continue
                low_n = entry["n"]["low_n"]
                # The interval drawn is the relative change's, so the colour reads that
                # one, not the absolute change's `excludes_zero`.
                ends = change["low"], change["high"]
                apart = None not in ends and (ends[0] > 0 or ends[1] < 0)
                settled = apart and not low_n
                mark = Mark(100 * change["point"], "accent" if settled else "context",
                            _percent(change["low"]), _percent(change["high"]), low_n)  # fmt: skip
                lines.append(Line(spec.name, [mark], f"{100 * change['point']:+.0f}"))
            if lines:
                panels.append(Panel(market.title, lines))
        if not panels:
            continue
        caption = (
            f"{after.model} against {before.model} on the {data.split} split: the relative"
            " change in error rate per slice, on the same recordings, with its paired 95%"
            f" interval. Right of 0, {after.model} makes more errors. Blue: the interval"
            " excludes 0. Gray: it does not, or the slice is low-n (hollow)."
        )
        svg = figure_svg(
            panels,
            title=f"{after.model} against {before.model}: relative change in error rate",
            description=caption,
            keys=(
                (Mark(0, "accent", 0, 0), "interval excludes 0"),
                (Mark(0, "context", 0, 0), "not separated from 0"),
                (Mark(0, "context", 0, 0, hollow=True), "low-n: direction only"),
            ),
            unit="% change",
            zero=True,
        )
        return Figure("pairs", caption, svg)
    return None


def numbers(data: Data) -> Figure | None:
    """How much of each slice's error is number formatting: as written, and with the
    language's number step where it has one."""
    panels = []
    for market, specs in data.markets():
        lines = []
        for spec in specs:
            model = data.headline_system(spec.name)
            run = data.run(model) if model else None
            entry = run.entry(spec.name) if run else None
            if entry is None:
                continue
            plain, stepped = number_rows(entry)
            if not errors(plain):
                continue
            hollow = bool(entry["n"]["low_n"])
            marks = [Mark(100 * plain["digit_errors"] / errors(plain), "before", hollow=hollow)]
            shown = "no step"
            if stepped is not None and errors(stepped):
                share = 100 * stepped["digit_errors"] / errors(stepped)
                marks.append(Mark(share, "accent", hollow=hollow))
                shown = f"{marks[0].value:.0f} → {share:.0f}"
            lines.append(Line(spec.name, marks, shown, link=True))
        if lines:
            panels.append(Panel(market.title, lines))
    if not panels:
        return None
    caption = (
        f"The share of each slice's errors on the {data.split} split that are a number in"
        " digits on one side and in words on the other, for the system shown in the headline"
        " table, one panel per market, each on its own scale. Light: as written. Dark: with"
        " the language's number step. Hollow: a low-n slice. Korean and mixed Mandarin–English"
        " have no step, so their rates keep these differences."
    )
    svg = figure_svg(
        panels,
        title="Number formatting as a share of errors, as written and with the number step",
        description=caption,
        keys=(
            (Mark(0, "before"), "as written"),
            (Mark(0, "accent"), "with the number step"),
            (Mark(0, "accent", hollow=True), "low-n"),
        ),
        unit="% of errors",
    )
    return Figure("numbers", caption, svg)


def figures(data: Data) -> list[Figure]:
    """Every figure the data can fill, in the order the report shows them."""
    found = (headline(data), spanish(data), pairs(data), numbers(data))
    return [figure for figure in found if figure is not None]
