"""What the report reads: run records, score files, comparison files and the configs.

Only files that are committed are read: every number in docs/ comes from `make report`
reading results/. Hypotheses are not committed, so nothing here scores anything:
a score file or a comparison made under another normalizer, metric version or frozen rule
is refused, with the command that makes it again.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr_eval.comparison import COMPARISON_FORMAT, COMPARISONS
from asr_eval.config import (
    Market,
    MetricsConfig,
    ModelsConfig,
    PinnedModel,
    PublishedConfig,
    SlicesConfig,
    SliceSpec,
)
from asr_eval.data.manifest import Split
from asr_eval.metrics import METRIC_VERSION
from asr_eval.normalize import NORM_PINS, NORM_VERSION
from asr_eval.runs import ROOTS, RUN_FILE, SCORES_FILE, read_record
from asr_eval.scoring import SCORES_FORMAT

Entry = Mapping[str, Any]  # one slice of a score file or of a comparison
Row = Mapping[str, Any]  # one metric row


class ReportError(RuntimeError):
    """The report can't be built from what is under results/."""


def versions() -> dict[str, object]:
    return {"norm": NORM_VERSION, "metric": METRIC_VERSION, "norm_pins": dict(NORM_PINS)}


@dataclass(frozen=True)
class Run:
    """A kept run: what its record says and its score file."""

    run_id: str
    kind: str  # "full" or "experiment"
    model: str
    split: str
    lang: str  # "forced" or "auto"
    variant: str | None
    batch_size: int
    totals: Mapping[str, Any]
    scores: Mapping[str, Any]

    def entry(self, name: str) -> Entry | None:
        return self.scores["slices"].get(name)


def primary(entry: Entry) -> Row:
    """A slice's headline row."""
    return entry["rows"][0]


def row(entry: Entry, name: str) -> Row | None:
    return next((item for item in entry["rows"] if item["name"] == name), None)


def errors(item: Row) -> int:
    return item["subs"] + item["dels"] + item["ins"]


def number_rows(entry: Entry) -> tuple[Row, Row | None]:
    """A slice's as-written row and its row with the number step; the second is None for
    a language that has no step. One of the two is the headline."""
    head = primary(entry)
    suffix = "no_number_step" if head["numbers"] == "normalized" else "number_step"
    other = row(entry, f"{entry['metric']}_{suffix}")
    if head["numbers"] == "as_written":
        return head, other
    if other is None:
        raise ReportError("a headline row with a number step has no as-written row beside it")
    return other, head


@dataclass(frozen=True)
class Data:
    runs: tuple[Run, ...]  # results/runs: full runs
    experiments: tuple[Run, ...]  # results/experiments
    comparisons: tuple[Mapping[str, Any], ...]
    slices: SlicesConfig
    metrics: MetricsConfig
    models: ModelsConfig
    published: PublishedConfig
    split: Split  # the split the report's tables show

    def run(self, model: str, *, split: str | None = None, lang: str = "forced") -> Run | None:
        """The full run of a model on a split and language mode that covers the most
        slices: `results/runs/` holds at most one per slice, and may hold more per model."""
        found = [
            run
            for run in self.runs
            if (run.model, run.split, run.lang) == (model, split or self.split, lang)
        ]
        return max(found, key=lambda run: len(run.scores["slices"]), default=None)

    def by_id(self, run_id: str) -> Run | None:
        return next((r for r in (*self.runs, *self.experiments) if r.run_id == run_id), None)

    def systems(self) -> list[str]:
        """The models with a full forced run on the report's split, in the config's order."""
        return [name for name in self.models.models if self.run(name) is not None]

    def spec(self, name: str) -> SliceSpec:
        return next(spec for spec in self.slices.slices if spec.name == name)

    def markets(self) -> list[tuple[Market, list[SliceSpec]]]:
        """Each market with its reported slices that some system's run holds, in order."""
        held = {
            name
            for model in self.systems()
            for name in self.run(model).scores["slices"]  # type: ignore[union-attr]
        }
        out = []
        for market in self.slices.markets:
            specs = [
                spec
                for spec in self.slices.slices
                if spec.role == "reported" and spec.name in held and market.holds(spec.name)
            ]
            if specs:
                out.append((market, sorted(specs, key=lambda spec: market.position(spec.name))))
        return out

    def reported(self) -> list[SliceSpec]:
        return [spec for _, specs in self.markets() for spec in specs]

    def best_on_dev(self, name: str) -> str | None:
        """The system with the lowest headline rate on the slice's dev split; the first in
        the config's order on a tie. None when no system has a dev run of the slice.

        The headline table shows this system's result on the report's split. Picking the
        best on test would be selection on test."""
        best: tuple[float, int] | None = None
        chosen = None
        for position, model in enumerate(self.models.models):
            run = self.run(model, split="dev")
            entry = run.entry(name) if run else None
            rate = primary(entry)["rate"] if entry else None
            if rate is not None and (best is None or (rate, position) < best):
                best, chosen = (rate, position), model
        return chosen

    def headline_system(self, name: str) -> str | None:
        """`best_on_dev` when it has a run of the slice on the report's split; otherwise the
        first system that has one (a slice with no dev split)."""
        candidates = [self.best_on_dev(name), *self.systems()]
        for model in candidates:
            run = self.run(model) if model else None
            if run and run.entry(name):
                return model
        return None

    def note(self, model: str) -> str | None:
        spec = self.models.models[model]
        return spec.note if isinstance(spec, PinnedModel) else None


def _stale(what: str, fix: str) -> ReportError:
    return ReportError(f"{what}. Make it again: `{fix}`")


def _check_scores(run_id: str, scores: Mapping[str, Any], metrics: MetricsConfig) -> None:
    fix = f"asr-eval score {run_id}"
    if scores.get("format") != SCORES_FORMAT or scores.get("versions") != versions():
        raise _stale(f"{run_id}: its score file was made under other versions", fix)
    for name, entry in scores["slices"].items():
        language = entry["language"]
        now = {
            "parentheses": metrics.parentheses.get(language, "drop"),
            "parentheses_frozen": language in metrics.parentheses,
            "numbers": metrics.numbers.get(language),
            "numbers_frozen": language in metrics.numbers,
        }
        if entry["rule"] != now:
            raise _stale(f"{run_id}: {name} was scored under other rules than today's", fix)
        bootstrap = (metrics.bootstrap.resamples, metrics.bootstrap.confidence)
        for item in entry["rows"]:
            if item["rate"] is not None and (item["resamples"], item["confidence"]) != bootstrap:
                raise _stale(
                    f"{run_id}: {name} has intervals from other bootstrap settings than today's",
                    fix,
                )


def check_comparison(
    name: str, comparison: Mapping[str, Any], runs: Mapping[str, Run], metrics: MetricsConfig
) -> None:
    """Refuse a comparison file that is not what its two runs' score files say today.

    A comparison records no rule, and the normalizer version does not change when a rule
    in configs/metrics.yaml does. So a comparison made before a rule changed would pass a
    check of versions alone, and the report would show its old rates beside the new ones.
    The two runs' score files are checked against today's rules, and every rate in the
    comparison has to be the rate of the same row there: a paired comparison is made on
    the recordings both runs share, and for a slice both runs hold whole that is the slice.
    Its bootstrap settings and its gate margin have to be today's as well.
    """
    ids = comparison["baseline"]["run_id"], comparison["candidate"]["run_id"]
    settings = comparison["settings"]
    fix = f"asr-eval compare {ids[0]} {ids[1]}" + (" --gate" if settings["gate"] else "")
    bootstrap = (metrics.bootstrap.resamples, metrics.bootstrap.confidence)
    if (settings.get("resamples"), settings.get("confidence")) != bootstrap:
        raise _stale(f"{name} was made with other bootstrap settings than today's", fix)
    if settings["gate"] and settings["error_rate_margin"] != metrics.gate.error_rate_margin:
        raise _stale(f"{name} was gated with another margin than today's", fix)
    for slice_name, entry in comparison["slices"].items():
        for side, run_id in zip(("baseline", "candidate"), ids, strict=True):
            scored = runs[run_id].entry(slice_name)
            for item in entry["rows"]:
                ours = row(scored, item["name"]) if scored else None
                if ours is None or ours["rate"] != item[side]:
                    raise _stale(
                        f"{name}: {slice_name} `{item['name']}` is not what {run_id}'s score"
                        " file says: the comparison was made under other rules or from other"
                        " scores",
                        fix,
                    )


def _load_runs(root: Path, kind: str, metrics: MetricsConfig) -> list[Run]:
    runs = []
    for path in sorted(root.glob(f"*/{RUN_FILE}")):
        record = read_record(path.parent)
        if record.status != "complete" or record.kind != kind or record.totals is None:
            raise ReportError(f"{path.parent} is not a complete {kind} run")
        scores_path = path.parent / SCORES_FILE
        if not scores_path.is_file():
            raise _stale(f"{record.run_id} has no score file", f"asr-eval score {record.run_id}")
        scores = json.loads(scores_path.read_text(encoding="utf-8"))
        _check_scores(record.run_id, scores, metrics)
        identity = record.identity
        runs.append(
            Run(
                run_id=record.run_id,
                kind=record.kind,
                model=identity.model.name,
                split=identity.split,
                lang=identity.lang,
                variant=identity.variant,
                batch_size=identity.model.batch_size,
                totals=record.totals.model_dump(mode="json"),
                scores=scores,
            )
        )
    return runs


def _load_comparisons(
    root: Path, known: Mapping[str, Run], metrics: MetricsConfig
) -> list[Mapping[str, Any]]:
    comparisons = []
    for path in sorted(root.glob("*.json")):
        comparison = json.loads(path.read_text(encoding="utf-8"))
        ids = comparison["baseline"]["run_id"], comparison["candidate"]["run_id"]
        fix = f"asr-eval compare {ids[0]} {ids[1]}"
        if comparison.get("format") != COMPARISON_FORMAT or comparison["versions"] != versions():
            raise _stale(f"{path.name} was made under other versions", fix)
        missing = [run_id for run_id in ids if run_id not in known]
        if missing:
            raise ReportError(f"{path.name} names a run that is not under results/: {missing[0]}")
        check_comparison(path.name, comparison, known, metrics)
        comparisons.append(comparison)
    return comparisons


def load(
    results_dir: Path,
    *,
    slices: SlicesConfig,
    metrics: MetricsConfig,
    models: ModelsConfig,
    published: PublishedConfig,
    split: Split = "test",
) -> Data:
    """Everything the report reads. A comparison is checked against today's versions, and
    against the frozen rules through the two runs it names: their score files are checked
    against the rules, and every rate in the comparison against those score files."""
    runs = _load_runs(results_dir / ROOTS["full"], "full", metrics)
    experiments = _load_runs(results_dir / ROOTS["experiment"], "experiment", metrics)
    known = {run.run_id: run for run in (*runs, *experiments)}
    return Data(
        runs=tuple(runs),
        experiments=tuple(experiments),
        comparisons=tuple(_load_comparisons(results_dir / COMPARISONS, known, metrics)),
        slices=slices,
        metrics=metrics,
        models=models,
        published=published,
        split=split,
    )
