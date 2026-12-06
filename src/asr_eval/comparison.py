"""Two runs on the same recordings, slice by slice (docs/METRICS.md).

A paired comparison needs both runs' hypotheses, and hypotheses are never committed. So
its result is a file of its own, committed under `results/comparisons/`: per shared slice
and metric row, both rates, the difference and the relative change with their paired
bootstrap intervals, and with `--gate` the release gate's outcome for the slice
(`asr_eval.compare` holds the gate's rules).

Both runs are scored here from their stored hypotheses, with the rules and the normalizer
of today; nothing is read from their score files. The comparison is the candidate less
the baseline, so for an error rate a positive difference means the candidate is worse.

The file is the same bytes every time. It holds totals per slice and nothing finer: no
utterance ID, no speaker ID, no text, no duration. A withheld slice appears with the same
kind of totals a score file may hold, under the same check. A supplement slice is never
compared: it is a handful of recordings that exist for one extra row of its market.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path

from asr_eval.compare import GateResult, gate_slice, margin_for, overall_verdict
from asr_eval.config import MetricsConfig, SlicesConfig
from asr_eval.data.build import report_split
from asr_eval.data.manifest import dump_json
from asr_eval.metrics import METRIC_VERSION
from asr_eval.metrics.bootstrap import Interval, Paired, paired_bootstrap
from asr_eval.metrics.rates import MetricSpec, RuleNotApplied, metrics_for
from asr_eval.normalize import NORM_PINS, NORM_VERSION, numbers_applied
from asr_eval.runs import HYPS_FILE, ROOTS, HypLine, RunRecord, read_hyps
from asr_eval.scoring import (
    MIN_FITTING_GROUPS_LOG10,
    ScoredUtterance,
    ScoreError,
    clustering_of,
    digest_of,
    fitting_groups_log10,
    parent_of,
    require_frozen,
    run_works,
    score_slice,
)

COMPARISON_FORMAT = 1
COMPARISONS = "comparisons"  # the folder, under results/ and under results/scratch/
# What a comparison says about a slice. A withheld slice gets no more than any other.
SLICE_KEYS = frozenset({"language", "metric", "role", "n", "rows", "gate"})


class CompareError(RuntimeError):
    """Two runs can't be compared as they stand."""


def kept(baseline: RunRecord, candidate: RunRecord) -> bool:
    """A comparison is kept, and committed, when both of its runs are."""
    return "scratch" not in (baseline.kind, candidate.kind)


def comparison_path(results_dir: Path, baseline: RunRecord, candidate: RunRecord) -> Path:
    root = results_dir if kept(baseline, candidate) else results_dir / ROOTS["scratch"]
    return root / COMPARISONS / f"{baseline.run_id}--{candidate.run_id}.json"


def _interval(interval: Interval) -> dict[str, object]:
    return {"point": interval.point, "low": interval.low, "high": interval.high}


def paired_row(
    name: str,
    spec: MetricSpec,
    keys: Sequence[str],
    baseline: Sequence[ScoredUtterance],
    candidate: Sequence[ScoredUtterance],
    *,
    metrics: MetricsConfig,
    seed: int,
    low_n_clusters: int,
) -> Paired:
    """One metric row of a slice, candidate against baseline, on the same utterances and
    with the same resamples for both."""
    sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for key, before, after in zip(keys, baseline, candidate, strict=True):
        was, now = before.scores[spec.name].counts, after.scores[spec.name].counts
        cell = sums[key]
        cell[0] += was.errors
        cell[1] += was.ref_len
        cell[2] += now.errors
        cell[3] += now.ref_len
    _, clustering = clustering_of(name, baseline)
    return paired_bootstrap(
        {key: (cell[0], cell[1], cell[2], cell[3]) for key, cell in sums.items()},
        clustering=clustering,
        seed=seed,
        namespace=name,
        resamples=metrics.bootstrap.resamples,
        confidence=metrics.bootstrap.confidence,
        low_n_clusters=low_n_clusters,
    )


def _gate(result: GateResult) -> dict[str, object]:
    return {
        "outcome": result.outcome,
        "reason": result.reason,
        "measure": result.measure,
        "regression": result.regression,  # the relative change; positive is worse
        "low": result.low,
        "high": result.high,
        "margin": result.margin,
        "tags": list(result.tags),
        "scope": result.scope,
        "clusters_to_settle": result.clusters_to_settle,
        "clusters_to_establish": result.clusters_to_establish,
        "estimate_caveat": result.estimate_caveat,
    }


def withheld_problems(
    comparison: Mapping[str, object], config: SlicesConfig, report: Mapping[str, object]
) -> list[str]:
    """Why a comparison says too much about a withheld slice; empty when it doesn't.

    The same rule as for a score file: totals only, and totals that fit at least a million
    groups of the parent slice's recordings. The parent's size comes from the build report.
    """
    slices: Mapping[str, Mapping[str, object]] = comparison["slices"]  # type: ignore[assignment]
    problems = []
    for spec in config.slices:
        if not spec.withheld or spec.name not in slices:
            continue
        entry = slices[spec.name]
        extra = sorted(set(entry) - SLICE_KEYS)
        if extra:
            problems.append(f"{spec.name}: holds {extra} beyond its totals")
        parent = parent_of(spec, config).name
        whole = report_split(report, parent, str(comparison["split"]))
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


def _side(record: RunRecord, hyps: Mapping[str, HypLine]) -> dict[str, object]:
    return {
        "run_id": record.run_id,
        "fingerprint": record.fingerprint,
        "kind": record.kind,
        "model": record.identity.model.name,
        "lang": record.identity.lang,
        "variant": record.identity.variant,
        "hypotheses_sha256": digest_of((utt_id, line.text) for utt_id, line in hyps.items()),
    }


def compare_runs(
    baseline: RunRecord,
    baseline_hyps: Mapping[str, HypLine],
    candidate: RunRecord,
    candidate_hyps: Mapping[str, HypLine],
    *,
    slices_config: SlicesConfig,
    metrics_config: MetricsConfig,
    report: Mapping[str, object],
    data_dir: Path,
    manifests_dir: Path,
    gate: bool = False,
    targets: Sequence[str] = (),
) -> dict[str, object]:
    """The comparison file of two complete runs, as a JSON-ready dict.

    `gate` adds the release gate's outcome to every reported slice. `targets` are globs
    naming the slices of the market a fix is for; with them the file also holds SHIP or
    HOLD. A verdict needs a target, so without one the gate gives outcomes only.
    """
    if targets and not gate:
        raise CompareError("a target market is for the gate: pass --gate with --target")
    if baseline.run_id == candidate.run_id:
        raise CompareError("a run is not compared with itself")
    for record in (baseline, candidate):
        if record.status != "complete":
            raise CompareError(f"run {record.run_id} is not complete: resume it first")
    before, after = baseline.identity, candidate.identity
    if before.split != after.split:
        raise CompareError(
            f"{baseline.run_id} is a {before.split} run and {candidate.run_id} a {after.split}"
            " run: they hold different recordings"
        )
    if before.limit != after.limit:
        raise CompareError("the two runs were limited differently: they hold different samples")
    shared = sorted(set(before.slices) & set(after.slices))
    if not shared:
        raise CompareError("the two runs share no slice")
    for name in shared:
        if before.slices[name] != after.slices[name]:
            raise CompareError(
                f"{name}: the two runs hold different lists of it, or decoded it as different"
                " languages"
            )
    try:
        works, others = (
            {
                work.spec.name: work
                for work in run_works(
                    record,
                    slices_config=slices_config,
                    report=report,
                    data_dir=data_dir,
                    manifests_dir=manifests_dir,
                )
            }
            for record in (baseline, candidate)
        )
    except ScoreError as exc:
        raise CompareError(str(exc)) from exc
    require_frozen(before.split, (works[name].spec.language for name in shared), metrics_config)
    low_n_clusters = slices_config.rules.low_n_clusters
    margin = margin_for(metrics_config.gate, "error_rate")
    slices: dict[str, dict[str, object]] = {}
    gated: dict[str, GateResult] = {}
    for name in shared:
        work = works[name]
        spec = work.spec
        if spec.role == "supplement":
            continue
        if [utt.id for utt in work.utterances] != [utt.id for utt in others[name].utterances]:
            raise CompareError(f"{name}: the two runs hold different recordings of it")
        parentheses = metrics_config.parentheses.get(spec.language, "drop")
        numbers = metrics_config.numbers.get(spec.language)
        try:
            specs = metrics_for(spec.language, spec.metric, parentheses, numbers)
            was = score_slice(work.utterances, baseline_hyps, specs, language=spec.language)
            now = score_slice(work.utterances, candidate_hyps, specs, language=spec.language)
        except (ScoreError, RuleNotApplied) as exc:
            raise CompareError(f"{name}: {exc}") from exc
        keys, clustering = clustering_of(name, was)
        rows = []
        for metric in specs:
            paired = paired_row(
                name,
                metric,
                keys,
                was,
                now,
                metrics=metrics_config,
                seed=slices_config.seed,
                low_n_clusters=low_n_clusters,
            )
            rows.append(
                {
                    "name": metric.name,
                    "role": metric.role,
                    "unit": metric.unit,
                    "options": metric.options.label(),
                    "numbers": numbers_applied(spec.language, metric.options),
                    "reading": metric.reading,
                    "baseline": paired.baseline,
                    "candidate": paired.candidate,
                    "delta": _interval(paired.delta),  # candidate - baseline
                    "relative": _interval(paired.relative),  # the same, over the baseline
                    "excludes_zero": paired.delta.excludes_zero,
                    "resamples": paired.delta.resamples,
                }
            )
            if gate and metric.role == "primary" and spec.role == "reported":
                gated[name] = gate_slice(
                    name,
                    paired,
                    measure="error_rate",
                    margin=margin,
                    low_n_clusters=low_n_clusters,
                )
        slices[name] = {
            "language": spec.language,
            "metric": spec.metric,
            "role": spec.role,
            "n": {
                "utterances": len(was),
                "clusters": len(set(keys)),
                "cluster_kind": clustering.kind,
                "low_n": len(set(keys)) < low_n_clusters,
                "scope": clustering.scope,
            },
            "rows": rows,
        }
        if name in gated:
            slices[name]["gate"] = _gate(gated[name])
    if not slices:
        raise CompareError("the two runs share supplement slices only: nothing to compare")
    comparison: dict[str, object] = {
        "format": COMPARISON_FORMAT,
        "baseline": _side(baseline, baseline_hyps),
        "candidate": _side(candidate, candidate_hyps),
        "split": before.split,
        "limit": before.limit.model_dump() if before.limit else None,
        "versions": {"norm": NORM_VERSION, "metric": METRIC_VERSION, "norm_pins": dict(NORM_PINS)},
        "settings": {
            "seed": slices_config.seed,
            "resamples": metrics_config.bootstrap.resamples,
            "confidence": metrics_config.bootstrap.confidence,
            "low_n_clusters": low_n_clusters,
            "gate": gate,
            "error_rate_margin": margin if gate else None,
            "targets": list(targets),
        },
        "slices": slices,
        "verdict": _verdict(gated, targets) if targets else None,
    }
    if kept(baseline, candidate):
        problems = withheld_problems(comparison, slices_config, report)
        if problems:
            raise CompareError(
                "this comparison would let a withheld slice's recordings be worked out: "
                + "; ".join(problems)
            )
    return comparison


def _verdict(gated: Mapping[str, GateResult], targets: Sequence[str]) -> dict[str, object]:
    """SHIP or HOLD for a fix aimed at the slices that `targets` name."""
    target = [
        result
        for name, result in gated.items()
        if any(fnmatchcase(name, pattern) for pattern in targets)
    ]
    if not target:
        raise CompareError(f"no compared slice matches the target {list(targets)}")
    rest = [result for result in gated.values() if result not in target]
    summary = overall_verdict(target, rest)
    return {
        "verdict": summary.verdict,
        "reason": summary.reason,
        "target_slices": [result.slice for result in target],
        "established": list(summary.established),
        "direction_only": list(summary.direction_only),
        "target_needs": [list(need) for need in summary.target_needs],
        "estimate_caveat": summary.estimate_caveat,
        "failed": list(summary.failed),
        "open_risks": list(summary.open_risks),
        "synthetic": list(summary.synthetic),
    }


def comparison_text(
    baseline_dir: Path,
    baseline: RunRecord,
    candidate_dir: Path,
    candidate: RunRecord,
    **options: object,
) -> str:
    """The comparison file of two run folders, as text: the same bytes every time."""
    for run_dir, record in ((baseline_dir, baseline), (candidate_dir, candidate)):
        if not (run_dir / HYPS_FILE).is_file():
            raise CompareError(
                f"run {record.run_id}: its {HYPS_FILE} is not on this machine. Hypotheses are"
                " never committed, so two runs can be compared only where both were transcribed."
            )
    comparison = compare_runs(
        baseline,
        read_hyps(baseline_dir / HYPS_FILE),
        candidate,
        read_hyps(candidate_dir / HYPS_FILE),
        **options,  # type: ignore[arg-type]
    )
    return dump_json(comparison)
