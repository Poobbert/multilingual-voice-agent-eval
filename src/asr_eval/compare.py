"""The release gate (docs/METRICS.md): three outcomes per slice, and SHIP or HOLD overall.

A fix is compared with its baseline on every slice. For each slice the gate looks at the
change, oriented so that positive is worse: the relative change in an error rate, or the
drop in task success. It reads that change with its paired bootstrap interval against a
margin from `configs/metrics.yaml`.

- **PASS:** the interval rules out a regression larger than the margin (its upper end is
  at or below the margin).
- **FAIL:** the interval excludes 0 on the worse side, and the change itself is beyond
  the margin.
- **INCONCLUSIVE:** anything else. Also every `low-n` slice, whose interval is too narrow
  to trust, and every slice with no defined change (an error-free baseline).

"No significant regression" on a small slice is not evidence of no regression, which is
why INCONCLUSIVE exists: such a slice is listed as an open risk with a rough estimate of
the sample size that would settle it.

A result from synthetic speech carries the tag `synthetic`. Its interval covers request
sampling only, with the voices held fixed, so the tag is shown beside the verdict wherever
the verdict appears, with the trust band that calibration against real speech gives
(planned; docs/DESIGN.md).

**Overall.** The target of a fix is a market, and a market can have several slices. SHIP
needs an established gain, an improvement whose interval excludes 0, on at least one
slice of the target market that is not `low-n`, and no slice anywhere that FAILs. The
market's `low-n` slices are shown beside that as direction only. If every slice of the
target market is `low-n`, the verdict is HOLD, with the reason and the rough number of
clusters that would settle it.

This module holds the pure functions; `asr-eval compare --gate` calls them.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from asr_eval.config import GateConfig
from asr_eval.metrics.bootstrap import Paired

Outcome = Literal["PASS", "FAIL", "INCONCLUSIVE"]
Verdict = Literal["SHIP", "HOLD"]
# What is compared: an error rate (WER, CER, MER), where up is worse and the change is
# relative; or task success, where down is worse and the change is in points.
Measure = Literal["error_rate", "task_success"]

LOW_N = "low-n"
SYNTHETIC = "synthetic"
# Said wherever a cluster estimate is shown: in a HOLD's reason, beside the gate table.
ESTIMATE_CAVEAT = "rough: it assumes the observed change and spread hold"


def margin_for(config: GateConfig, measure: Measure) -> float:
    return config.error_rate_margin if measure == "error_rate" else config.task_success_margin


def regression_of(
    paired: Paired, measure: Measure
) -> tuple[float | None, float | None, float | None]:
    """The change and its interval, oriented so that positive is worse.

    An error rate uses the relative change. Task success uses the absolute change with
    its sign turned, which also swaps the ends of the interval.
    """
    if measure == "error_rate":
        change = paired.relative
        return change.point, change.low, change.high
    change = paired.delta
    if change.point is None or change.low is None or change.high is None:
        return None, None, None
    return -change.point, -change.high, -change.low


def decide(
    regression: float | None,
    low: float | None,
    high: float | None,
    *,
    margin: float,
    low_n: bool,
) -> tuple[Outcome, str]:
    """One slice's outcome and the reason for it, in words."""
    if low_n:
        return "INCONCLUSIVE", "low-n: the interval rests on too few clusters to trust"
    if regression is None or low is None or high is None:
        return "INCONCLUSIVE", "no change can be computed (an error-free or empty baseline)"
    if not low <= regression <= high:
        return "INCONCLUSIVE", "the change lies outside its own interval"
    if high <= margin:
        return "PASS", "the interval rules out a regression beyond the margin"
    if low > 0 and regression > margin:
        return (
            "FAIL",
            "the interval excludes 0 on the worse side and the change is beyond the margin",
        )
    return "INCONCLUSIVE", "the interval neither rules out nor confirms a regression"


def established_gain(
    regression: float | None, low: float | None, high: float | None, *, low_n: bool
) -> bool:
    """Whether a slice shows an improvement that can be claimed: the change is better, its
    interval excludes 0, and the interval can be trusted. That means not `low-n`, and a
    change that lies inside its own interval, the same guard `decide` applies."""
    if low_n or regression is None or low is None or high is None:
        return False
    return low <= regression <= high and high < 0


def _round_up(value: float) -> int:
    """Up to two significant digits: the estimate is rough, and should look it."""
    whole = math.ceil(round(value, 6))  # 400.0000000001 is 400, not 401
    digits = len(str(whole))
    if digits <= 2:
        return whole
    step = 10 ** (digits - 2)
    return math.ceil(whole / step) * step


def clusters_to_settle(
    regression: float | None,
    low: float | None,
    high: float | None,
    *,
    margin: float,
    n_clusters: int,
    low_n_clusters: int,
) -> int | None:
    """Roughly how many clusters an INCONCLUSIVE slice would need to become a PASS or a
    FAIL, if the change stayed where it is.

    It assumes an interval narrows with the square root of the number of clusters. A
    change under the margin needs its upper arm to shrink to the gap below the margin (a
    PASS); a change over the margin needs its lower arm to shrink to the change itself (a
    FAIL). A change exactly on the margin can't be settled by any sample size: None.
    The answer is never under `low_n_clusters`, since a `low-n` slice settles nothing.

    With `margin=0` it answers the question for a target slice: how many clusters until
    its interval excludes 0, on the better side for an improvement.
    """
    if regression is None or low is None or high is None or n_clusters <= 0:
        return None
    if regression == margin:
        return None
    if regression < margin:
        arm, room = high - regression, margin - regression
    else:
        arm, room = regression - low, regression
    factor = (arm / room) ** 2 if arm > 0 else 0.0
    return _round_up(max(n_clusters * factor, n_clusters, low_n_clusters))


@dataclass(frozen=True)
class GateResult:
    """One slice of the gate table."""

    slice: str
    measure: Measure
    outcome: Outcome
    reason: str
    regression: float | None  # positive is worse
    low: float | None
    high: float | None
    margin: float
    n_clusters: int
    # `low-n` and `synthetic`, shown wherever the result appears.
    tags: tuple[str, ...] = ()
    # What a synthetic interval leaves out; shown with the trust band against real speech.
    scope: str | None = None
    # For an INCONCLUSIVE slice: the rough sample size that would settle it.
    clusters_to_settle: int | None = None
    # For a slice without an established gain: the rough sample size at which its
    # interval would exclude 0. It matters when the slice belongs to the target market.
    clusters_to_establish: int | None = None

    @property
    def low_n(self) -> bool:
        return LOW_N in self.tags

    @property
    def estimate_caveat(self) -> str | None:
        """What to say beside this slice's cluster estimates, when it has one."""
        estimates = (self.clusters_to_settle, self.clusters_to_establish)
        return ESTIMATE_CAVEAT if any(value is not None for value in estimates) else None

    @property
    def improved(self) -> bool:
        """An established gain: an improvement whose interval excludes 0, on a slice
        whose interval can be trusted. A `low-n` slice shows a direction, never this."""
        return established_gain(self.regression, self.low, self.high, low_n=self.low_n)


def gate_slice(
    name: str, paired: Paired, *, measure: Measure, margin: float, low_n_clusters: int
) -> GateResult:
    """The gate's outcome for one slice, from its paired comparison with the baseline."""
    regression, low, high = regression_of(paired, measure)
    interval = paired.relative if measure == "error_rate" else paired.delta
    outcome, reason = decide(regression, low, high, margin=margin, low_n=interval.low_n)
    tags = tuple(
        tag
        for tag, present in ((LOW_N, interval.low_n), (SYNTHETIC, interval.clustering.synthetic))
        if present
    )
    sizes = {"n_clusters": interval.n_clusters, "low_n_clusters": low_n_clusters}
    settle = establish = None
    if outcome == "INCONCLUSIVE":
        settle = clusters_to_settle(regression, low, high, margin=margin, **sizes)
    if not established_gain(regression, low, high, low_n=interval.low_n):
        establish = clusters_to_settle(regression, low, high, margin=0.0, **sizes)
    return GateResult(
        slice=name,
        measure=measure,
        outcome=outcome,
        reason=reason,
        regression=regression,
        low=low,
        high=high,
        margin=margin,
        n_clusters=interval.n_clusters,
        tags=tags,
        scope=interval.clustering.scope,
        clusters_to_settle=settle,
        clusters_to_establish=establish,
    )


@dataclass(frozen=True)
class GateSummary:
    verdict: Verdict
    reason: str
    # The target market's slices with an established gain: what a SHIP rests on.
    established: tuple[str, ...]
    # The target market's `low-n` slices: shown beside the verdict as direction only.
    direction_only: tuple[str, ...]
    # The target market's slices without an established gain, each with the rough number
    # of clusters at which its interval would exclude 0 (None: no sample size would).
    # Never under the low-n line. The reason of a low-n HOLD quotes the smallest.
    target_needs: tuple[tuple[str, int | None], ...]
    # What to say beside those numbers: they are rough, and assume the observed change
    # and spread hold. None when there is no number to qualify.
    estimate_caveat: str | None
    failed: tuple[str, ...]  # slices that FAIL, anywhere
    open_risks: tuple[str, ...]  # INCONCLUSIVE slices: not cleared, not failed
    synthetic: tuple[str, ...]  # slices whose result rests on synthetic speech


def overall_verdict(
    target_market: Sequence[GateResult], others: Sequence[GateResult]
) -> GateSummary:
    """SHIP or HOLD for a fix aimed at one market.

    `target_market` holds the gate results of every slice of the market the fix is for;
    `others` holds every other slice. SHIP needs an established gain on at least one
    slice of the target market that is not `low-n`, and no FAIL anywhere. INCONCLUSIVE
    slices do not block a SHIP: they are its open risks.
    """
    if not target_market:
        raise ValueError("the gate needs at least one slice of the target market")
    results = [*target_market, *others]
    failed = tuple(result.slice for result in results if result.outcome == "FAIL")
    established = tuple(result.slice for result in target_market if result.improved)
    target_needs = tuple(
        (result.slice, result.clusters_to_establish)
        for result in target_market
        if not result.improved
    )
    if failed:
        verdict: Verdict = "HOLD"
        reason = f"{len(failed)} slice(s) FAIL"
    elif established:
        verdict = "SHIP"
        reason = (
            "the target market has an established gain on a slice that is not low-n,"
            " and no slice FAILs"
        )
    elif all(result.low_n for result in target_market):
        verdict = "HOLD"
        needs = [clusters for _, clusters in target_needs if clusters is not None]
        settle = (
            f"about {min(needs)} clusters would settle the nearest ({ESTIMATE_CAVEAT})"
            if needs
            else ("no sample size would settle it while the change stays where it is")
        )
        reason = (
            "every slice of the target market is low-n: its intervals can show a direction"
            f" only; {settle}"
        )
    else:
        verdict = "HOLD"
        reason = "no slice of the target market has an improvement separated from 0"
    return GateSummary(
        verdict=verdict,
        reason=reason,
        established=established,
        direction_only=tuple(result.slice for result in target_market if result.low_n),
        target_needs=target_needs,
        estimate_caveat=(
            ESTIMATE_CAVEAT if any(clusters is not None for _, clusters in target_needs) else None
        ),
        failed=failed,
        open_risks=tuple(result.slice for result in results if result.outcome == "INCONCLUSIVE"),
        synthetic=tuple(result.slice for result in results if SYNTHETIC in result.tags),
    )
