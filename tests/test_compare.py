"""The release gate, on made-up intervals: each case follows from the gate's rules in
docs/METRICS.md."""

import pytest

from asr_eval.compare import (
    ESTIMATE_CAVEAT,
    GateResult,
    clusters_to_settle,
    decide,
    established_gain,
    gate_slice,
    margin_for,
    overall_verdict,
    regression_of,
)
from asr_eval.config import load_metrics_config
from asr_eval.metrics.bootstrap import SYNTHETIC_SCOPE, Clustering, Interval, Paired

MARGIN = 0.05  # 5% relative, for error rates
POINTS = 0.02  # 2 points, for task success


def interval(point, low, high, *, n=100, low_n=False, synthetic=False) -> Interval:
    kind = "request" if synthetic else "speaker"
    return Interval(point, low, high, n, Clustering(kind, synthetic), low_n, 0.95, 10_000)


def error_rate_run(point, low, high, **kwargs) -> Paired:
    """A paired comparison whose relative change in error rate is `point` [low, high]."""
    relative = interval(point, low, high, **kwargs)
    return Paired(
        baseline=0.2, candidate=None, delta=interval(None, None, None, **kwargs), relative=relative
    )


def task_success_run(point, low, high, **kwargs) -> Paired:
    """A paired comparison whose change in task success is `point` [low, high]."""
    delta = interval(point, low, high, **kwargs)
    return Paired(
        baseline=0.6, candidate=None, delta=delta, relative=interval(None, None, None, **kwargs)
    )


def gate(run: Paired, measure="error_rate") -> GateResult:
    margin = MARGIN if measure == "error_rate" else POINTS
    return gate_slice("some/slice", run, measure=measure, margin=margin, low_n_clusters=30)


# --- the three outcomes ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("point", "low", "high", "outcome"),
    [
        # an improvement, clearly: the whole interval is below 0
        (-0.10, -0.15, -0.04, "PASS"),
        # slightly worse, but the interval stays inside the margin
        (0.02, -0.01, 0.04, "PASS"),
        # the upper end sits exactly on the margin: nothing larger is possible
        (0.01, -0.02, 0.05, "PASS"),
        # worse, beyond the margin, and the interval excludes 0
        (0.10, 0.06, 0.15, "FAIL"),
        # worse than 0 for sure, but the change itself is inside the margin
        (0.03, 0.01, 0.08, "INCONCLUSIVE"),
        # beyond the margin, but the interval still reaches 0
        (0.08, -0.01, 0.17, "INCONCLUSIVE"),
        (0.10, 0.0, 0.20, "INCONCLUSIVE"),  # touching 0 does not exclude it
        # a wide interval around nothing: no evidence either way
        (0.0, -0.20, 0.20, "INCONCLUSIVE"),
        # the change exactly on the margin, with an interval that excludes 0
        (0.05, 0.01, 0.09, "INCONCLUSIVE"),
    ],
)
def test_outcomes_for_an_error_rate(point, low, high, outcome):
    assert gate(error_rate_run(point, low, high)).outcome == outcome
    assert decide(point, low, high, margin=MARGIN, low_n=False)[0] == outcome


@pytest.mark.parametrize(
    ("point", "low", "high"),
    [(-0.10, -0.15, -0.04), (0.10, 0.06, 0.15), (0.0, -0.01, 0.01)],
)
def test_a_low_n_slice_is_always_inconclusive(point, low, high):
    """It would be a PASS, a FAIL and a PASS with enough clusters."""
    result = gate(error_rate_run(point, low, high, n=10, low_n=True))
    assert result.outcome == "INCONCLUSIVE"
    assert result.tags == ("low-n",)
    assert "low-n" in result.reason
    assert not result.improved


def test_no_defined_change_is_inconclusive():
    """An error-free baseline has no relative change."""
    result = gate(error_rate_run(None, None, None))
    assert result.outcome == "INCONCLUSIVE"
    assert result.clusters_to_settle is None


def test_a_change_outside_its_own_interval_is_inconclusive():
    """A percentile interval can miss its point estimate on a skewed slice. The gate then
    claims nothing."""
    assert gate(error_rate_run(0.20, 0.0, 0.10)).outcome == "INCONCLUSIVE"
    assert gate(error_rate_run(-0.30, -0.20, 0.01)).outcome == "INCONCLUSIVE"


# --- task success: down is worse -------------------------------------------------------------


@pytest.mark.parametrize(
    ("point", "low", "high", "outcome", "regression"),
    [
        # success fell 5 points, between 3 and 8: beyond the 2-point margin
        (-0.05, -0.08, -0.03, "FAIL", (0.05, 0.03, 0.08)),
        # success rose 1 point; at worst it fell half a point
        (0.01, -0.005, 0.02, "PASS", (-0.01, -0.02, 0.005)),
        # success fell 1 point, give or take 3
        (-0.01, -0.04, 0.02, "INCONCLUSIVE", (0.01, -0.02, 0.04)),
        # a clear gain
        (0.06, 0.03, 0.09, "PASS", (-0.06, -0.09, -0.03)),
    ],
)
def test_outcomes_for_task_success(point, low, high, outcome, regression):
    run = task_success_run(point, low, high)
    assert regression_of(run, "task_success") == pytest.approx(regression)
    result = gate(run, measure="task_success")
    assert result.outcome == outcome
    assert result.margin == POINTS


def test_regression_of_an_error_rate_is_the_relative_change_as_it_is():
    assert regression_of(error_rate_run(0.1, 0.06, 0.15), "error_rate") == (0.1, 0.06, 0.15)
    assert regression_of(task_success_run(None, None, None), "task_success") == (None, None, None)


def test_margins_come_from_the_config():
    config = load_metrics_config().gate
    assert margin_for(config, "error_rate") == 0.05
    assert margin_for(config, "task_success") == 0.02


# --- the sample size that would settle an inconclusive slice ---------------------------------


def settle(point, low, high, n=100):
    return clusters_to_settle(point, low, high, margin=MARGIN, n_clusters=n, low_n_clusters=30)


def test_clusters_to_settle_towards_a_pass():
    """Change 0.03, upper end 0.08, margin 0.05. The upper arm is 0.05 and has to shrink to
    0.02: 2.5 times narrower, so 2.5 squared = 6.25 times the clusters. 625, shown as 630."""
    assert settle(0.03, 0.01, 0.08) == 630


def test_clusters_to_settle_towards_a_fail():
    """Change 0.08, lower end -0.01. The lower arm is 0.09 and has to shrink to 0.08:
    1.125 squared = 1.266 times the clusters. 127, shown as 130."""
    assert settle(0.08, -0.01, 0.17) == 130


def test_clusters_to_settle_a_wide_interval_around_zero():
    """Change 0, upper end 0.10. The arm is 0.10 and has to shrink to 0.05: 4 times."""
    assert settle(0.0, -0.10, 0.10) == 400


def test_a_change_on_the_margin_cannot_be_settled():
    assert settle(0.05, 0.01, 0.09) is None


def test_clusters_to_settle_is_never_under_the_low_n_line_or_the_present_size():
    assert settle(-0.10, -0.15, -0.04, n=10) == 30  # low-n: at least 30 clusters
    assert settle(0.0, -0.001, 0.001, n=250) == 250  # already narrow enough
    assert settle(None, None, None) is None
    assert settle(0.03, 0.03, 0.03) == 100  # no spread at all


def test_the_estimate_is_rounded_up_to_two_digits():
    assert settle(0.03, 0.01, 0.08, n=1000) == 6300
    assert settle(0.04, 0.01, 0.07, n=11) == 99  # 11 * 9 = 99: two digits are left alone


def test_only_an_inconclusive_slice_gets_an_estimate():
    assert gate(error_rate_run(0.03, 0.01, 0.08)).clusters_to_settle == 630
    assert gate(error_rate_run(0.10, 0.06, 0.15)).clusters_to_settle is None
    assert gate(error_rate_run(-0.10, -0.15, -0.04)).clusters_to_settle is None


# --- tags ------------------------------------------------------------------------------------


def test_a_synthetic_slice_carries_its_tag_and_scope():
    """A verdict from synthetic speech is tagged, and carries what its interval leaves out."""
    result = gate(error_rate_run(0.10, 0.06, 0.15, synthetic=True))
    assert result.outcome == "FAIL"  # request-clustered: it can pass or fail
    assert result.tags == ("synthetic",)
    assert result.scope == SYNTHETIC_SCOPE
    real = gate(error_rate_run(0.10, 0.06, 0.15))
    assert real.tags == () and real.scope is None


def test_a_slice_can_be_low_n_and_synthetic():
    result = gate(error_rate_run(0.10, 0.06, 0.15, n=12, low_n=True, synthetic=True))
    assert result.outcome == "INCONCLUSIVE"
    assert result.tags == ("low-n", "synthetic")


# --- SHIP or HOLD: the target is a market ----------------------------------------------------


def named(name: str, run: Paired) -> GateResult:
    return gate_slice(name, run, measure="error_rate", margin=MARGIN, low_n_clusters=30)


IMPROVED = error_rate_run(-0.10, -0.15, -0.04)
FLAT = error_rate_run(0.01, -0.02, 0.04)
UNSURE = error_rate_run(0.03, -0.04, 0.10)
WORSE = error_rate_run(0.10, 0.06, 0.15)
# Ten speakers: the same change as IMPROVED, and one whose interval still spans 0.
LOW_N_BETTER = error_rate_run(-0.10, -0.15, -0.04, n=10, low_n=True)
LOW_N_UNSURE = error_rate_run(-0.05, -0.20, 0.10, n=10, low_n=True)


def test_ship_on_an_established_gain_with_nothing_failing():
    summary = overall_verdict(
        [named("es/cv/mexico", IMPROVED)],
        [named("en/fleurs", FLAT), named("ja/fleurs", UNSURE)],
    )
    assert summary.verdict == "SHIP"
    assert summary.established == ("es/cv/mexico",)
    assert summary.direction_only == ()
    assert summary.target_needs == ()
    assert summary.failed == ()
    assert summary.open_risks == ("ja/fleurs",)  # listed, not blocking


def test_ship_shows_the_markets_low_n_slices_beside_it_as_direction_only():
    """A market with several slices: the gain is established on the one that is not
    low-n. The low-n one cannot add to the claim, whatever it shows."""
    summary = overall_verdict(
        [named("es/cv/mexico", IMPROVED), named("es-es/smassive/born-spain", LOW_N_BETTER)],
        [named("en/fleurs", FLAT)],
    )
    assert summary.verdict == "SHIP"
    assert summary.established == ("es/cv/mexico",)
    assert summary.direction_only == ("es-es/smassive/born-spain",)
    assert summary.target_needs == (("es-es/smassive/born-spain", 30),)
    assert summary.open_risks == ("es-es/smassive/born-spain",)


def test_hold_when_every_slice_of_the_target_market_is_low_n():
    """A low-n slice cannot carry a SHIP. The verdict says why, and
    roughly how many clusters would settle it.

    - es/slr/ar: change -0.10, upper end -0.04. The upper arm is 0.06 and 0 is 0.10 away,
      so it is narrow enough already; what it lacks is clusters: at least 30.
    - es/slr/cl: change -0.05, upper end +0.10. The arm is 0.15 and has to shrink to
      0.05: 3 times narrower, 9 times the 10 clusters: 90.
    """
    summary = overall_verdict(
        [named("es/slr/ar", LOW_N_BETTER), named("es/slr/cl", LOW_N_UNSURE)],
        [named("en/fleurs", FLAT)],
    )
    assert summary.verdict == "HOLD"
    assert "every slice of the target market is low-n" in summary.reason
    # the smallest of the two is quoted, and the output says how far to trust it
    assert "about 30 clusters would settle the nearest" in summary.reason
    assert "rough: it assumes the observed change and spread hold" in summary.reason
    assert summary.estimate_caveat == ESTIMATE_CAVEAT
    assert summary.established == ()
    assert summary.direction_only == ("es/slr/ar", "es/slr/cl")
    assert summary.target_needs == (("es/slr/ar", 30), ("es/slr/cl", 90))


def test_a_low_n_slice_never_has_an_established_gain():
    result = named("es/slr/ar", LOW_N_BETTER)
    assert result.low_n and not result.improved
    assert result.clusters_to_establish == 30
    assert named("es/cv/mexico", IMPROVED).improved
    assert named("es/cv/mexico", IMPROVED).clusters_to_establish is None


def test_a_change_outside_its_own_interval_is_never_an_established_gain():
    """The change is +10%, worse, while its interval lies wholly below 0. `decide` calls
    the slice INCONCLUSIVE, and `improved` must not look only at the interval's upper end:
    the gate would say SHIP on a slice it has not cleared."""
    odd = named("es/cv/mexico", error_rate_run(0.10, -0.15, -0.04))
    assert odd.outcome == "INCONCLUSIVE"
    assert not odd.improved
    summary = overall_verdict([odd], [])
    assert summary.verdict == "HOLD"
    assert summary.established == ()
    assert summary.open_risks == ("es/cv/mexico",)
    # the same interval around a change that is inside it is an established gain
    assert named("es/cv/mexico", error_rate_run(-0.10, -0.15, -0.04)).improved
    assert not established_gain(-0.10, -0.15, 0.0, low_n=False)  # the interval touches 0
    assert not established_gain(-0.10, -0.15, -0.04, low_n=True)
    assert not established_gain(None, None, None, low_n=False)


def test_every_cluster_estimate_comes_with_its_caveat():
    """The output says the number is rough and assumes the observed change and spread
    hold."""
    assert ESTIMATE_CAVEAT == "rough: it assumes the observed change and spread hold"
    assert named("es/slr/ar", LOW_N_BETTER).estimate_caveat == ESTIMATE_CAVEAT
    assert named("ja/fleurs", UNSURE).estimate_caveat == ESTIMATE_CAVEAT  # INCONCLUSIVE
    assert named("es/cv/mexico", IMPROVED).estimate_caveat is None  # nothing to estimate
    shipped = overall_verdict([named("es/cv/mexico", IMPROVED)], [named("en/fleurs", FLAT)])
    assert shipped.target_needs == () and shipped.estimate_caveat is None
    held = overall_verdict([named("es/cv/mexico", UNSURE)], [])
    assert held.target_needs == (("es/cv/mexico", 550),)
    assert held.estimate_caveat == ESTIMATE_CAVEAT
    no_change = error_rate_run(0.0, -0.1, 0.1, n=10, low_n=True)
    still = overall_verdict([named("es/slr/ar", no_change)], [])
    assert still.target_needs == (("es/slr/ar", None),) and still.estimate_caveat is None


def test_the_floor_of_thirty_holds_for_every_target_estimate():
    """A low-n slice settles nothing below the low-n line, however narrow its interval."""
    tight = error_rate_run(-0.10, -0.101, -0.099, n=4, low_n=True)
    assert named("es/slr/ar", tight).clusters_to_establish == 30
    summary = overall_verdict([named("es/slr/ar", tight), named("es/slr/cl", LOW_N_UNSURE)], [])
    assert summary.target_needs == (("es/slr/ar", 30), ("es/slr/cl", 90))
    assert "about 30 clusters" in summary.reason


def test_hold_when_any_slice_fails():
    summary = overall_verdict(
        [named("es/cv/mexico", IMPROVED)],
        [named("en/fleurs", FLAT), named("ko/fleurs", WORSE)],
    )
    assert summary.verdict == "HOLD"
    assert summary.failed == ("ko/fleurs",)
    assert summary.established == ("es/cv/mexico",)  # the gain is real; the FAIL blocks it


def test_hold_when_a_slice_of_the_target_market_fails():
    summary = overall_verdict([named("es/cv/mexico", IMPROVED), named("es/cv/caribe", WORSE)], [])
    assert summary.verdict == "HOLD"
    assert summary.failed == ("es/cv/caribe",)


@pytest.mark.parametrize(
    ("run", "needs"),
    [
        # +1%, down to -2%: to show it is worse, the 3-point arm must shrink to 1: 9 times
        (FLAT, 900),
        # +3%, down to -4%: the 7-point arm must shrink to 3: 5.44 times, 545, shown as 550
        (UNSURE, 550),
        # -5%, up to 0 exactly: the arm is as long as the gap, so about what it has now
        (error_rate_run(-0.05, -0.12, 0.0), 100),
        # no change at all: no sample size separates it from 0
        (error_rate_run(0.0, -0.05, 0.05), None),
    ],
)
def test_hold_when_no_target_slice_is_clearly_better(run, needs):
    summary = overall_verdict([named("es/cv/mexico", run)], [named("en/fleurs", FLAT)])
    assert summary.verdict == "HOLD"
    assert "separated from 0" in summary.reason
    assert summary.target_needs == (("es/cv/mexico", needs),)


def test_hold_reason_is_about_low_n_only_when_every_target_slice_is():
    summary = overall_verdict([named("es/cv/mexico", UNSURE), named("es/slr/ar", LOW_N_BETTER)], [])
    assert summary.verdict == "HOLD"
    assert "separated from 0" in summary.reason
    assert summary.direction_only == ("es/slr/ar",)


def test_hold_on_low_n_slices_that_show_no_change():
    still = error_rate_run(0.0, -0.10, 0.10, n=10, low_n=True)
    summary = overall_verdict([named("es/slr/ar", still)], [])
    assert summary.verdict == "HOLD"
    assert "no sample size would settle it" in summary.reason
    assert summary.target_needs == (("es/slr/ar", None),)


def test_the_gate_needs_a_target():
    with pytest.raises(ValueError, match="target market"):
        overall_verdict([], [named("en/fleurs", FLAT)])


def test_synthetic_slices_are_listed_with_the_verdict():
    summary = overall_verdict(
        [named("es/cv/mexico", IMPROVED)],
        [named("ja-jp/synth", error_rate_run(0.01, -0.02, 0.04, synthetic=True))],
    )
    assert summary.verdict == "SHIP"
    assert summary.synthetic == ("ja-jp/synth",)
