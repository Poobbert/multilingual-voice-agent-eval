"""The repo's metric settings with no normalization rule frozen.

The repo's own rules are frozen in `configs/metrics.yaml`. A test of what a
rule does, or of what is refused without one, starts from none and sets the rule it is
about, so that it does not change when a rule of the repo's does. The tests of the repo's
own config and results read `load_metrics_config()` itself.
"""

from asr_eval.config import MetricsConfig, load_metrics_config


def no_rules() -> MetricsConfig:
    """Bootstrap, gate and duration buckets as the repo has them; no rule, no tally."""
    settings = load_metrics_config().model_dump()
    return MetricsConfig.model_validate(
        {**settings, "parentheses": {}, "numbers": {}, "tallies": {}}
    )
