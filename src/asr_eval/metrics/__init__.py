"""Tokenizers, alignment, error rates, the bootstrap and the breakdowns (docs/METRICS.md).

`METRIC_VERSION` goes into every score file. Bump it whenever a change here could move a
number: a tokenizer, the alignment's tie-break, what a rate counts, how the bootstrap
draws. Stored hypotheses are then re-scored: transcribe once, score many times.
"""

METRIC_VERSION = "1"
