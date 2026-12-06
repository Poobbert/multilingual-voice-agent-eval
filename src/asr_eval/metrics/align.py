"""Alignment of a reference and a hypothesis, token by token (docs/METRICS.md).

One aligner serves WER, CER and MER: they differ only in what a token is. It is a plain
Levenshtein alignment in which a substitution, a deletion and an insertion each cost 1,
so the number of errors is always the minimum edit distance.

Several alignments can reach that minimum with different counts. `the cat sat on mat`
against `the cat on the mat` is two errors either as two substitutions, or as one word
dropped and one added with `on` matched. So the choice is fixed, in two steps:

1. Among the alignments with the fewest errors, take one with the most matches. A word
   that was recognized is then reported as recognized.
2. Where alignments still tie, walk back from the end of both sequences and take a match
   or a substitution if it is optimal, otherwise a deletion, otherwise an insertion.

This is a tie-break inside the minimum edit distance. It is not NIST sclite's weighted
alignment (substitution 4, deletion 3, insertion 3), which can change the error total.
Here the total never depends on the rule; only the split into S, D and I does.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

OpKind = Literal["match", "sub", "del", "ins"]


@dataclass(frozen=True, slots=True)
class Op:
    """One step of an alignment. `ref` and `hyp` are token positions; a deletion has no
    hypothesis token and an insertion has no reference token."""

    kind: OpKind
    ref: int | None
    hyp: int | None


@dataclass(frozen=True, slots=True)
class EditCounts:
    hits: int = 0
    subs: int = 0
    dels: int = 0
    ins: int = 0

    @property
    def errors(self) -> int:
        return self.subs + self.dels + self.ins

    @property
    def ref_len(self) -> int:
        return self.hits + self.subs + self.dels

    @property
    def hyp_len(self) -> int:
        return self.hits + self.subs + self.ins

    def __add__(self, other: "EditCounts") -> "EditCounts":
        return EditCounts(
            self.hits + other.hits,
            self.subs + other.subs,
            self.dels + other.dels,
            self.ins + other.ins,
        )


def _costs(ref: np.ndarray, hyp: np.ndarray, error: int) -> np.ndarray:
    """The alignment table: entry [i, j] is the best cost of aligning the first i
    reference tokens with the first j hypothesis tokens. Filled one row at a time.

    An error costs `error` and a match costs -1. With `error` larger than any possible
    number of matches, the smallest cost has the fewest errors first and, among those,
    the most matches.
    """
    n, m = len(ref), len(hyp)
    table = np.empty((n + 1, m + 1), dtype=np.int64)
    insertions = np.arange(m + 1, dtype=np.int64) * error
    table[0] = insertions
    best = np.empty(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        above = table[i - 1]
        # The cheaper of a diagonal step (match or substitution) and a deletion ...
        best[0] = i * error
        diagonal = above[:-1] + np.where(hyp == ref[i - 1], -1, error)
        np.minimum(diagonal, above[1:] + error, out=best[1:])
        # ... and then insertions along the row: entry j is the smallest
        # best[k] + (j - k) * error.
        table[i] = np.minimum.accumulate(best - insertions) + insertions
    return table


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[Op]:
    """The alignment of two token sequences, in reading order: the fewest errors, and
    among those the most matches (the module docstring has the full rule)."""
    if list(ref) == list(hyp):
        return [Op("match", i, i) for i in range(len(ref))]
    ids: dict[str, int] = {}
    ref_ids = np.array([ids.setdefault(token, len(ids)) for token in ref], dtype=np.int64)
    hyp_ids = np.array([ids.setdefault(token, len(ids)) for token in hyp], dtype=np.int64)
    error = min(len(ref), len(hyp)) + 1  # more than there can be matches
    table = _costs(ref_ids, hyp_ids, error)
    ops: list[Op] = []
    i, j = len(ref), len(hyp)
    while i > 0 or j > 0:
        here = table[i, j]
        if i > 0 and j > 0:
            same = ref_ids[i - 1] == hyp_ids[j - 1]
            if here == table[i - 1, j - 1] + (-1 if same else error):
                ops.append(Op("match" if same else "sub", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i > 0 and here == table[i - 1, j] + error:
            ops.append(Op("del", i - 1, None))
            i -= 1
        else:
            ops.append(Op("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def count(ops: Iterable[Op]) -> EditCounts:
    hits = subs = dels = ins = 0
    for op in ops:
        if op.kind == "match":
            hits += 1
        elif op.kind == "sub":
            subs += 1
        elif op.kind == "del":
            dels += 1
        else:
            ins += 1
    return EditCounts(hits, subs, dels, ins)
