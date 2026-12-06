"""Seeded, deterministic selection: speaker splits, caps, the reporting minimum and disjointness.

Every seeded choice ranks items by sha256("<seed>/<namespace>/<key>"). The ranking is the
same on every machine and every Python or numpy version. A different seed or namespace
gives an unrelated order, so one slice's cap doesn't echo another's.
"""

import hashlib
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from asr_eval.config import Rules
from asr_eval.data.manifest import SPLITS, Split


def rank_key(seed: int, namespace: str, key: str) -> str:
    return hashlib.sha256(f"{seed}/{namespace}/{key}".encode()).hexdigest()


def ranked(keys: Iterable[str], *, seed: int, namespace: str) -> list[str]:
    """`keys` in seeded order (lowest hash first)."""
    return sorted(keys, key=lambda key: rank_key(seed, namespace, key))


def seeded_fraction(seed: int, namespace: str, key: str) -> Fraction:
    """A seeded number in [0, 1), exact: the first 64 bits of the rank hash over 2**64."""
    return Fraction(int(rank_key(seed, namespace, key)[:16], 16), 2**64)


def systematic_allocation(
    total: int, weights: Sequence[tuple[str, int]], offset: Fraction
) -> dict[str, int]:
    """Split `total` seats over the strata in `weights`, in that order, by systematic sampling.

    Let C_k be the exact cumulative quota total * (w_1 + ... + w_k) / W. Stratum k gets
    floor(C_k + offset) - floor(C_(k-1) + offset) seats, for an offset in [0, 1).
    - Every stratum gets the floor or the ceiling of its quota total * w_k / W.
    - The seats add up to `total`.
    - Over a uniform offset, each stratum's expected seats are exactly its quota.
    So a stratum with a quota below one seat is drawn with that probability, instead of
    losing to bigger strata every time (as largest remainder would make it).
    """
    weight_sum = sum(weight for _, weight in weights)
    if total < 0 or total > weight_sum:
        raise ValueError(f"can't allocate {total} slots over a total weight of {weight_sum}")
    if not 0 <= offset < 1:
        raise ValueError(f"the offset must be in [0, 1), got {offset}")
    seats: dict[str, int] = {}
    cumulative = 0
    previous = 0  # floor(0 + offset)
    for key, weight in weights:
        cumulative += weight
        point = math.floor(Fraction(total * cumulative, weight_sum) + offset)
        seats[key] = point - previous
        previous = point
    return seats


def seeded_allocation(
    total: int, weights: Mapping[str, int], *, seed: int, namespace: str
) -> dict[str, int]:
    """`systematic_allocation` with the strata in seeded order and a seeded offset."""
    order = ranked(weights, seed=seed, namespace=f"{namespace}/order")
    offset = seeded_fraction(seed, namespace, "offset")
    return systematic_allocation(total, [(key, weights[key]) for key in order], offset)


def largest_remainder(
    total: int, weights: Mapping[str, int], *, seed: int, namespace: str
) -> dict[str, int]:
    """Split `total` whole slots across `weights` in proportion (Hamilton's method).

    Each key first gets floor(total * w / W). The leftover slots go to the largest
    remainders, ties broken by seeded rank. Exact integer arithmetic, so the result never
    depends on float rounding. With total <= W, no key gets more than its weight.
    """
    weight_sum = sum(weights.values())
    if total < 0 or total > weight_sum:
        raise ValueError(f"can't allocate {total} slots over a total weight of {weight_sum}")
    if total == 0:
        return dict.fromkeys(weights, 0)
    shares = {key: divmod(total * weight, weight_sum) for key, weight in weights.items()}
    allocation = {key: share for key, (share, _) in shares.items()}
    leftover = total - sum(allocation.values())
    order = sorted(weights, key=lambda key: (-shares[key][1], rank_key(seed, namespace, key)))
    for key in order[:leftover]:
        allocation[key] += 1
    return allocation


def split_speakers(
    speaker_groups: Mapping[str, str], *, n_test: int, n_dev: int, seed: int, namespace: str
) -> dict[str, Split]:
    """Put `n_test` speakers in test and `n_dev` in dev, stratified by group; the rest train.

    `speaker_groups` maps each speaker to its stratum (such as gender). Test and dev seats
    are shared out across groups by largest remainder, test first. Within a group, speakers
    are taken in seeded order.
    """
    if n_test + n_dev > len(speaker_groups):
        raise ValueError(
            f"{namespace}: {len(speaker_groups)} speakers can't fill {n_test} test"
            f" and {n_dev} dev seats"
        )
    members: dict[str, list[str]] = defaultdict(list)
    for speaker, group in speaker_groups.items():
        members[group].append(speaker)
    sizes = {group: len(speakers) for group, speakers in members.items()}
    test_seats = largest_remainder(n_test, sizes, seed=seed, namespace=f"{namespace}/test")
    remaining = {group: sizes[group] - test_seats[group] for group in sizes}
    dev_seats = largest_remainder(n_dev, remaining, seed=seed, namespace=f"{namespace}/dev")
    assignment: dict[str, Split] = {}
    for group, speakers in members.items():
        order = ranked(speakers, seed=seed, namespace=f"{namespace}/{group}")
        n_t, n_d = test_seats[group], dev_seats[group]
        for i, speaker in enumerate(order):
            assignment[speaker] = "test" if i < n_t else "dev" if i < n_t + n_d else "train"
    return assignment


def assign_units(
    units: Iterable[str],
    *,
    required_test: Iterable[str],
    candidates: Iterable[str],
    n_test: int,
    n_dev: int,
    seed: int,
    namespace: str,
) -> dict[str, Split]:
    """Assign whole units (for ASCEND: conversations and their speakers) to splits.

    The `required_test` units go to test. Then, in seeded order among `candidates`, the
    first `n_test` join test and the next `n_dev` go to dev. Every other unit is train.
    """
    units = list(units)
    required = set(required_test)
    pool = [unit for unit in candidates if unit not in required]
    unknown = (required | set(pool)) - set(units)
    if unknown:
        raise ValueError(f"{namespace}: unknown units {sorted(unknown)}")
    if n_test + n_dev > len(pool):
        raise ValueError(f"{namespace}: {len(pool)} candidate units for {n_test + n_dev} seats")
    order = ranked(pool, seed=seed, namespace=namespace)
    assignment: dict[str, Split] = dict.fromkeys(units, "train")
    for unit in [*required, *order[:n_test]]:
        assignment[unit] = "test"
    for unit in order[n_test : n_test + n_dev]:
        assignment[unit] = "dev"
    return assignment


def stratified_cap[T](
    items: Sequence[T],
    cap: int,
    *,
    stratum: Callable[[T], str],
    key: Callable[[T], str],
    seed: int,
    namespace: str,
) -> list[T]:
    """Keep at most `cap` items, stratified (by speaker; FLEURS: by sentence).

    Each stratum keeps a share proportional to its size, by seeded systematic allocation:
    the floor or the ceiling of its quota, so a speaker with a single clip has the same
    chance as any other clip. Within a stratum, the items with the lowest seeded rank are
    kept. Order is preserved, and nothing changes when there are `cap` items or fewer.
    """
    if len(items) <= cap:
        return list(items)
    groups: dict[str, list[T]] = defaultdict(list)
    for item in items:
        groups[stratum(item)].append(item)
    quotas = seeded_allocation(
        cap, {name: len(group) for name, group in groups.items()}, seed=seed, namespace=namespace
    )
    keep: set[str] = set()
    for name, group in groups.items():
        order = sorted(group, key=lambda item: rank_key(seed, namespace, key(item)))
        keep.update(key(item) for item in order[: quotas[name]])
    return [item for item in items if key(item) in keep]


@dataclass(frozen=True)
class Counts:
    """The n's of a slice and split: utterances, speakers, hours."""

    utterances: int
    speakers: int | None  # None when the source has no speaker IDs (FLEURS)
    sentences: int | None  # distinct sentence IDs, where the bootstrap resamples them
    seconds: float

    @property
    def hours(self) -> float:
        return self.seconds / 3600

    @property
    def mean_duration_s(self) -> float:
        return self.seconds / self.utterances if self.utterances else 0.0


def count(
    durations: Sequence[float],
    speakers: Sequence[str | None],
    sentences: Sequence[str] | None = None,
) -> Counts:
    known = [speaker for speaker in speakers if speaker is not None]
    if known and len(known) != len(speakers):
        raise ValueError("speaker IDs must be all present or all missing within a slice")
    return Counts(
        utterances=len(durations),
        speakers=len(set(known)) if known else None,
        sentences=len(set(sentences)) if sentences is not None else None,
        seconds=float(sum(durations)),
    )


def meets_thresholds(counts: Counts, rules: Rules) -> bool:
    """The reporting minimum: >= 10 speakers and >= 200 utterances. Without speaker IDs
    (FLEURS), utterances only."""
    if counts.utterances < rules.min_utterances:
        return False
    return counts.speakers is None or counts.speakers >= rules.min_speakers


class OverlapError(ValueError):
    """The same speaker (or conversation) appears in more than one split."""


def split_overlaps(
    keys_by_split: Mapping[Split, Iterable[str]],
) -> dict[tuple[Split, Split], set[str]]:
    """For each pair of splits, the keys they share. Empty when the splits are disjoint."""
    sets = {split: set(keys) for split, keys in keys_by_split.items()}
    found = {}
    for a, b in combinations([s for s in SPLITS if s in sets], 2):
        shared = sets[a] & sets[b]
        if shared:
            found[(a, b)] = shared
    return found


def assert_disjoint(what: str, keys_by_split: Mapping[Split, Iterable[str]]) -> None:
    overlaps = split_overlaps(keys_by_split)
    if overlaps:
        details = "; ".join(
            f"{a}/{b}: {len(keys)} shared, e.g. {sorted(keys)[:3]}"
            for (a, b), keys in overlaps.items()
        )
        raise OverlapError(f"{what} are not disjoint across splits ({details})")
