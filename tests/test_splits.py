"""Seeded selection: hand-checked allocations, speaker and unit splits, caps, thresholds."""

import hashlib
import math
import random
from collections import Counter
from fractions import Fraction

import pytest

from asr_eval.config import Rules
from asr_eval.data.splits import (
    Counts,
    OverlapError,
    assert_disjoint,
    assign_units,
    count,
    largest_remainder,
    meets_thresholds,
    rank_key,
    ranked,
    seeded_allocation,
    split_overlaps,
    split_speakers,
    stratified_cap,
    systematic_allocation,
)

RULES = Rules(
    min_speakers=10,
    min_utterances=200,
    cap=1000,
    min_duration_s=0.3,
    max_duration_s=30.0,
    duration_tolerance_s=0.1,
)


# --- Ranking ----------------------------------------------------------------------------


def test_rank_key_is_sha256_of_seed_namespace_key():
    expected = hashlib.sha256(b"1234/es/slr/ar/test/openslr/x").hexdigest()
    assert rank_key(1234, "es/slr/ar/test", "openslr/x") == expected


def test_ranked_depends_on_seed_and_namespace():
    keys = [f"k{i}" for i in range(50)]
    base = ranked(keys, seed=1, namespace="a")
    assert sorted(base) == sorted(keys)
    assert ranked(keys, seed=1, namespace="a") == base
    assert ranked(keys, seed=2, namespace="a") != base
    assert ranked(keys, seed=1, namespace="b") != base


# --- Largest remainder (hand-checked) ---------------------------------------------------


def test_largest_remainder_golden():
    # 4 slots over 5/3/2 (total 10): exact shares 2.0, 1.2, 0.8 -> floors 2, 1, 0; the
    # leftover slot goes to the largest remainder, C (0.8).
    assert largest_remainder(4, {"A": 5, "B": 3, "C": 2}, seed=0, namespace="n") == {
        "A": 2,
        "B": 1,
        "C": 1,
    }


def test_largest_remainder_gender_seats():
    # 10 test seats over 28 F / 13 M: 6.83 and 3.17 -> floors 6, 3; the leftover goes to F.
    assert largest_remainder(10, {"F": 28, "M": 13}, seed=0, namespace="n") == {"F": 7, "M": 3}
    # 4 dev seats over the remaining 21 F / 10 M: 2.71 and 1.29 -> 3 F, 1 M.
    assert largest_remainder(4, {"F": 21, "M": 10}, seed=0, namespace="n") == {"F": 3, "M": 1}


def test_largest_remainder_ties_follow_the_seed():
    # 1 slot over two equal weights: a tie, broken by seeded rank.
    winners = {
        max(allocation, key=allocation.get)
        for seed in range(20)
        for allocation in [largest_remainder(1, {"A": 1, "B": 1}, seed=seed, namespace="n")]
    }
    assert winners == {"A", "B"}


@pytest.mark.parametrize("total", [0, 1, 7, 10])
def test_largest_remainder_sums_and_respects_weights(total):
    weights = {"A": 4, "B": 3, "C": 2, "D": 1}
    allocation = largest_remainder(total, weights, seed=3, namespace="n")
    assert sum(allocation.values()) == total
    assert all(allocation[key] <= weights[key] for key in weights)


def test_largest_remainder_rejects_too_many_slots():
    with pytest.raises(ValueError, match="can't allocate"):
        largest_remainder(4, {"A": 2, "B": 1}, seed=0, namespace="n")


# --- Systematic allocation (the cap; hand-checked) --------------------------------------

ABC = [("A", 5), ("B", 3), ("C", 2)]


@pytest.mark.parametrize(
    ("offset", "seats"),
    [
        # Cumulative quotas 4*5/10 = 2, 4*8/10 = 3.2, 4*10/10 = 4.
        # Offset 1/2: floors of 2.5, 3.7, 4.5 are 2, 3, 4, so the seats are 2, 1, 1.
        (Fraction(1, 2), {"A": 2, "B": 1, "C": 1}),
        # Offset 9/10: floors of 2.9, 4.1, 4.9 are 2, 4, 4, so the seats are 2, 2, 0.
        (Fraction(9, 10), {"A": 2, "B": 2, "C": 0}),
        # Offset 0: floors of 2, 3.2, 4 are 2, 3, 4.
        (Fraction(0), {"A": 2, "B": 1, "C": 1}),
    ],
)
def test_systematic_allocation_golden(offset, seats):
    assert systematic_allocation(4, ABC, offset) == seats


@pytest.mark.parametrize(
    ("offset", "winner"),
    [
        # 1 seat over A, B, C (1 clip each) and D (3 clips): cumulative quotas 1/6, 2/6, 3/6, 1.
        # Offset 3/5: 0.77, 0.93, 1.1, 1.6 -> floors 0, 0, 1, 1 -> C takes the seat.
        (Fraction(3, 5), "C"),
        # Offset 1/5: 0.37, 0.53, 0.7, 1.2 -> floors 0, 0, 0, 1 -> D takes the seat.
        (Fraction(1, 5), "D"),
    ],
)
def test_small_strata_can_win_a_seat(offset, winner):
    seats = systematic_allocation(1, [("A", 1), ("B", 1), ("C", 1), ("D", 3)], offset)
    assert seats == {key: int(key == winner) for key in "ABCD"}


def test_systematic_allocation_gives_floor_or_ceiling_and_the_exact_total():
    rng = random.Random(0)
    for _ in range(200):
        weights = [(f"s{i}", rng.randint(1, 9)) for i in range(rng.randint(1, 30))]
        total = rng.randint(0, sum(w for _, w in weights))
        offset = Fraction(rng.randrange(1000), 1000)
        seats = systematic_allocation(total, weights, offset)
        weight_sum = sum(w for _, w in weights)
        assert sum(seats.values()) == total
        for key, weight in weights:
            quota = Fraction(total * weight, weight_sum)
            assert seats[key] in (math.floor(quota), math.ceil(quota))


def test_systematic_allocation_rejects_bad_input():
    with pytest.raises(ValueError, match="can't allocate"):
        systematic_allocation(11, ABC, Fraction(0))
    with pytest.raises(ValueError, match="offset"):
        systematic_allocation(1, ABC, Fraction(1))


def test_seeded_allocation_is_fair_to_small_strata():
    # With largest remainder, D (3 clips) would take the only seat every time.
    weights = {"A": 1, "B": 1, "C": 1, "D": 3}
    wins = Counter(
        next(k for k, n in seeded_allocation(1, weights, seed=1234, namespace=f"n{i}").items() if n)
        for i in range(600)
    )
    assert 240 <= wins["D"] <= 360  # expected 300 (quota 1/2)
    assert all(60 <= wins[key] <= 140 for key in "ABC")  # expected 100 each (quota 1/6)


# --- Speaker split ----------------------------------------------------------------------


def speakers(n_female, n_male):
    groups = {f"arf_{i:05d}": "female" for i in range(n_female)}
    groups.update({f"arm_{i:05d}": "male" for i in range(n_male)})
    return groups


def test_split_speakers_counts_and_strata():
    groups = speakers(28, 13)  # AR without the weather IDs
    assignment = split_speakers(groups, n_test=10, n_dev=4, seed=1234, namespace="openslr/ar")
    by_split = Counter(assignment.values())
    assert by_split == {"test": 10, "dev": 4, "train": 27}
    test_genders = Counter(groups[s] for s, split in assignment.items() if split == "test")
    dev_genders = Counter(groups[s] for s, split in assignment.items() if split == "dev")
    assert test_genders == {"female": 7, "male": 3}
    assert dev_genders == {"female": 3, "male": 1}


def test_split_speakers_is_deterministic_and_seeded():
    groups = speakers(16, 17)
    a = split_speakers(groups, n_test=10, n_dev=4, seed=1234, namespace="openslr/co")
    assert split_speakers(groups, n_test=10, n_dev=4, seed=1234, namespace="openslr/co") == a
    assert split_speakers(groups, n_test=10, n_dev=4, seed=99, namespace="openslr/co") != a


def test_split_speakers_rejects_too_few_speakers():
    with pytest.raises(ValueError, match="can't fill"):
        split_speakers(speakers(5, 0), n_test=10, n_dev=4, seed=0, namespace="openslr/pr")


# --- Unit split (ASCEND) ----------------------------------------------------------------


def test_assign_units():
    units = ["u1", "u2", "u3", "u4", "u5", "g1"]
    assignment = assign_units(
        units,
        required_test=["u1"],
        candidates=["u1", "u2", "u3", "u4", "u5"],
        n_test=2,
        n_dev=1,
        seed=1234,
        namespace="ascend",
    )
    assert assignment["u1"] == "test"
    assert assignment["g1"] == "train"  # not a candidate
    assert Counter(assignment.values()) == {"test": 3, "dev": 1, "train": 2}


def test_assign_units_rejects_too_few_candidates():
    with pytest.raises(ValueError, match="candidate units"):
        assign_units(
            ["u1", "u2"],
            required_test=[],
            candidates=["u1", "u2"],
            n_test=2,
            n_dev=1,
            seed=0,
            namespace="n",
        )


def test_assign_units_rejects_unknown_units():
    with pytest.raises(ValueError, match="unknown units"):
        assign_units(
            ["u1"],
            required_test=["zz"],
            candidates=["u1"],
            n_test=0,
            n_dev=0,
            seed=0,
            namespace="n",
        )


# --- Stratified cap ---------------------------------------------------------------------


def items(spec):
    """spec: {speaker: n_utterances} -> [(utt_id, speaker), ...]"""
    return [(f"{spk}-{i:03d}", spk) for spk, n in spec.items() for i in range(n)]


def cap(pool, limit, seed=1234, namespace="slice/test"):
    return stratified_cap(
        pool, limit, stratum=lambda x: x[1], key=lambda x: x[0], seed=seed, namespace=namespace
    )


def test_cap_gives_each_speaker_the_floor_or_ceiling_of_its_share():
    # 4 of 10 utterances: quotas A 2, B 1.2, C 0.8.
    for seed in range(20):
        kept = Counter(spk for _, spk in cap(items({"A": 5, "B": 3, "C": 2}), 4, seed=seed))
        assert sum(kept.values()) == 4
        assert kept["A"] == 2
        assert kept["B"] in (1, 2)
        assert kept["C"] in (0, 1)


def test_cap_keeps_single_clip_speakers_in_proportion():
    # 3,000 one-clip speakers and 10 speakers with 100 clips: 4,000 clips, cap 1,000.
    # The big speakers' quotas are whole (25 each), so the small ones share exactly 750
    # seats. Largest remainder gave them none.
    spec = {f"one{i:04d}": 1 for i in range(3000)} | {f"big{i}": 100 for i in range(10)}
    kept = Counter(spk for _, spk in cap(items(spec), 1000))
    assert sum(n for spk, n in kept.items() if spk.startswith("one")) == 750
    assert all(kept[f"big{i}"] == 25 for i in range(10))


def test_cap_keeps_order_and_is_deterministic():
    pool = items({"A": 600, "B": 300, "C": 150})
    kept = cap(pool, 1000)
    assert len(kept) == 1000
    assert kept == [x for x in pool if x in set(kept)]
    assert cap(pool, 1000) == kept
    assert cap(pool, 1000, seed=7) != kept


@pytest.mark.parametrize("n", [999, 1000])
def test_no_cap_at_or_below_the_limit(n):
    pool = items({"A": n})
    assert cap(pool, 1000) == pool


def test_cap_of_1001_drops_one():
    assert len(cap(items({"A": 600, "B": 401}), 1000)) == 1000


# --- Counts and thresholds (hand-checked) -----------------------------------------------


@pytest.mark.parametrize(
    ("n_utts", "n_speakers", "ok"),
    [(200, 10, True), (1000, 9, False), (199, 10, False), (200, None, True), (199, None, False)],
)
def test_thresholds(n_utts, n_speakers, ok):
    counts = Counts(utterances=n_utts, speakers=n_speakers, sentences=None, seconds=1.0)
    assert meets_thresholds(counts, RULES) is ok


def test_count():
    counts = count([1.0, 2.0, 3.0], ["a", "b", "a"])
    assert counts == Counts(utterances=3, speakers=2, sentences=None, seconds=6.0)
    assert counts.mean_duration_s == 2.0
    assert counts.hours == pytest.approx(6 / 3600)


def test_count_without_speakers_uses_sentences():
    counts = count([1.0, 1.0, 1.0], [None, None, None], sentences=["s1", "s1", "s2"])
    assert (counts.speakers, counts.sentences) == (None, 2)


def test_count_rejects_partial_speaker_ids():
    with pytest.raises(ValueError, match="all present or all missing"):
        count([1.0, 1.0], ["a", None])


# --- Disjointness -----------------------------------------------------------------------


def test_disjoint_splits_pass():
    assert_disjoint("speakers", {"train": ["a", "b"], "dev": ["c"], "test": ["d"]})


def test_overlap_is_reported_with_examples():
    keys = {"train": ["a", "b", "x"], "dev": ["c"], "test": ["x", "d"]}
    assert split_overlaps(keys) == {("train", "test"): {"x"}}
    with pytest.raises(OverlapError, match=r"train/test: 1 shared, e.g. \['x'\]"):
        assert_disjoint("speakers", keys)
