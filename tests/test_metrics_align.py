"""Tokenizers and the aligner. Expected values are stated case by case; random inputs are
checked against jiwer and a plain textbook table."""

import random

import jiwer
import pytest

from asr_eval.metrics import METRIC_VERSION, tokenize
from asr_eval.metrics.align import EditCounts, Op, align, count


def ops_of(ref: str, hyp: str) -> list[tuple[str, int | None, int | None]]:
    return [(op.kind, op.ref, op.hyp) for op in align(ref.split(), hyp.split())]


def counts_of(ref: str, hyp: str) -> tuple[int, int, int, int]:
    counts = count(align(ref.split(), hyp.split()))
    return counts.hits, counts.subs, counts.dels, counts.ins


# --- tokenizers ------------------------------------------------------------------------------


def test_words():
    assert tokenize.words("le chat dort") == ["le", "chat", "dort"]
    assert tokenize.words("") == []


def test_chars_skip_spaces_and_count_code_points():
    assert tokenize.chars("東京 都") == ["東", "京", "都"]
    assert tokenize.chars("한글") == ["한", "글"]  # one syllable block is one character
    assert tokenize.chars("ガ") == ["ガ"]  # a kana with its voicing mark, composed
    assert tokenize.chars("") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # the mixed case: four characters and two words
        ("我今天去 shopping mall", ["我", "今", "天", "去", "shopping", "mall"]),
        ("我今天去shopping mall", ["我", "今", "天", "去", "shopping", "mall"]),  # no space needed
        ("i dont know 这个", ["i", "dont", "know", "这", "个"]),
        ("iphone13 很贵", ["iphone13", "很", "贵"]),  # letters and digits in one run
        ("3d打印", ["3d", "打", "印"]),
        ("3000 块", ["3000", "块"]),
        ("人々 コーヒー", ["人", "々", "コ", "ー", "ヒ", "ー"]),  # repeat and long-vowel marks
        ("한글 ok", ["한", "글", "ok"]),
        ("hello world", ["hello", "world"]),
        ("", []),
    ],
)
def test_mixed_tokens(text, expected):
    assert tokenize.mixed(text) == expected


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("我", "cjk"),
        ("あ", "cjk"),
        ("ー", "cjk"),
        ("한", "cjk"),
        ("shopping", "latin"),
        ("café", "latin"),
        ("iphone13", "latin"),
        ("2019", "digit"),
        ("3d", "latin"),
        ("%", "other"),
        ("我们", "cjk"),  # a Chinese word met by a word-level metric
        ("ok我", "latin"),
        ("", "other"),
    ],
)
def test_token_class(token, expected):
    assert tokenize.token_class(token) == expected


# --- alignment: golden cases -----------------------------------------------------------------


def test_one_substitution_and_one_deletion():
    # a=a, b->x, c=c, d is missing
    assert ops_of("a b c d", "a x c") == [
        ("match", 0, 0),
        ("sub", 1, 1),
        ("match", 2, 2),
        ("del", 3, None),
    ]
    assert counts_of("a b c d", "a x c") == (2, 1, 1, 0)


def test_identical_sequences_are_all_matches():
    assert ops_of("a b c", "a b c") == [("match", 0, 0), ("match", 1, 1), ("match", 2, 2)]


def test_empty_hypothesis_is_all_deletions():
    assert ops_of("a b c", "") == [("del", 0, None), ("del", 1, None), ("del", 2, None)]


def test_empty_reference_is_all_insertions():
    assert ops_of("", "x y") == [("ins", None, 0), ("ins", None, 1)]
    assert counts_of("", "x y") == (0, 0, 0, 2)


def test_both_empty():
    assert ops_of("", "") == []
    assert counts_of("", "") == (0, 0, 0, 0)


def test_an_insertion_at_the_start():
    assert ops_of("a b c", "x a b c") == [
        ("ins", None, 0),
        ("match", 0, 1),
        ("match", 1, 2),
        ("match", 2, 3),
    ]


def test_a_deletion_in_the_middle():
    assert counts_of("the cat sat", "the sat") == (2, 0, 1, 0)
    assert ops_of("the cat sat", "the sat")[1] == ("del", 1, None)


def test_a_dropped_and_an_added_word_keep_the_word_between_them_matched():
    """The golden case for the tie rule. `the cat sat on mat` against `the cat on the mat`
    is two errors either way: two substitutions (sat -> on, on -> the) with three
    matches, or sat dropped and the added with four. The rule takes the most matches:

        the cat sat on  .  mat
        the cat  .  on the mat
    """
    assert counts_of("the cat sat on mat", "the cat on the mat") == (4, 0, 1, 1)
    assert ops_of("the cat sat on mat", "the cat on the mat") == [
        ("match", 0, 0),
        ("match", 1, 1),
        ("del", 2, None),
        ("match", 3, 2),
        ("ins", None, 3),
        ("match", 4, 4),
    ]


def test_tie_break_prefers_the_most_matches():
    """`a b` against `b a` costs 2 either way: two substitutions and no match, or one
    match with a deletion and an insertion. The rule takes the match."""
    assert counts_of("a b", "b a") == (1, 0, 1, 1)
    # walking back from the end: b is deleted, a matches, and the first b is an insertion
    assert ops_of("a b", "b a") == [("ins", None, 0), ("match", 0, 1), ("del", 1, None)]


def test_more_matches_never_cost_an_extra_error():
    """`a b c` against `c a b`: keeping a and b matched costs 2 (c dropped at the end,
    c added at the start). Three substitutions would cost 3, so they are never chosen;
    and no rule here ever trades an extra error for a match."""
    assert counts_of("a b c", "c a b") == (2, 0, 1, 1)
    # one error, a substitution: matching x would need a deletion and an insertion, 2 errors
    assert counts_of("x y", "y y") == (1, 1, 0, 0)


def test_tie_break_walks_back_from_the_end():
    """With no match to gain, the second step decides. `a` against `b c`: the
    substitution lands on the last pair and the insertion before it."""
    assert ops_of("a", "b c") == [("ins", None, 0), ("sub", 0, 1)]
    assert ops_of("b c", "a") == [("del", 0, None), ("sub", 1, 0)]


def test_repeated_tokens():
    # the last "a" matches; the first is the one deleted
    assert ops_of("a a", "a") == [("del", 0, None), ("match", 1, 0)]
    assert ops_of("a", "a a") == [("ins", None, 0), ("match", 0, 1)]


def test_character_alignment():
    ops = align(tokenize.chars("東京都"), tokenize.chars("京都"))
    assert [(op.kind, op.ref, op.hyp) for op in ops] == [
        ("del", 0, None),
        ("match", 1, 0),
        ("match", 2, 1),
    ]


def test_edit_counts_lengths_and_sum():
    counts = EditCounts(hits=2, subs=1, dels=1, ins=3)
    assert counts.errors == 5
    assert counts.ref_len == 4
    assert counts.hyp_len == 6
    assert counts + EditCounts(hits=1, ins=1) == EditCounts(hits=3, subs=1, dels=1, ins=4)
    assert count([Op("match", 0, 0), Op("ins", None, 1)]) == EditCounts(hits=1, ins=1)


def test_metric_version_is_a_string_for_score_files():
    assert isinstance(METRIC_VERSION, str) and METRIC_VERSION


# --- alignment: checked against other implementations ----------------------------------------


def textbook_distance(ref: list[str], hyp: list[str]) -> int:
    """The Levenshtein table as every textbook writes it, one cell at a time."""
    previous = list(range(len(hyp) + 1))
    for i, ref_token in enumerate(ref, start=1):
        current = [i]
        for j, hyp_token in enumerate(hyp, start=1):
            current.append(
                min(
                    previous[j - 1] + (ref_token != hyp_token),
                    previous[j] + 1,
                    current[j - 1] + 1,
                )
            )
        previous = current
    return previous[-1]


def textbook_best(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    """The fewest errors and, among alignments with that many, the most matches: the same
    table, one cell at a time, comparing (errors, -matches) pairs."""
    previous = [(j, 0) for j in range(len(hyp) + 1)]
    for i, ref_token in enumerate(ref, start=1):
        current = [(i, 0)]
        for j, hyp_token in enumerate(hyp, start=1):
            errors, matches = previous[j - 1]
            diagonal = (errors, matches - 1) if ref_token == hyp_token else (errors + 1, matches)
            deletion = (previous[j][0] + 1, previous[j][1])
            insertion = (current[j - 1][0] + 1, current[j - 1][1])
            current.append(min(diagonal, deletion, insertion))
        previous = current
    errors, negative_matches = previous[-1]
    return errors, -negative_matches


def random_pairs(seed: int, n: int) -> list[tuple[list[str], list[str]]]:
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        alphabet = "abcdef"[: rng.randint(1, 6)]
        ref = [rng.choice(alphabet) for _ in range(rng.randint(0, 14))]
        hyp = [rng.choice(alphabet) for _ in range(rng.randint(0, 14))]
        pairs.append((ref, hyp))
    return pairs


@pytest.mark.parametrize(("ref", "hyp"), random_pairs(seed=7, n=300))
def test_alignment_is_a_valid_and_optimal_edit_script(ref, hyp):
    ops = align(ref, hyp)
    # valid: the steps walk both sequences in order, and say what they claim to say
    assert [op.ref for op in ops if op.ref is not None] == list(range(len(ref)))
    assert [op.hyp for op in ops if op.hyp is not None] == list(range(len(hyp)))
    for op in ops:
        if op.kind == "match":
            assert ref[op.ref] == hyp[op.hyp]
        elif op.kind == "sub":
            assert ref[op.ref] != hyp[op.hyp]
        elif op.kind == "del":
            assert op.hyp is None
        else:
            assert op.ref is None
    # optimal: no alignment has fewer errors, and none with as few has more matches
    counts = count(ops)
    assert counts.errors == textbook_distance(ref, hyp)
    assert (counts.errors, counts.hits) == textbook_best(ref, hyp)
    assert counts.ref_len == len(ref)
    assert counts.hyp_len == len(hyp)


TIED_CASES = [
    ("the cat sat on mat", "the cat on the mat"),
    ("a b", "b a"),
    ("a b c", "c a b"),
    ("a b c d", "a x d y"),
    ("x y", "y y"),
    ("a", "b c"),
    ("a a", "a"),
]


def word_pairs(seed: int, n: int) -> list[tuple[list[str], list[str]]]:
    """Sentence-like pairs: a reference, and a hypothesis with words dropped, swapped,
    changed and added, which is where alignments tie."""
    rng = random.Random(seed)
    vocabulary = ["the", "a", "cat", "dog", "sat", "on", "mat", "is", "it", "to", "of", "and"]
    pairs = []
    for _ in range(n):
        ref = [rng.choice(vocabulary) for _ in range(rng.randint(1, 25))]
        hyp = []
        for word in ref:
            roll = rng.random()
            if roll < 0.12:
                continue
            hyp.append(rng.choice(vocabulary) if roll < 0.24 else word)
            if roll > 0.88:
                hyp.append(rng.choice(vocabulary))
        if rng.random() < 0.3 and len(hyp) > 1:
            k = rng.randrange(len(hyp) - 1)
            hyp[k], hyp[k + 1] = hyp[k + 1], hyp[k]
        pairs.append((ref, hyp))
    return pairs


@pytest.mark.parametrize(
    ("ref", "hyp"),
    [(ref.split(), hyp.split()) for ref, hyp in TIED_CASES]
    + [pair for pair in random_pairs(seed=11, n=300) if pair[0]]
    + word_pairs(seed=5, n=400),
)
def test_total_errors_equal_jiwers(ref, hyp):
    """jiwer is the oracle for the total, on every input: the tie rule works inside the
    minimum edit distance and never changes it. jiwer's split into S, D and I may differ
    from ours where alignments tie, so only what cannot differ is compared."""
    ours = count(align(ref, hyp))
    theirs = jiwer.process_words(" ".join(ref), " ".join(hyp))
    assert ours.errors == theirs.substitutions + theirs.deletions + theirs.insertions
    assert ours.ins - ours.dels == theirs.insertions - theirs.deletions
    assert ours.hits >= theirs.hits  # no best alignment has more matches than ours
    assert (ours.errors, ours.hits) == textbook_best(ref, hyp)


def test_long_sequences():
    rng = random.Random(3)
    ref = [rng.choice("abcdefghij") for _ in range(400)]
    hyp = [token for token in ref if rng.random() > 0.1]
    counts = count(align(ref, hyp))
    assert counts.errors == len(ref) - len(hyp) == counts.dels
    assert counts.errors == textbook_distance(ref, hyp)
