"""English: Whisper's normalizer behind our pre-steps.

Golden cases: every expected value follows from the copied source in
`asr_eval/normalize/_whisper/english.py`, step by step, not copied from its output.
"""

import hashlib
from pathlib import Path

import pytest
from hidden_characters import holds

from asr_eval.normalize import NormOptions, _whisper, normalize
from asr_eval.normalize.en import WHISPER_COMMIT, WHISPER_SHA256

KEEP = NormOptions(parentheses="keep")
NO_NUMBERS = NormOptions(numbers="as_written")

ENGLISH = [
    ("Hello, World!", "hello world"),
    # contractions are expanded, a hyphen is a space, and "dollars" becomes a sign
    ("I'm sure it's twenty-one dollars.", "i am sure it is $21"),
    ("It costs 2,300 dollars.", "it costs $2300"),
    ("twenty percent", "20%"),
    ("20%", "20%"),
    ("two thousand nineteen", "2019"),
    ("the first one", "the 1st one"),  # a lone 1 is written out again
    ("3.5 km", "3.5 km"),
    ("uh, I mean, um, yes", "i mean yes"),  # fillers go
    ("don't", "do not"),
    ("won't", "will not"),
    ("can't", "can not"),
    ("The colour of the theatre", "the color of the theater"),  # British to American
    ("my favourite programme", "my favorite program"),
    ("Mr. Smith's dog", "mister smith is dog"),  # Whisper reads every 's as "is"
    ("café", "cafe"),  # Whisper's English normalizer drops diacritics
    ("state-of-the-art", "state of the art"),
    ("five dollars", "$5"),
    ("$5", "$5"),
    (holds("\uff21\uff22\uff23", "U+FF21", "U+FF22", "U+FF23"), "abc"),  # full-width letters
    ("[UNK] okay <noise> fine", "okay fine"),
]


@pytest.mark.parametrize(("raw", "expected"), ENGLISH)
def test_english_golden(raw, expected):
    assert normalize(raw, "en") == expected


@pytest.mark.parametrize("point", [0x0027, 0x2019, 0x2018, 0x02BC, 0x00B4])
def test_a_curly_apostrophe_still_expands_the_contraction(point):
    """Whisper's rules know only the straight apostrophe; our pre-step unifies the marks.
    The marks are given by code point: U+2019 is the curly one."""
    assert normalize(f"I don{chr(point)}t know", "en") == "i do not know"


@pytest.mark.parametrize(
    ("raw", "dropped", "kept"),
    [
        (
            "the capital (Paris) is very large",
            "the capital is very large",
            "the capital paris is very large",
        ),
        ("the agency (NASA) said", "the agency said", "the agency nasa said"),
        ("bread (mostly rye), and cheese", "bread and cheese", "bread mostly rye and cheese"),
        ("no parentheses here", "no parentheses here", "no parentheses here"),
    ],
)
def test_english_parentheses(raw, dropped, kept):
    assert normalize(raw, "en") == dropped
    assert normalize(raw, "en", KEEP) == kept


@pytest.mark.parametrize(
    ("raw", "with_step", "without_step"),
    [
        ("twenty one dollars", "$21", "twenty one dollars"),
        ("$21", "$21", "$21"),
        ("feed the heron at five", "feed the heron at 5", "feed the heron at five"),
        ("feed the heron at 5", "feed the heron at 5", "feed the heron at 5"),
        ("two thousand nineteen", "2019", "two thousand nineteen"),
        ("no numbers here", "no numbers here", "no numbers here"),
    ],
)
def test_the_number_step_can_be_switched_off(raw, with_step, without_step):
    """With the step, digits and words meet. Without it they don't: that is the form used
    when English stands beside languages that have no number normalizer (docs/METRICS.md)."""
    assert normalize(raw, "en") == with_step
    assert normalize(raw, "en", NO_NUMBERS) == without_step


def test_switching_the_number_step_off_leaves_the_default_untouched():
    assert normalize("five", "en", NO_NUMBERS) == "five"
    assert normalize("five", "en") == "5"


def test_times_are_a_known_quirk_of_whispers_number_step():
    """`o` is a spoken zero for Whisper, so "five o'clock" reads as fifty. A reference and
    a hypothesis written the same way still match; "5:00" does not match either."""
    assert normalize("five o'clock", "en") == "50 clock"
    assert normalize("5 o'clock", "en") == "50 clock"
    assert normalize("5:00", "en") != "50 clock"


def test_a_trailing_ellipsis_leaves_no_token():
    """Whisper alone turns "wait..." into "wait ."; a token of periods is punctuation."""
    assert normalize("wait...", "en") == "wait"
    assert normalize("wait…", "en") == "wait"
    assert normalize("wait... what", "en") == "wait what"
    assert normalize("version 3.5", "en") == "version 3.5"  # a period inside a number stays


def test_english_empty_text():
    assert normalize("", "en") == ""
    assert normalize("(all in parentheses)", "en") == ""
    assert normalize("...", "en") == ""


def test_the_copied_whisper_files_are_unchanged():
    """The files are OpenAI's at WHISPER_COMMIT, byte for byte (_whisper/README.md)."""
    folder = Path(_whisper.__file__).parent
    for name, expected in WHISPER_SHA256.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected, name
    assert WHISPER_COMMIT in (folder / "README.md").read_text(encoding="utf-8")
