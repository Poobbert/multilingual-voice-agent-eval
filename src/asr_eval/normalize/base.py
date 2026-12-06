"""The normalization steps every language shares (docs/METRICS.md).

A reference and a hypothesis go through the same function, so a rule can only remove a
difference in how something is written, never one in what was said.

The steps, in order:

1. Unicode NFKC, and invisible format characters removed. Apostrophe look-alikes become `'`.
2. Tags removed with their content: `[UNK]`, `<noise>`.
3. Parentheses: the words inside are dropped (the default, Whisper's convention) or kept.
   Two more rules keep one kind and drop the other, by whether the parentheses hold a
   Chinese character: `keep_cjk` and `keep_latin`.
4. Lowercase. A dotted capital `İ` becomes a plain `i`, not `i` plus a combining dot.
5. Digit groups joined: `19 500`, `19.500` and `19,500` all become `19500`.
6. Punctuation and symbols (Unicode categories P and S) become a space. A space, not
   nothing: deleting the mark would glue `l'homme` into `lhomme`.
7. Whitespace collapsed.

`start` is steps 1–3 and `finish` is steps 5–7; a language module puts its own steps
between or after them. Diacritics are kept: NFKC composes them and category M is untouched.
English is the exception to all of this: it goes through Whisper's own normalizer (`en.py`).
"""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Literal

from asr_eval.config import NumberHandling, Parentheses
from asr_eval.metrics.tokenize import is_cjk

# Recorded in every score file. Bump it whenever a change here, in a language module, in the
# vendored Whisper files or in a pinned package below could change a normalized string.
NORM_VERSION = "4"

# Packages whose data decides part of the output: OpenCC's character tables and the
# Japanese dictionary. A test compares these with what is installed, so an upgrade can't
# change scores without a NORM_VERSION bump.
NORM_PINS: dict[str, str] = {"opencc": "1.4.2", "fugashi": "1.5.2", "unidic-lite": "1.0.8"}


@dataclass(frozen=True)
class NormOptions:
    """Which variant of a normalizer to use. The defaults are what the headline numbers use;
    every other value exists for a sensitivity row."""

    # Words inside parentheses: "drop" or "keep", or for Chinese "keep_cjk" (keep what is
    # in Chinese characters, drop a Latin-script gloss) and "keep_latin" (the reverse). The
    # rule per language is frozen in configs/metrics.yaml from what speakers said on dev.
    parentheses: Parentheses = "drop"
    # Spanish only: also remove accents (the diacritic-insensitive diagnostic). `ñ` stays.
    fold_diacritics: bool = False
    # Chinese only: fold Traditional characters into Simplified with OpenCC.
    script_fold: bool = True
    # The language's number step (`numbers.py`; for English, Whisper's own), which writes
    # spelled-out numbers as digits: "normalized" applies it and "as_written" leaves it
    # out. None is the language's default until its rule is frozen in configs/metrics.yaml:
    # English with the step, every other language without.
    numbers: NumberHandling | None = None

    def label(self) -> str:
        """A short name for score files: "default", or the fields that differ from it."""
        changed = [
            f"{field.name}={getattr(self, field.name)}"
            for field in fields(self)
            if getattr(self, field.name) != field.default
        ]
        return ",".join(changed) or "default"


DEFAULT = NormOptions()

# A language's normalizer: raw text and options in, normalized text out.
Normalizer = Callable[[str, NormOptions], str]

# Characters that are written as an apostrophe: right and left single quotes, the modifier
# letters some keyboards and recognizers produce, the acute accent and the backtick.
_APOSTROPHES = str.maketrans(dict.fromkeys("\u2019\u2018\u02bc\u02bb\u00b4`", "'"))
_TAG = re.compile(r"\[[^\]]*\]|<[^>]*>")
_PARENTHESIZED = re.compile(r"\([^()]*\)")
# A number written in groups of three: a leading group of one to three digits that does
# not start with 0, then one or more groups of exactly three, all with the same separator
# (a space, a period or a comma; NFKC has already turned no-break and thin spaces into
# spaces). `2019 500` is two numbers: its leading group has four digits.
_DIGIT_GROUPS = re.compile(
    r"(?<!\d)(?<!\d[.,])[1-9]\d{0,2}(?P<sep>[ .,])\d{3}(?:(?P=sep)\d{3})*(?!\d)"
)
_WHITESPACE = re.compile(r"\s+")
# What `str.lower()` makes of a dotted capital I (U+0130): an i and a combining dot above.
_I_WITH_DOT = "i\u0307"


def nfkc(text: str) -> str:
    """NFKC, without invisible format characters (zero-width spaces, soft hyphens, marks)."""
    # Apostrophes first: NFKC would turn the acute accent into a space and a combining mark.
    text = unicodedata.normalize("NFKC", text.translate(_APOSTROPHES))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def strip_tags(text: str) -> str:
    """Remove `[...]` and `<...>` with what is inside (ASCEND's `[UNK]`)."""
    return _TAG.sub(" ", text)


def has_tag(text: str) -> bool:
    return _TAG.search(text) is not None


def parenthesized(text: str) -> list[str]:
    """The parenthesized parts of a text, marks included (the innermost, where nested).
    Pass text that has been through `nfkc`, so full-width parentheses are found too."""
    return _PARENTHESIZED.findall(text)


def drop_parenthesized(text: str) -> str:
    """Remove `(...)` with the words inside, innermost first. An unclosed `(` is left for
    the punctuation step, which keeps the words after it."""
    previous = None
    while previous != text:
        previous = text
        text = _PARENTHESIZED.sub(" ", text)
    return text


def join_digit_groups(text: str) -> str:
    """`19 500`, `19.500` and `19,500` become `19500`.

    It can't tell a grouped number from a decimal with three places (`3,141` in Spanish):
    both sides get the same treatment, so the only cost is that `3,141` equals `3141`.
    """
    return _DIGIT_GROUPS.sub(lambda match: re.sub(r"\D", "", match.group()), text)


def parenthesized_kind(part: str) -> Literal["cjk", "latin"]:
    """What a parenthesized part holds: `cjk` when it has a Chinese character (or a kana or
    a hangul syllable) anywhere in it, `latin` when it has none.

    A Chinese phrase with a foreign name inside it is `cjk`: it is read aloud as a phrase.
    A part with no such character is a gloss in Latin script, an abbreviation or a number.
    """
    return "cjk" if any(is_cjk(ch) for ch in part) else "latin"


def drop_parenthesized_kind(text: str, kind: Literal["cjk", "latin"]) -> str:
    """Remove the parenthesized parts of one kind with the words inside, and take the
    marks off the others, innermost first. An unclosed `(` is left alone, as above."""

    def replace(match: re.Match[str]) -> str:
        part = match.group()
        return " " if parenthesized_kind(part) == kind else f" {part[1:-1]} "

    previous = None
    while previous != text:
        previous = text
        text = _PARENTHESIZED.sub(replace, text)
    return text


def apply_parentheses(text: str, rule: Parentheses) -> str:
    """The parentheses rule on text that has been through `nfkc`. Under "keep" the text is
    left as it is: the marks go with the other punctuation."""
    if rule == "drop":
        return drop_parenthesized(text)
    if rule == "keep_cjk":
        return drop_parenthesized_kind(text, "latin")
    if rule == "keep_latin":
        return drop_parenthesized_kind(text, "cjk")
    return text


def strip_punctuation(text: str) -> str:
    """Punctuation and symbols (Unicode categories P and S) become a space."""
    return "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def remove_spaces(text: str) -> str:
    """For languages scored by character, where spacing is not part of the text."""
    return text.replace(" ", "")


def lowercase(text: str) -> str:
    """`str.lower()`, except that a dotted capital `İ` becomes a plain `i`. Python writes it
    as `i` plus a combining dot, which would make `İstanbul` differ from `istanbul` and
    leave a mark that counts as a character of its own."""
    return text.lower().replace(_I_WITH_DOT, "i")


def start(text: str, options: NormOptions) -> str:
    """Steps 1–3: NFKC, tags, parentheses."""
    return apply_parentheses(strip_tags(nfkc(text)), options.parentheses)


def finish(text: str) -> str:
    """Steps 5–7: digit groups, punctuation, whitespace."""
    return collapse_whitespace(strip_punctuation(join_digit_groups(text)))


def normalize_base(text: str, options: NormOptions = DEFAULT) -> str:
    """The base normalizer plus lowercasing: French, Portuguese, and any language
    without a module of its own, so that adding a language stays config-only."""
    return finish(lowercase(start(text, options)))
