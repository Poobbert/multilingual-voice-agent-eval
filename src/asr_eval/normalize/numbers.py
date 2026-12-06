"""Number steps (docs/METRICS.md): a number in words becomes digits.

References often spell a number out where a recognizer writes digits, or the other way
round. A language's number step brings both sides to digits, so that `cinco` against `5`
is not counted as an error. It is applied only where the language's rule in
`configs/metrics.yaml` says `normalized`, and the other variant is always reported beside
it. English has Whisper's own step (`en.py`). Korean and mixed Mandarin–English have none.

Two families:

- **Spanish, French and Portuguese** (`words_to_digits`): cardinal number words, on text
  that is already normalized. Punctuation is gone by then on purpose: a comma that a
  recognizer adds must not change what a number is.
- **Japanese and Chinese** (`numerals_to_digits`, through `finish_numerals`): runs of
  numeral characters. A period or a colon between two digits is kept, so `3.5` and `35`
  stay different, and 点 between two numbers is a decimal point.

Both sides go through the same function, so what it does to a word that is not a number
(千 in a place name, `neuf` meaning "new") is the same on both sides and costs nothing in
matches. It does lengthen such a reference by a few characters.

What it leaves as written, each a known limit:

- A lone `un`, `una`, `une`, `um` or `uma`. It is usually an article, and turning it into
  `1` would hide a gender error (`un casa` for `una casa`). Spanish `uno` is converted.
- Times said in words (`siete y media`), ordinals, fractions, and a decimal comma said
  aloud (`tres coma cinco`).
- A sequence read digit by digit: `cinco cinco cinco` becomes `5 5 5`, not `555`. In
  Japanese and Chinese, where there are no spaces, it does become `555`.
- A decimal times a unit: 三点五万 and `3.5万` both become `3.5万`, never `35000`.
- Chinese 两 beside another numeral with no unit: 两三 is "two or three", and stays.

Where one number ends and the next begins is a guess when nothing stands between them. A
word joins the number being read while it has a free place in it; `dos mil tres mil` is
read as 2000 and 3000, because the second `mil` needs something to multiply.
- Numbers spelled in kana or hangul, and the long-scale words (`billón`, `bilião`).
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Literal

from asr_eval.normalize.base import (
    collapse_whitespace,
    join_digit_groups,
    remove_spaces,
    strip_punctuation,
)

# --- Spanish, French, Portuguese ------------------------------------------------------------


@dataclass(frozen=True)
class _Words:
    """A language's number words."""

    # A word that is a whole number below 100 and takes no unit after it: 0 to 29.
    small: Mapping[str, int]
    # A tens word: its value, and the largest number that may follow it (9, or 19 after
    # French `soixante` and `quatre-vingt`).
    tens: Mapping[str, tuple[int, int]]
    # Spanish and Portuguese: a word that is a number of hundreds.
    hundreds: Mapping[str, int] = field(default_factory=dict)
    # `cien`, `cem`: exactly one hundred. Nothing below a hundred follows it.
    exact: frozenset[str] = frozenset()
    # French `cent`, `cents`: multiplies what stands before it.
    hundred: frozenset[str] = frozenset()
    thousand: frozenset[str] = frozenset()
    million: frozenset[str] = frozenset()
    billion: frozenset[str] = frozenset()  # 10**9: French `milliard`
    # Two words that are one number word once the hyphens are gone: `dix sept`.
    pairs: Mapping[tuple[str, str], tuple[Literal["small", "tens"], int, int]] = field(
        default_factory=dict
    )
    # Never converted when it stands alone: usually an article.
    weak: frozenset[str] = frozenset()
    joiner: str = ""  # `y`, `et`, `e`
    joiner_required: bool = False  # a unit after a tens word needs it: `treinta y uno`
    # French: `et` stands only before these: `vingt et un`, `soixante et onze`.
    joiner_before: frozenset[int] | None = None
    # Portuguese: `e` may stand between any two parts: `cento e vinte e três`, `mil e um`.
    joiner_anywhere: bool = False


def _both(masculine: str, value: int) -> dict[str, int]:
    """A hundreds word in its two genders: `doscientos` and `doscientas`."""
    return {masculine: value, masculine[:-2] + "as": value}


_ES = _Words(
    small={
        "cero": 0, "uno": 1, "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
        "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
        "trece": 13, "catorce": 14, "quince": 15, "dieciséis": 16, "diecisiete": 17,
        "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiuno": 21, "veintiún": 21,
        "veintiuna": 21, "veintidós": 22, "veintitrés": 23, "veinticuatro": 24,
        "veinticinco": 25, "veintiséis": 26, "veintisiete": 27, "veintiocho": 28,
        "veintinueve": 29,
    },
    tens={
        "treinta": (30, 9), "cuarenta": (40, 9), "cincuenta": (50, 9), "sesenta": (60, 9),
        "setenta": (70, 9), "ochenta": (80, 9), "noventa": (90, 9),
    },
    hundreds={
        "cien": 100, "ciento": 100,
        **_both("doscientos", 200), **_both("trescientos", 300), **_both("cuatrocientos", 400),
        **_both("quinientos", 500), **_both("seiscientos", 600), **_both("setecientos", 700),
        **_both("ochocientos", 800), **_both("novecientos", 900),
    },
    exact=frozenset({"cien"}),
    thousand=frozenset({"mil"}),
    million=frozenset({"millón", "millones"}),
    weak=frozenset({"un", "una"}),
    joiner="y",
    joiner_required=True,
)  # fmt: skip

_PT = _Words(
    small={
        "zero": 0, "um": 1, "uma": 1, "dois": 2, "duas": 2, "três": 3, "quatro": 4, "cinco": 5,
        "seis": 6, "sete": 7, "oito": 8, "nove": 9, "dez": 10, "onze": 11, "doze": 12,
        "treze": 13, "catorze": 14, "quatorze": 14, "quinze": 15,
        # Brazil's spelling, then Portugal's
        "dezesseis": 16, "dezasseis": 16, "dezessete": 17, "dezassete": 17, "dezoito": 18,
        "dezenove": 19, "dezanove": 19,
    },
    tens={
        "vinte": (20, 9), "trinta": (30, 9), "quarenta": (40, 9), "cinquenta": (50, 9),
        "sessenta": (60, 9), "setenta": (70, 9), "oitenta": (80, 9), "noventa": (90, 9),
    },
    hundreds={
        "cem": 100, "cento": 100,
        **_both("duzentos", 200), **_both("trezentos", 300), **_both("quatrocentos", 400),
        **_both("quinhentos", 500), **_both("seiscentos", 600), **_both("setecentos", 700),
        **_both("oitocentos", 800), **_both("novecentos", 900),
    },
    exact=frozenset({"cem"}),
    thousand=frozenset({"mil"}),
    million=frozenset({"milhão", "milhões"}),
    weak=frozenset({"um", "uma"}),
    joiner="e",
    joiner_required=True,
    joiner_anywhere=True,
)  # fmt: skip

_FR = _Words(
    small={
        "zéro": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
        "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "treize": 13,
        "quatorze": 14, "quinze": 15, "seize": 16,
    },
    tens={
        "vingt": (20, 9), "trente": (30, 9), "quarante": (40, 9), "cinquante": (50, 9),
        "soixante": (60, 19),
        # Belgium and Switzerland
        "septante": (70, 9), "huitante": (80, 9), "octante": (80, 9), "nonante": (90, 9),
    },
    hundred=frozenset({"cent", "cents"}),
    thousand=frozenset({"mille"}),
    million=frozenset({"million", "millions"}),
    billion=frozenset({"milliard", "milliards"}),
    pairs={
        ("dix", "sept"): ("small", 17, 0),
        ("dix", "huit"): ("small", 18, 0),
        ("dix", "neuf"): ("small", 19, 0),
        ("quatre", "vingt"): ("tens", 80, 19),
        ("quatre", "vingts"): ("tens", 80, 19),
    },
    weak=frozenset({"un", "une"}),
    joiner="et",
    joiner_before=frozenset({1, 11}),
)  # fmt: skip

_WORDS: dict[str, _Words] = {"es": _ES, "fr": _FR, "pt": _PT}


@lru_cache(maxsize=8)
def _words(language: str, fold: Callable[[str], str] | None) -> _Words:
    """A language's number words, with `fold` applied to each: the text they are looked up
    in has been through the same fold (Spanish without its accents)."""
    words = _WORDS[language]
    if fold is None:
        return words

    def keys[V](table: Mapping[str, V]) -> dict[str, V]:
        return {fold(word): value for word, value in table.items()}

    def names(group: frozenset[str]) -> frozenset[str]:
        return frozenset(fold(word) for word in group)

    return _Words(
        small=keys(words.small),
        tens=keys(words.tens),
        hundreds=keys(words.hundreds),
        exact=names(words.exact),
        hundred=names(words.hundred),
        thousand=names(words.thousand),
        million=names(words.million),
        billion=names(words.billion),
        pairs={(fold(a), fold(b)): value for (a, b), value in words.pairs.items()},
        weak=names(words.weak),
        joiner=fold(words.joiner),
        joiner_required=words.joiner_required,
        joiner_before=words.joiner_before,
        joiner_anywhere=words.joiner_anywhere,
    )


@dataclass
class _Number:
    """A number being read, word by word. Below a thousand it has three places: hundreds,
    a tens word, and a unit. A word joins the number only when its place is still free."""

    billions: int = 0
    millions: int = 0
    thousands: int = 0
    hundreds: int = 0
    tens: tuple[int, int] | None = None  # the tens word's value and what may follow it
    small: int | None = None
    digits: int | None = None  # written in digits, waiting for its `mil` or `millones`
    exact: bool = False  # after `cien`: nothing below a hundred follows
    closed: bool = False  # after a zero: nothing follows
    parts: int = 0
    lone_weak: bool = False  # nothing but one `un`, `una`, ...

    @property
    def below_thousand(self) -> int:
        if self.digits is not None:
            return self.digits
        return self.hundreds + (self.tens[0] if self.tens else 0) + (self.small or 0)

    @property
    def filled(self) -> bool:
        return (
            bool(self.hundreds)
            or self.tens is not None
            or self.small is not None
            or self.digits is not None
        )

    @property
    def value(self) -> int:
        return self.billions + self.millions + self.thousands + self.below_thousand

    def clear(self) -> None:
        self.hundreds, self.tens, self.small, self.digits, self.exact = 0, None, None, None, False


def _add_small(number: _Number, value: int, words: _Words, joined: bool) -> bool:
    if number.closed or number.exact or number.small is not None or number.digits is not None:
        return False
    if value == 0:
        if number.parts:
            return False
        number.small, number.closed = 0, True
        return True
    if number.tens is not None:
        if value > number.tens[1] or (words.joiner_required and not joined):
            return False
        if joined and words.joiner_before is not None and value not in words.joiner_before:
            return False
    elif joined and not words.joiner_anywhere:
        return False
    number.small = value
    return True


def _add_tens(number: _Number, value: int, most: int, words: _Words, joined: bool) -> bool:
    if number.closed or number.exact or number.tens is not None:
        return False
    if number.small is not None or number.digits is not None:
        return False
    if joined and not words.joiner_anywhere:
        return False
    number.tens = (value, most)
    return True


def _add_hundreds(number: _Number, value: int, exact: bool, words: _Words, joined: bool) -> bool:
    if number.closed or number.filled or (joined and not words.joiner_anywhere):
        return False
    number.hundreds, number.exact = value, exact
    return True


def _times_hundred(number: _Number) -> bool:
    """French `cent`: one hundred alone, or the unit before it times a hundred. Eleven to
    nineteen count too: `dix-neuf cent quatre-vingt` is 1980."""
    if number.closed or number.hundreds or number.tens is not None or number.digits is not None:
        return False
    if number.small is None:
        number.hundreds = 100
        return True
    if 2 <= number.small <= 19:
        number.hundreds, number.small = number.small * 100, None
        return True
    return False


def _scale(number: _Number, factor: int) -> bool:
    """`mil`, `millones`, `milliards`: what stands before the word is multiplied by it, and
    a bare `mil` is one thousand. `dos mil millones` is two thousand million."""
    if number.closed:
        return False
    below = number.below_thousand
    if factor == 10**3:
        if number.thousands or below >= 1000:
            return False
        number.thousands = (below or 1) * factor
    elif factor == 10**6:
        if number.millions:
            return False
        number.millions = ((number.thousands + below) or 1) * factor
        number.thousands = 0
    else:
        if number.billions or number.millions:
            return False
        number.billions = ((number.thousands + below) or 1) * factor
        number.thousands = 0
    number.clear()
    return True


def _take(number: _Number, tokens: Sequence[str], at: int, words: _Words) -> tuple[int, bool]:
    """Add the word at `at` to the number if it fits. Returns how many tokens it took (0:
    it does not fit) and whether what it took was a weak word."""
    token = tokens[at]
    skip = 0
    joined = token == words.joiner and number.parts > 0 and at + 1 < len(tokens)
    if joined:
        skip, token = 1, tokens[at + 1]
    here = at + skip
    if here + 1 < len(tokens):
        pair = words.pairs.get((token, tokens[here + 1]))
        if pair is not None:
            kind, value, most = pair
            fits = (
                _add_tens(number, value, most, words, joined)
                if kind == "tens"
                else _add_small(number, value, words, joined)
            )
            if fits:
                return skip + 2, False
    if token in words.small:
        if _add_small(number, words.small[token], words, joined):
            return skip + 1, token in words.weak
        return 0, False
    if token in words.tens:
        value, most = words.tens[token]
        return (skip + 1 if _add_tens(number, value, most, words, joined) else 0), False
    if token in words.hundreds:
        fits = _add_hundreds(number, words.hundreds[token], token in words.exact, words, joined)
        return (skip + 1 if fits else 0), False
    if joined:
        return 0, False  # a joiner never stands before a scale word or a digit
    if token in words.hundred:
        return (1 if _times_hundred(number) else 0), False
    for group, factor in (
        (words.thousand, 10**3),
        (words.million, 10**6),
        (words.billion, 10**9),
    ):
        if token in group:
            return (1 if _scale(number, factor) else 0), False
    # `5 mil`, `12 millones`: digits count only as what a scale word multiplies.
    if (
        token.isascii()
        and token.isdigit()
        and not token.startswith("0")
        and not number.parts
        and at + 1 < len(tokens)
    ):
        following = tokens[at + 1]
        thousand = following in words.thousand and int(token) < 1000
        if thousand or following in words.million or following in words.billion:
            number.digits = int(token)
            return 1, False
    return 0, False


def _read(tokens: Sequence[str], start: int, words: _Words) -> tuple[int, int]:
    """The number that starts at `start` and how many tokens it spans; (0, 0) when none
    starts there, or when it is only a weak word."""
    number = _Number()
    at = start
    before: tuple[_Number, int] | None = None  # the number and the place before its last part
    while at < len(tokens):
        snapshot = (replace(number), at)
        used, weak = _take(number, tokens, at, words)
        if not used:
            break
        before = snapshot
        number.lone_weak = weak and number.parts == 0
        number.parts += 1
        at += used
    # A scale word that can't join, because the number has used it already, belongs to a
    # new number, and it takes the last part along as what it multiplies: `dos mil tres
    # mil` is 2000 and 3000, not 2003 and 1000.
    scales = words.thousand | words.million | words.billion
    if at < len(tokens) and tokens[at] in scales and number.filled and before is not None:
        earlier, place = before
        if earlier.parts and not earlier.lone_weak:
            number, at = earlier, place
    if not number.parts or number.lone_weak:
        return 0, 0
    return number.value, at - start


def number_words(
    text: str, language: str, fold: Callable[[str], str] | None = None
) -> list[tuple[str, int]]:
    """The tokens the step writes for `text`, each with how many tokens of `text` it was
    written from: a number with the words that spelled it, any other token with itself."""
    words = _words(language, fold)
    tokens = text.split()
    out: list[tuple[str, int]] = []
    at = 0
    while at < len(tokens):
        value, used = _read(tokens, at, words)
        if used:
            out.append((str(value), used))
            at += used
        else:
            out.append((tokens[at], 1))
            at += 1
    return out


def words_to_digits(text: str, language: str, fold: Callable[[str], str] | None = None) -> str:
    """Cardinal number words become digits: Spanish, French or Portuguese.

    `text` is normalized already: lowercase, no punctuation, single spaces. With `fold`,
    the text has been through that function (Spanish without accents) and the number words
    are looked up folded the same way.
    """
    return " ".join(token for token, _ in number_words(text, language, fold))


# --- Japanese, Chinese ----------------------------------------------------------------------

_DIGITS = {
    "〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
    "九": 9,
}  # fmt: skip
_ZH_DIGITS = {"两": 2, "兩": 2}  # liǎng, "two" before a counter or a unit
_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
# Both scripts: the Chinese rows are also scored without the fold into Simplified.
_BIG_UNITS = {"万": 10**4, "萬": 10**4, "億": 10**8, "亿": 10**8}
_POINT = re.compile(r"(?<=[0-9])[点點](?=[0-9])")
_NUMERALS = "".join([*_DIGITS, *_SMALL_UNITS, *_BIG_UNITS])
_RUNS = {
    "ja": re.compile(f"[0-9{_NUMERALS}]+"),
    "zh": re.compile(f"[0-9{_NUMERALS}{''.join(_ZH_DIGITS)}]+"),
}
# Stand-ins for a period and a colon between two digits while punctuation is removed: two
# private-use characters, which no text holds and no step touches.
_KEPT = {".": chr(0xE000), ":": chr(0xE001)}
_BETWEEN_DIGITS = re.compile(r"(?<=[0-9])[.:](?=[0-9])")
# What can stand between a number and its decimals.
_POINTS = frozenset({"点", "點", ".", _KEPT["."]})
# Decimals followed by 万 or 億: `3.5万`. The digits, and the unit with what follows it.
_BIG = "".join(_BIG_UNITS)
_DECIMALS_THEN_UNIT = {
    "ja": re.compile(f"([0-9{''.join(_DIGITS)}]+)([{_BIG}].*)"),
    "zh": re.compile(f"([0-9{''.join([*_DIGITS, *_ZH_DIGITS])}]+)([{_BIG}].*)"),
}


@dataclass(frozen=True)
class _Token:
    kind: Literal["number", "small", "big"]
    value: int
    text: str  # a number's digits as written, so `090` keeps its zero
    numeral: bool = False  # one numeral character, not ASCII digits


def _tokens(run: str, zh: bool) -> list[_Token]:
    tokens: list[_Token] = []
    for part in re.findall(r"[0-9]+|.", run):
        if part in _SMALL_UNITS:
            tokens.append(_Token("small", _SMALL_UNITS[part], part))
        elif part in _BIG_UNITS:
            tokens.append(_Token("big", _BIG_UNITS[part], part))
        elif part in _DIGITS or (zh and part in _ZH_DIGITS):
            value = _DIGITS[part] if part in _DIGITS else _ZH_DIGITS[part]
            tokens.append(_Token("number", value, str(value), numeral=True))
        else:
            tokens.append(_Token("number", int(part), part))
    return tokens


def _with_units(tokens: Sequence[_Token], zh: bool) -> int | None:
    """One number written with units (二千二十四, 3千, 10万), or None when the tokens are
    not one well-formed number."""
    total = 0  # what the big units have closed
    section = 0  # the part below 10**4 being built
    number: _Token | None = None  # a digit waiting for its unit
    last_small, last_big = 10**4, 10**20
    last_unit = 0  # the unit just before `number`, for the Chinese short form
    after_zero = False
    for token in tokens:
        if token.kind == "number":
            if number is not None:
                if number.value != 0:
                    return None
                after_zero = True  # 一百零五: the zero only holds a place
            number = token
        elif token.kind == "small":
            if number is not None and not 1 <= number.value <= 9:
                return None
            if token.value >= last_small:
                return None
            section += (number.value if number else 1) * token.value
            number, last_small, last_unit, after_zero = None, token.value, token.value, False
        else:
            if token.value >= last_big:
                return None
            value = section + (number.value if number else 0)
            total += (value or 1) * token.value
            section, number, last_small = 0, None, 10**4
            last_big, last_unit, after_zero = token.value, token.value, False
    if number is not None:
        value = number.value
        if value >= last_small:
            return None  # 二十25
        if zh and number.numeral and value and last_unit >= 100 and not after_zero:
            value *= last_unit // 10  # 一百五 is 150, 三万五 is 35000
        section += value
    return total + section


def _run_digits(tokens: Sequence[_Token], zh: bool) -> str | None:
    if all(token.kind == "number" for token in tokens):
        return "".join(token.text for token in tokens)  # digit by digit: 二〇二四
    value = _with_units(tokens, zh)
    return None if value is None else str(value)


def _convert_run(run: str, zh: bool) -> str:
    """A run of numerals as digits. A run that is not one well-formed number is read as
    several, each the longest that is one."""
    if run.isascii():
        return run
    has_unit = any(ch in _SMALL_UNITS or ch in _BIG_UNITS for ch in run)
    if zh and len(run) > 1 and not has_unit and any(ch in _ZH_DIGITS for ch in run):
        # 两三 is "two or three", not 23: 两 is never a digit of a number read out digit
        # by digit. With a unit it is a number like any other: 两千三百.
        return run
    tokens = _tokens(run, zh)
    out: list[str] = []
    while tokens:
        for end in range(len(tokens), 0, -1):
            digits = _run_digits(tokens[:end], zh)
            if digits is not None:
                out.append(digits)
                tokens = tokens[end:]
                break
    return "".join(out)


def numeral_pieces(text: str, language: str) -> list[tuple[str, str]]:
    """`text` cut into pieces, each with what the step writes for it: a run of numerals
    with its digits, 点 between two numbers with a period, anything else with itself.

    A decimal is not multiplied by a unit that follows it: 三点五万 and `3.5万` both become
    `3.5万`, and neither becomes `35000`.
    """
    zh = language == "zh"
    runs = _RUNS[language]
    pieces: list[tuple[str, str]] = []
    end = 0
    for match in runs.finditer(text):
        run, at = match.group(), match.start()
        if at > end:
            pieces.append((text[end:at], text[end:at]))
        digits = None
        if at >= 2 and text[at - 1] in _POINTS and runs.fullmatch(text[at - 2]):
            decimals = _DECIMALS_THEN_UNIT[language].fullmatch(run)
            if decimals:
                digits = _convert_run(decimals.group(1), zh) + decimals.group(2)
        pieces.append((run, _convert_run(run, zh) if digits is None else digits))
        end = match.end()
    if end < len(text):
        pieces.append((text[end:], text[end:]))
    # 点 between two numbers: a piece of its own, with a digit before it and one after.
    for index in range(1, len(pieces) - 1):
        before, after = pieces[index - 1][1], pieces[index + 1][1]
        if pieces[index][0] in ("点", "點") and before[-1:].isdigit() and after[:1].isdigit():
            pieces[index] = (pieces[index][0], ".")
    return pieces


def numerals_to_digits(text: str, language: str) -> str:
    """Runs of numeral characters become digits, and 点 between two numbers becomes a
    decimal point: Japanese or Chinese, on text without spaces."""
    return "".join(digits for _, digits in numeral_pieces(text, language))


def _restored(text: str) -> str:
    for mark, stand_in in _KEPT.items():
        text = text.replace(stand_in, mark)
    return text


def finish_numeral_pieces(text: str, language: str) -> list[tuple[str, str]]:
    """`finish_numerals`, piece by piece: what the step read and what it wrote for it. The
    first halves, put together, are the text with its punctuation and spaces gone and a
    period or colon between two digits kept; the second halves are `finish_numerals`."""
    text = _BETWEEN_DIGITS.sub(lambda match: _KEPT[match.group()], join_digit_groups(text))
    text = remove_spaces(collapse_whitespace(strip_punctuation(text)))
    return [
        (_restored(source), _restored(digits)) for source, digits in numeral_pieces(text, language)
    ]


def finish_numerals(text: str, language: str) -> str:
    """The base steps 5–7, the spaces removed, and the number step: for Japanese and
    Chinese, in place of `remove_spaces(finish(text))`.

    A period or a colon between two digits is carried through the punctuation step, so
    that `3.5` and `7:30` keep their mark.
    """
    return "".join(digits for _, digits in finish_numeral_pieces(text, language))
