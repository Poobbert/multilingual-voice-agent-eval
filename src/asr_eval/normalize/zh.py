"""Mandarin, mainland and Taiwan: Traditional characters folded into
Simplified on both sides, punctuation and spaces removed.

Whisper sometimes answers Traditional speech in Simplified characters and the other way
round. The words are right, so the script is folded before counting. The OpenCC config is
`t2s`, which maps characters only: `軟體` becomes `软体`. The `tw2s` and `tw2sp` configs
also swap Taiwan's words for the mainland's (`软件`), which would change what was said.

The fold is many-to-one in places (`髮` and `發` both become `发`), so a few real
differences between two Traditional characters are forgiven. `script_fold=False` skips
the fold: that is the "without OpenCC" sensitivity row.

`numbers="normalized"` is the number step (`numbers.py`): numeral characters become digits
(`三百六十五` and `365` are the same string), 点 between two numbers is a decimal point,
and a period or a colon between two digits is kept.
"""

from functools import lru_cache

import opencc

from asr_eval.normalize.base import (
    DEFAULT,
    NormOptions,
    finish,
    lowercase,
    remove_spaces,
    start,
)
from asr_eval.normalize.numbers import finish_numeral_pieces


@lru_cache(maxsize=1)
def _t2s() -> opencc.OpenCC:
    return opencc.OpenCC("t2s")


def to_simplified(text: str) -> str:
    """Traditional characters to Simplified ones; everything else is left alone."""
    return _t2s().convert(text)


def _folded(text: str, options: NormOptions) -> str:
    text = start(text, options)
    if options.script_fold:
        text = to_simplified(text)
    return lowercase(text)


def number_pieces(text: str, options: NormOptions = DEFAULT) -> list[tuple[str, str]]:
    """The text as the number step reads it, piece by piece, with what it writes for each
    piece (`numbers.finish_numeral_pieces`). The written halves are the normalized text."""
    return finish_numeral_pieces(_folded(text, options), "zh")


def normalize_zh(text: str, options: NormOptions = DEFAULT) -> str:
    if options.numbers == "normalized":
        return "".join(digits for _, digits in number_pieces(text, options))
    return remove_spaces(finish(_folded(text, options)))
