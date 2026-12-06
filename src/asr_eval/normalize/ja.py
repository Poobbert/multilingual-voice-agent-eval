"""Japanese: the base steps, then every space removed.

NFKC folds full-width letters and digits to ASCII and half-width katakana to full-width.
The long-vowel mark `ー` and the repeat mark `々` are letters and stay; `、。「」・…` and
the wave dash are punctuation and go. This is the surface form that CER is counted on.
Reading-level CER (`asr_eval.normalize.ja_reading.reading`) starts from this form.

`numbers="normalized"` is the number step (`numbers.py`): numeral characters become
digits, so 七時 (shichi-ji, "seven o'clock") and 7時 are the same string, and a period or
a colon between two digits is kept. A digit has no reading, so the step also settles the
pair at the reading level.
"""

from asr_eval.normalize.base import (
    DEFAULT,
    NormOptions,
    lowercase,
    normalize_base,
    remove_spaces,
    start,
)
from asr_eval.normalize.numbers import finish_numeral_pieces


def number_pieces(text: str, options: NormOptions = DEFAULT) -> list[tuple[str, str]]:
    """The text as the number step reads it, piece by piece, with what it writes for each
    piece (`numbers.finish_numeral_pieces`). The written halves are the normalized text."""
    return finish_numeral_pieces(lowercase(start(text, options)), "ja")


def normalize_ja(text: str, options: NormOptions = DEFAULT) -> str:
    if options.numbers == "normalized":
        return "".join(digits for _, digits in number_pieces(text, options))
    return remove_spaces(normalize_base(text, options))
