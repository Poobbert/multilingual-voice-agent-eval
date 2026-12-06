"""Portuguese: the base steps, with diacritics kept.

`numbers="normalized"` adds the number step (`numbers.py`): `cento e vinte e três` becomes `123`.
"""

from asr_eval.normalize.base import DEFAULT, NormOptions, normalize_base
from asr_eval.normalize.numbers import words_to_digits


def normalize_pt(text: str, options: NormOptions = DEFAULT) -> str:
    text = normalize_base(text, options)
    return words_to_digits(text, "pt") if options.numbers == "normalized" else text
