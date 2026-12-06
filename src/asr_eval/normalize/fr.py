"""French: the base steps, with diacritics kept.

`numbers="normalized"` adds the number step (`numbers.py`): `quatre-vingt-dix-sept` becomes `97`.
"""

from asr_eval.normalize.base import DEFAULT, NormOptions, normalize_base
from asr_eval.normalize.numbers import words_to_digits


def normalize_fr(text: str, options: NormOptions = DEFAULT) -> str:
    text = normalize_base(text, options)
    return words_to_digits(text, "fr") if options.numbers == "normalized" else text
