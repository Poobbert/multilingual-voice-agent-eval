"""Vietnamese (no slice uses it yet; for a planned market): the base normalizer.

A Vietnamese vowel can carry two marks, such as the circumflex and the dot below of `ệ`.
Text may spell that as one character or as a letter plus marks in either order. NFKC, the
first base step, brings all of those to one form, so they compare equal.

Known limit, not fixed: tone-mark placement has an old and a new convention (`hoà` and
`hòa`, `thuỷ` and `thủy`). They are different letters, not different encodings, so no
Unicode form makes them equal, and a transcript in the other convention is scored as wrong.
"""

from asr_eval.normalize.base import DEFAULT, NormOptions, normalize_base


def normalize_vi(text: str, options: NormOptions = DEFAULT) -> str:
    return normalize_base(text, options)
