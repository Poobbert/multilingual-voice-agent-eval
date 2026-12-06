"""Turkish (no slice uses it yet; for a planned market): lowercasing that knows the two i's.

Turkish has a dotted pair (`İ`, `i`) and a dotless pair (`I`, `ı`). Python's `str.lower()`
follows English: `"I".lower()` is `i`, and `"İ".lower()` is `i` plus a combining dot. Both
are wrong for Turkish, where `KIZ` ("girl") lowercases to `kız` and `kiz` is not a word.
"""

from asr_eval.normalize.base import DEFAULT, NormOptions, finish, start

_UPPER_I = str.maketrans({"İ": "i", "I": "ı"})
_COMBINING_DOT = "\u0307"


def turkish_lower(text: str) -> str:
    """`İ` to `i` and `I` to `ı`, then the rest. An `i` followed by a combining dot, which
    is what `str.lower()` makes of `İ` in other software, also becomes a plain `i`."""
    return text.translate(_UPPER_I).lower().replace("i" + _COMBINING_DOT, "i")


def normalize_tr(text: str, options: NormOptions = DEFAULT) -> str:
    return finish(turkish_lower(start(text, options)))
