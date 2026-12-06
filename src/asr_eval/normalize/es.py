"""Spanish: lowercase, no `¿ ¡` or other punctuation, diacritics kept.

Three additions:

- OpenSLR's Venezuelan prompts carry text-to-speech markup: `a_letter` marks a one-letter
  word and `He_es` a Spanish word that looks English. The speaker says the word, so the
  markup is unwrapped.
- `fold_diacritics` is the diacritic-insensitive diagnostic: accents and the diaeresis go,
  and `ñ` stays, because it is a letter of its own (`año` and `ano` are different words).
- `numbers="normalized"` is the number step (`numbers.py`): `veinticinco` becomes `25`.
  It comes last. Without accents the number words are looked up without theirs.
"""

import re
import unicodedata

from asr_eval.normalize.base import DEFAULT, NormOptions, finish, lowercase, start
from asr_eval.normalize.numbers import words_to_digits

_TTS_MARKUP = re.compile(r"(?<=\w)_(?:letter|es)(?!\w)")
_TILDE = "\u0303"


def unwrap_tts_markup(text: str) -> str:
    """`a_letter` becomes `a`, and `He_es` becomes `He`."""
    return _TTS_MARKUP.sub("", text)


def fold_diacritics(text: str) -> str:
    """Remove accents and the diaeresis. The tilde of `ñ` stays."""
    kept: list[str] = []
    for ch in unicodedata.normalize("NFD", text):
        is_mark = unicodedata.category(ch) == "Mn"
        if is_mark and not (ch == _TILDE and kept and kept[-1] in "nN"):
            continue
        kept.append(ch)
    return unicodedata.normalize("NFC", "".join(kept))


def normalize_es(text: str, options: NormOptions = DEFAULT) -> str:
    text = finish(lowercase(unwrap_tts_markup(start(text, options))))
    if options.fold_diacritics:
        text = fold_diacritics(text)
    if options.numbers == "normalized":
        text = words_to_digits(text, "es", fold_diacritics if options.fold_diacritics else None)
    return text
