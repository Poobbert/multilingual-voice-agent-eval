"""Text normalization (docs/METRICS.md explains each choice).

`normalize(text, language)` is the one entry point: a pure function that both the reference
and the hypothesis go through. `asr_eval.normalize.ja_reading` holds Japanese readings.
"""

from asr_eval.config import NumberHandling
from asr_eval.normalize.base import (
    DEFAULT,
    NORM_PINS,
    NORM_VERSION,
    Normalizer,
    NormOptions,
    normalize_base,
)
from asr_eval.normalize.en import normalize_en
from asr_eval.normalize.es import normalize_es
from asr_eval.normalize.fr import normalize_fr
from asr_eval.normalize.ja import normalize_ja
from asr_eval.normalize.ko import normalize_ko
from asr_eval.normalize.mixed import normalize_mixed
from asr_eval.normalize.pt import normalize_pt
from asr_eval.normalize.tr import normalize_tr
from asr_eval.normalize.vi import normalize_vi
from asr_eval.normalize.zh import normalize_zh

__all__ = [
    "DEFAULT",
    "NORMALIZERS",
    "NORM_PINS",
    "NORM_VERSION",
    "NUMBER_STEPS",
    "NormOptions",
    "normalize",
    "numbers_applied",
]

# By the slice's `language` in configs/slices.yaml.
NORMALIZERS: dict[str, Normalizer] = {
    "en": normalize_en,
    "es": normalize_es,
    "fr": normalize_fr,
    "ja": normalize_ja,
    "ko": normalize_ko,
    "pt": normalize_pt,
    "tr": normalize_tr,
    "vi": normalize_vi,
    "zh": normalize_zh,
    "zh-en": normalize_mixed,
}

# The languages with a number step: Whisper's for English, `numbers.py` for the others.
# Korean has two sets of numerals and no rule that is safe without knowing the words, and
# mixed Mandarin–English keeps its token count on both sides of a switch.
NUMBER_STEPS: frozenset[str] = frozenset({"en", "es", "fr", "ja", "pt", "zh"})


def numbers_applied(language: str, options: NormOptions = DEFAULT) -> NumberHandling:
    """What `options` does to numbers in this language. With no rule given, English gets
    its number step and every other language is left as written."""
    if language not in NUMBER_STEPS:
        return "as_written"
    if options.numbers is None:
        return "normalized" if language == "en" else "as_written"
    return options.numbers


def normalize(text: str, language: str, options: NormOptions = DEFAULT) -> str:
    """Normalize a reference or a hypothesis for scoring.

    A language without a normalizer of its own gets the base steps, so adding a language
    stays config-only. Asking for a number step that the language does not have is an
    error: the text would come back as written under the name of a step.
    """
    if options.numbers == "normalized" and language not in NUMBER_STEPS:
        raise ValueError(f"{language} has no number step: its numbers can only be as written")
    return NORMALIZERS.get(language, normalize_base)(text, options)
