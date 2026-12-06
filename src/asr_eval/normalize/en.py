"""English: OpenAI Whisper's `EnglishTextNormalizer`, used as it is.

The class is the one the Whisper paper scored English with, so English error rates here
can be compared with published ones. It lowercases, expands contractions, drops fillers
(`uh`, `um`, `hmm`), writes spelled-out numbers as digits (`twenty one dollars` becomes
`$21`), maps British spellings to American ones, and removes punctuation and diacritics.
The files are a copy at a pinned commit (`_whisper/README.md`).

What happens before it, on our side:

- NFKC, and apostrophe look-alikes become `'`. Whisper's contraction rules know only the
  straight apostrophe, so `don’t` with a curly one would otherwise not become `do not`.
- `[...]` and `<...>` tags are removed (Whisper removes them too).
- Parentheses: Whisper drops the words inside. For the "keep" variant the two marks are
  removed first, so the words stay; a rule that keeps one kind of parentheses removes the
  other kind first, with its words (`base.apply_parentheses`).

And one step after it: Whisper leaves a lone `.` behind when a text ends in an ellipsis
(`wait...` becomes `wait .`). A token made only of periods is punctuation, so it is removed.

`numbers="as_written"` switches Whisper's number step off. That is the "without the number
step" row, and the form used when English is compared with another language: every
comparison across languages uses the as-written rows.
"""

import re
from functools import lru_cache

from asr_eval.normalize._whisper.english import EnglishTextNormalizer
from asr_eval.normalize.base import (
    DEFAULT,
    NormOptions,
    apply_parentheses,
    collapse_whitespace,
    nfkc,
    strip_tags,
)

# Where the copied files come from: openai/whisper at this commit, byte for byte.
WHISPER_COMMIT = "86098128c0b4f24f0e2aa2994de830614b474227"
WHISPER_SHA256: dict[str, str] = {
    "english.py": "d31a52685b5b42628ea4e3343c3a7925ce5b2f317e6c0ec4575677dd5c8b5d2c",
    "basic.py": "4742eaa040e0657fa1247a1361e0d856c62317a43326ea59a40c2e9edd8d2c38",
    "english.json": "6607f948be9824d2e1b2fa2223cd94c06c45afa4e05ea0e3d5e1f2bdffde2465",
    "LICENSE": "b5d65a59060e68c4ff940e1eddfa6f94b2d68fdf58ed7f4dd57721c997e35e9d",
}


_LONE_PERIODS = re.compile(r"(?<!\S)\.+(?!\S)")


def _as_written(text: str) -> str:
    return text


@lru_cache(maxsize=2)
def _whisper(number_words: bool) -> EnglishTextNormalizer:
    normalizer = EnglishTextNormalizer()
    if not number_words:
        normalizer.standardize_numbers = _as_written  # type: ignore[assignment]
    return normalizer


def normalize_en(text: str, options: NormOptions = DEFAULT) -> str:
    text = strip_tags(nfkc(text))
    if options.parentheses == "keep":
        text = text.replace("(", " ").replace(")", " ")
    elif options.parentheses != "drop":
        text = apply_parentheses(text, options.parentheses)
    text = _whisper(options.numbers != "as_written")(text)
    return collapse_whitespace(_LONE_PERIODS.sub(" ", text))
