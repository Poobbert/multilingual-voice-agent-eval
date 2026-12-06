"""Turning normalized text into the tokens an error rate counts (docs/METRICS.md).

- `words`: for WER. Normalized text has single spaces, so this is a split.
- `chars`: for CER. Every character but whitespace, one Unicode code point each. After NFKC
  a Japanese kana with its voicing mark, a Korean syllable block and an accented letter
  are one code point each.
- `mixed`: for MER, the mixed error rate of code-switching text. Each CJK character is a
  token, and so is each run of anything else between spaces (a Latin-script word, a
  number). `我今天去 shopping mall` is six tokens.
"""

import unicodedata
from functools import lru_cache
from typing import Literal

TokenClass = Literal["cjk", "latin", "digit", "other"]

# Scripts written without spaces between words, by the start of the character's Unicode
# name. "IDEOGRAPHIC" covers the repeat mark 々; the long-vowel mark ー is "KATAKANA-...".
_CJK_NAME_STARTS = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "BOPOMOFO", "IDEOGRAPHIC")


@lru_cache(maxsize=65536)
def is_cjk(ch: str) -> bool:
    """True for a Chinese character, a kana, a Hangul syllable or a Bopomofo letter."""
    return unicodedata.name(ch, "").startswith(_CJK_NAME_STARTS)


def words(text: str) -> list[str]:
    return text.split()


def chars(text: str) -> list[str]:
    return [ch for ch in text if not ch.isspace()]


def mixed(text: str) -> list[str]:
    tokens: list[str] = []
    for chunk in text.split():
        run = ""
        for ch in chunk:
            if is_cjk(ch):
                if run:
                    tokens.append(run)
                    run = ""
                tokens.append(ch)
            else:
                run += ch
        if run:
            tokens.append(run)
    return tokens


def token_class(token: str) -> TokenClass:
    """What kind of token this is, for the code-switching breakdown and the number counter.

    "cjk" is a token made only of CJK characters: one character from the mixed tokenizer,
    or a whole word where a word-level metric meets Chinese text. "latin" is any other
    token with a letter in it, whatever its alphabet.
    """
    if token and all(is_cjk(ch) for ch in token):
        return "cjk"
    if token.isdigit():
        return "digit"
    if any(ch.isalpha() for ch in token):
        return "latin"
    return "other"
