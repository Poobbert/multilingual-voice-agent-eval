"""Characters a reader cannot see, or cannot tell from another, and how tests pin them.

A tool once wrote the escapes of a test file to disk as the characters themselves: a
no-break space, a combining accent and a byte-order mark sat in the source, invisible. A
golden case whose point is such a character must not depend on what an editor shows.

- `hidden_in(text)` finds invisible and combining characters. `tests/test_source_hygiene.py`
  fails if any tracked file holds one as a literal: in source they are written as escapes.
- `holds(text, "U+00A0", ...)` returns the text after checking that its special characters
  are exactly those code points, in order. A golden case wraps its input in it, so the
  case says which characters it is about and fails if the input ever holds anything else.
"""

import unicodedata

# Written as an apostrophe by some keyboards and recognizers; each is a different character.
APOSTROPHE_LOOKALIKES = frozenset(map(chr, (0x2018, 0x2019, 0x02BB, 0x02BC, 0x00B4, 0xFF07)))


def code_point(ch: str) -> str:
    return f"U+{ord(ch):04X}"


def is_hidden(ch: str) -> bool:
    """True for a character that shows nothing of its own: a space other than the plain
    one, a zero-width or direction mark, a control character, or a combining mark."""
    if ch in "\n\t ":
        return False
    category = unicodedata.category(ch)
    return category in ("Zs", "Zl", "Zp", "Cf", "Cc") or category.startswith("M")


def is_lookalike(ch: str) -> bool:
    """True for a visible character that reads as an ASCII one: an apostrophe look-alike,
    or the full-width form of an ASCII letter, digit or mark."""
    return ch in APOSTROPHE_LOOKALIKES or 0xFF01 <= ord(ch) <= 0xFF5E


def hidden_in(text: str) -> list[str]:
    """The code points of the invisible and combining characters in a text, in order."""
    return [code_point(ch) for ch in text if is_hidden(ch)]


def special_in(text: str) -> list[str]:
    """The code points of the hidden and look-alike characters in a text, in order."""
    return [code_point(ch) for ch in text if is_hidden(ch) or is_lookalike(ch)]


def holds(text: str, *points: str) -> str:
    """`text`, after checking that its hidden and look-alike characters are exactly
    `points`, in order. Raises at once, so a case list with a wrong input does not load."""
    found = special_in(text)
    if found != list(points):
        raise AssertionError(
            f"this input was written to hold {list(points)} and holds {found}: {text!r}"
        )
    return text
