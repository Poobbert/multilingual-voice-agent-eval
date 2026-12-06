"""No tracked file holds a literal invisible or combining character.

Such a character belongs in source as an escape, where a reader can see it. This test
is the tripwire for a tool, an editor or a paste that writes the character itself.
"""

import shutil
import subprocess
import unicodedata
from pathlib import Path

import pytest
from hidden_characters import code_point, hidden_in, holds, is_hidden, special_in

from asr_eval import settings

ROOT = settings.PROJECT_ROOT
# Folders that are never part of the repo's own text: used when git can't list the files.
_SKIPPED = {".git", ".venv", "data", "logs", "checkpoints", "results", "__pycache__"}


def repo_files() -> list[Path]:
    """Every file git tracks, and every new file it would not ignore: what the next commit
    can hold. Without git (an unpacked archive), every file outside the skipped folders."""
    if shutil.which("git") and (ROOT / ".git").exists():
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")
        paths = [ROOT / name for name in listed.split("\0") if name]
    else:
        paths = [
            path
            for path in ROOT.rglob("*")
            if not _SKIPPED & set(path.relative_to(ROOT).parts)
            and not any(part.startswith(".") and part.endswith("_cache") for part in path.parts)
        ]
    return sorted(path for path in paths if path.is_file())


def literal_hidden_characters(path: Path, root: Path = ROOT) -> list[str]:
    """One line per hidden character in a file: where it is and what it is."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return []  # not text
    found = []
    for number, line in enumerate(text.split("\n"), start=1):
        for column, ch in enumerate(line, start=1):
            if is_hidden(ch):
                name = unicodedata.name(ch, "unnamed")
                where = f"{path.relative_to(root)}:{number}:{column}"
                found.append(f"{where} {code_point(ch)} {name}")
    return found


def test_no_tracked_file_holds_a_literal_invisible_or_combining_character():
    files = repo_files()
    assert len(files) > 100, "the file list looks wrong"
    assert ROOT / "tests" / "test_source_hygiene.py" in files
    found = [problem for path in files for problem in literal_hidden_characters(path)]
    assert not found, (
        "Invisible or combining characters are written as literals. In Python and in"
        " double-quoted YAML write the escape (\\u00a0); in prose name the character"
        " (U+00A0) or use a plain space:\n" + "\n".join(found)
    )


@pytest.mark.parametrize(
    ("point", "what"),
    [
        (0x00A0, "no-break space"),
        (0x2009, "thin space"),
        (0x202F, "narrow no-break space"),
        (0x3000, "ideographic space"),
        (0x200B, "zero-width space"),
        (0x200D, "zero-width joiner"),
        (0x200E, "left-to-right mark"),
        (0x200F, "right-to-left mark"),
        (0x202E, "right-to-left override"),
        (0x2066, "direction isolate"),
        (0xFEFF, "byte-order mark"),
        (0x00AD, "soft hyphen"),
        (0x0301, "combining acute accent"),
        (0x0303, "combining tilde"),
        (0x0307, "combining dot above"),
        (0x3099, "combining kana voicing mark"),
        (0xFE0F, "variation selector"),
        (0x000B, "vertical tab"),
        (0x2028, "line separator"),
    ],
)
def test_the_check_sees_each_kind(tmp_path, point, what):
    assert is_hidden(chr(point)), what
    planted = tmp_path / "planted.py"
    planted.write_text("x = 1\ny = 'a" + chr(point) + "b'\n", encoding="utf-8")
    assert hidden_in(planted.read_text(encoding="utf-8")) == [f"U+{point:04X}"]


@pytest.mark.parametrize(
    "text",
    [
        "plain ASCII, with a tab\tand a newline\n",
        "¿Dónde está el baño? L'homme, cœur, São Paulo, Türkiye, Việt Nam",
        "東京都、コーヒー。人々（かな）「カナ」！？",
        "안녕하세요 한글",
        "這個軟體 这个软体",
        "“quotes” ‘and’ dashes – — … ² º ª → € £",
    ],
)
def test_the_check_leaves_visible_text_alone(text):
    assert hidden_in(text) == []


def test_the_check_reports_file_line_and_column(tmp_path):
    planted = tmp_path / "planted.md"
    planted.write_text("first line\nsecond" + chr(0x00A0) + "line\n", encoding="utf-8")
    assert literal_hidden_characters(planted, tmp_path) == ["planted.md:2:7 U+00A0 NO-BREAK SPACE"]
    binary = tmp_path / "clip.bin"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    assert literal_hidden_characters(binary, tmp_path) == []


def test_holds_checks_the_code_points_of_an_input():
    nbsp, acute = chr(0x00A0), chr(0x0301)
    assert holds("plain") == "plain"
    assert holds("400" + nbsp + "000", "U+00A0") == "400" + nbsp + "000"
    assert holds("cafe" + acute, "U+0301").endswith(acute)
    # look-alikes count too: a curly apostrophe, a full-width letter
    assert special_in("l" + chr(0x2019) + "ami " + chr(0xFF21)) == ["U+2019", "U+FF21"]
    with pytest.raises(AssertionError, match="written to hold"):
        holds("400 000", "U+00A0")  # a plain space where the no-break space should be
    with pytest.raises(AssertionError, match="written to hold"):
        holds("400" + nbsp + "000")  # a no-break space nobody declared
    with pytest.raises(AssertionError, match="written to hold"):
        holds("e" + acute + nbsp, "U+00A0", "U+0301")  # the order matters
