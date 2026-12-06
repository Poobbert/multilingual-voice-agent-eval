"""`asr-eval data answer <folder>`: answer an export one key at a time.

The parentheses check and the number pairs are decided by a person: human judgments are
entered by a person, never generated. This helper only saves that person the hand-editing
of a TSV. It goes through the questions that have no answer yet, shows each one, and
writes the key that was pressed: `yes`, `no` or `unclear`.

What it never does: suggest an answer, fill one in on its own, or touch any cell but the
one being answered. A key that is not one of its six writes nothing. The file is saved
after every answer, through a temporary file, so a session can stop anywhere and be
taken up again: the next run asks what is still blank.

A folder is one of three kinds, told by its file and its last columns:

- `clips.tsv` ending in `said`: the parentheses check, one question per clip;
- `clips.tsv` ending in `said_cjk`, `said_latin`: the Chinese parentheses check, one
  question per kind of parentheses that the clip has;
- `pairs.tsv` ending in `same`: the number pairs, one question per pair.
"""

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from asr_eval.data.listen import KINDS, SAID, SPLIT_ANSWERS, parts_by_kind
from asr_eval.normalize.base import nfkc, parenthesized, parenthesized_kind

CLIPS_FILE = "clips.tsv"
PAIRS_FILE = "pairs.tsv"
# The keys that write an answer, and what each writes.
ANSWERS = {"y": "yes", "n": "no", "u": "unclear"}
SKIP, BACK, QUIT = "s", "b", "q"
KEYS_LINE = "y yes · n no · u unclear · s skip for now · b back one · q save and quit"

Mode = Literal["parentheses", "parentheses_by_kind", "numbers"]
# How a piece of the shown text is marked: not at all, as parenthesized words, or as
# parentheses of one kind (the Chinese check).
Mark = Literal["", "mark", "cjk", "latin"]

ASKED = {
    "said": "Are the marked words said, in addition to the rest?",
    "said_cjk": "Are the words in the parentheses that hold Chinese characters said?",
    "said_latin": "Are the words in the parentheses that hold no Chinese character said?",
    "same": "Do the two sides say the same number?",
}


class AnswerError(RuntimeError):
    """A folder can't be answered as it stands."""


@dataclass(frozen=True)
class Question:
    """One cell to answer: a row of the file and one of its answer columns."""

    row: int  # index into the file's rows, the header not counted
    column: str


@dataclass(frozen=True)
class View:
    """What is shown for a question. Nothing in it is an answer but the person's own,
    when they come back to a question they have answered."""

    heading: str  # "row 7 · 07.flac · 6.2 s"
    text: Sequence[tuple[str, Mark]]  # the text in pieces, each with how it is marked
    details: Sequence[tuple[str, str]]  # label and value: romaji, the parts asked about
    asked: str
    answered: str | None  # what this cell holds already, in the person's own words


def _split(line: str) -> tuple[list[str], str]:
    """A line's cells and its ending, which is kept as it is (a file that went through a
    Windows editor ends its lines in a carriage return)."""
    ending = "\r" if line.endswith("\r") else ""
    return (line[:-1] if ending else line).split("\t"), ending


class AnswerFile:
    """An export a person fills in, held as its own lines so that writing one cell
    leaves every other byte of the file as it was."""

    def __init__(self, path: Path) -> None:
        self.path = path
        lines = path.read_bytes().decode("utf-8").split("\n")
        self.header, self._header_ending = _split(lines[0])
        self._rows = [_split(line) for line in lines[1:]]
        # What follows the last row: an empty piece for the final newline.
        self._tail = 0
        while self._rows and self._rows[-1] == ([""], ""):
            self._rows.pop()
            self._tail += 1
        self.mode = self._mode()
        self._check()

    def _mode(self) -> Mode:
        name, last = self.path.name, tuple(self.header[-2:])
        if name == PAIRS_FILE and last[-1:] == ("same",):
            return "numbers"
        if name == CLIPS_FILE and last == SPLIT_ANSWERS:
            return "parentheses_by_kind"
        if name == CLIPS_FILE and last[-1:] == ("said",):
            return "parentheses"
        raise AnswerError(
            f"{self.path}: not an export this helper answers. It takes a {CLIPS_FILE} that ends"
            f" in `said` (or `said_cjk`, `said_latin`) and a {PAIRS_FILE} that ends in `same`."
        )

    def cell(self, row: int, column: str) -> str:
        cells = self._rows[row][0]
        index = self.header.index(column)
        return cells[index] if index < len(cells) else ""

    def answer(self, question: Question) -> str:
        return self.cell(question.row, question.column).strip().lower()

    def _check(self) -> None:
        """Every answer already in the file is yes, no or unclear, and none is about
        parentheses a clip does not have. A file that fails is left alone."""
        asked = set(self.questions())
        for question in self._cells():
            value = self.answer(question)
            applies = question in asked
            line = question.row + 2
            if value and value not in SAID:
                raise AnswerError(
                    f"{self.path}, line {line}: `{question.column}` is yes, no or unclear:"
                    f" {value!r}. Nothing was changed."
                )
            if value and not applies:
                raise AnswerError(
                    f"{self.path}, line {line}: `{question.column}` has an answer, and the clip"
                    " has no parentheses of that kind. Nothing was changed."
                )

    def _columns(self) -> tuple[str, ...]:
        return SPLIT_ANSWERS if self.mode == "parentheses_by_kind" else (self.header[-1],)

    def _cells(self) -> list[Question]:
        """Every answer cell of every row that holds anything at all."""
        return [
            Question(row, column)
            for row, (cells, _) in enumerate(self._rows)
            if any(cell.strip() for cell in cells)
            for column in self._columns()
        ]

    def questions(self) -> list[Question]:
        """Every question the file holds, answered or not, in the file's order. For the
        Chinese check a clip is asked about a kind of parentheses only when it has it."""
        if self.mode != "parentheses_by_kind":
            return self._cells()
        found = []
        for row in sorted({question.row for question in self._cells()}):
            parts = parts_by_kind(self.cell(row, "text"))
            found += [
                Question(row, column)
                for kind, column in zip(KINDS, SPLIT_ANSWERS, strict=True)
                if parts[kind]
            ]
        return found

    def unanswered(self) -> list[Question]:
        return [question for question in self.questions() if not self.answer(question)]

    def write(self, question: Question, value: str) -> None:
        """Put `value` into one cell and save the file. Only a person's key gets here."""
        if value not in SAID:
            raise ValueError(f"an answer is yes, no or unclear: {value!r}")
        cells = self._rows[question.row][0]
        index = self.header.index(question.column)
        cells += [""] * (index + 1 - len(cells))  # an editor may have trimmed empty cells
        cells[index] = value
        self._save()

    def _save(self) -> None:
        lines = ["\t".join(self.header) + self._header_ending]
        lines += ["\t".join(cells) + ending for cells, ending in self._rows]
        lines += [""] * self._tail
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            tmp.write_bytes("\n".join(lines).encode("utf-8"))
            os.replace(tmp, self.path)
        except BaseException:
            tmp.unlink(missing_ok=True)  # nothing half-written is left behind
            raise

    # --- what is shown ---------------------------------------------------------------------

    def _marked(self, text: str, by_kind: bool) -> list[tuple[str, Mark]]:
        """The text as the export's page shows it, cut at its parenthesized parts."""
        shown = nfkc(text)
        pieces: list[tuple[str, Mark]] = []
        at = 0
        for part in parenthesized(shown):
            start = shown.index(part, at)
            if start > at:
                pieces.append((shown[at:start], ""))
            pieces.append((part, parenthesized_kind(part) if by_kind else "mark"))
            at = start + len(part)
        if at < len(shown):
            pieces.append((shown[at:], ""))
        return pieces

    def view(self, question: Question) -> View:
        row = question.row

        def cell(column: str) -> str:
            return self.cell(row, column) if column in self.header else ""

        details: list[tuple[str, str]] = []
        if self.mode == "numbers":
            heading = (
                f"row {cell('n')} · seen {cell('count')} time(s), by {cell('systems')} system(s)"
            )
            text: list[tuple[str, Mark]] = [
                ("reference   ", ""),
                (cell("reference"), "mark"),
                ("\nrecognizer  ", ""),
                (cell("recognizer"), "mark"),
            ]
            details.append(("with the number step, both become", cell("becomes")))
            if "reference_romaji" in self.header:
                # Machine-made, and sometimes wrong for numbers: the label says so.
                details.append(("reference, read by machine", cell("reference_romaji")))
                details.append(("recognizer, read by machine", cell("recognizer_romaji")))
        else:
            heading = f"row {cell('n')} · {cell('clip')} · {cell('seconds')} s"
            by_kind = self.mode == "parentheses_by_kind"
            text = self._marked(cell("text"), by_kind)
            if cell("romaji"):
                details.append(("romaji (machine-made, sometimes wrong)", cell("romaji")))
            if by_kind:
                kind = question.column.removeprefix("said_")
                label = "blue, with Chinese characters" if kind == "cjk" else "orange, with none"
                details.append((f"asked about ({label})", cell(kind)))
            else:
                parts = " ".join(part for part, mark in text if mark)
                details.append(("in parentheses", parts))
        return View(heading, text, details, ASKED[question.column], self.answer(question) or None)


Show = Callable[[View, int, int], None]


def run(
    file: AnswerFile, read_key: Callable[[], str], show: Show, say: Callable[[str], None]
) -> int:
    """Go through the questions that have no answer, one key each. Returns how many
    answers were written.

    `read_key` gives one key, and raises EOFError when there is no more input, which
    ends the session like `q`. `show` gets a question with its place and the count of
    questions in this session. Nothing is written but in answer to `y`, `n` or `u`.
    """
    queue = file.unanswered()
    if not queue:
        say("Every question in this folder has an answer.")
        return 0
    written = 0
    at = 0
    shown = None
    while at < len(queue):
        question = queue[at]
        if shown != at:  # a key that does nothing does not print the question again
            show(file.view(question), at + 1, len(queue))
            shown = at
        try:
            key = read_key().lower()
        except (EOFError, KeyboardInterrupt):
            say("No more input: stopped here. Everything answered so far is saved.")
            break
        if not key.strip():
            continue  # Enter, a space: nothing is pressed, nothing is written
        if key in ANSWERS:
            file.write(question, ANSWERS[key])
            written += 1
            say(f"  {ANSWERS[key]}: saved")
            at += 1
        elif key == SKIP:
            say("  skipped for now")
            at += 1
        elif key == BACK:
            if at == 0:
                say("  This is the first one of this session: there is nothing to go back to.")
            else:
                at -= 1
        elif key == QUIT:
            say("  Stopped. Everything answered so far is saved.")
            break
        else:
            say("  Not a known key, and nothing was written.")
            say(f"  [{KEYS_LINE}]")
    left = len(file.unanswered())
    if left:
        say(f"{left} question(s) still have no answer: run the same command to take them up.")
    return written


def find(folder: Path) -> Path:
    """The file to answer, from a folder or from the file itself."""
    if folder.is_file():
        return folder
    found = [folder / name for name in (CLIPS_FILE, PAIRS_FILE) if (folder / name).is_file()]
    if len(found) != 1:
        raise AnswerError(
            f"{folder}: expected one of {CLIPS_FILE} (a parentheses export) or {PAIRS_FILE}"
            " (number pairs) in it"
        )
    return found[0]
