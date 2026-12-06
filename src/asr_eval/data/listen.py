"""`asr-eval data listen`: copy a seeded sample of a slice's clips to a folder to listen to.

For checks that only an ear can make: whether speakers sound the way a slice's label says,
whether a synthetic voice is right for its market. The export has the clips, the text of
each and a page to play them from. It holds no speaker IDs, and it stays under data/.

The sample takes one clip from each speaker first, in seeded order, then a second from each,
until it has enough: hearing thirty speakers says more than hearing one speaker thirty times.

**The parentheses check** (`--where parentheses`, dev only). Whether the words inside
parentheses are kept or dropped is frozen per language from what speakers said, never from
which variant gives the lower error rate (docs/METRICS.md). The export holds dev clips whose
reference has such words, spread across sentences, with the words highlighted and an empty
`said` column. A person fills it in with yes, no or unclear; `parentheses_rule` then gives
the rule, by a threshold fixed before anyone listened.

**Chinese is judged by what the parentheses hold.** A Chinese reference can
have a phrase in Chinese characters in parentheses, which speakers mostly read aloud, and
a gloss in Latin script, which they mostly skip: no single answer fits a clip with both.
So a Chinese export has two columns, `said_cjk` and `said_latin`, each left blank where
the clip has no parentheses of that kind. The same threshold is applied to each column,
and `split_parentheses_rule` puts the two answers together.
"""

import csv
import html
import shutil
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from asr_eval.config import Parentheses
from asr_eval.data.manifest import Utterance, write_text_atomic
from asr_eval.data.splits import ranked
from asr_eval.normalize.base import nfkc, parenthesized, parenthesized_kind

# The answers the `said` column takes, and how many judged clips a rule needs.
SAID = ("yes", "no", "unclear")
MIN_JUDGED = 10
PARENTHESES_NOTE = (
    "Dev clips whose text has words in parentheses (highlighted). For each clip: are the"
    " highlighted words said, in addition to the rest? Write yes, no or unclear in the"
    " `said` column of clips.tsv. A reading gloss that repeats the word before it counts"
    " as said only if the speaker says it twice."
)


# The languages whose parentheses are judged by what they hold, the two answer columns of
# their export, and what a person is asked.
SPLIT_LANGUAGES = frozenset({"zh"})
SPLIT_ANSWERS = ("said_cjk", "said_latin")
KINDS = ("cjk", "latin")
SPLIT_NOTE = (
    "Dev clips whose text has words in parentheses. Blue: parentheses that hold Chinese"
    " characters. Orange: parentheses that hold none (a gloss in Latin script, an"
    " abbreviation). For each clip, and for each colour it has: are those words said, in"
    " addition to the rest? Write yes, no or unclear in `said_cjk` for the blue ones and in"
    " `said_latin` for the orange ones, in clips.tsv. Leave a column blank where the clip"
    " has no parentheses of that colour: the `cjk` and `latin` columns show what each one"
    " refers to."
)


def parts_by_kind(text: str) -> dict[str, list[str]]:
    """A text's parenthesized parts, marks included, by what they hold."""
    found: dict[str, list[str]] = {kind: [] for kind in KINDS}
    for part in parenthesized(nfkc(text)):
        found[parenthesized_kind(part)].append(part)
    return found


def _speaker(utterance: Utterance) -> str:
    return utterance.speaker_id or utterance.id


def by_sentence(utterance: Utterance) -> str:
    """Groups the recordings of one sentence, for a sample spread across sentences."""
    return utterance.ref_text


def has_parentheses(utterance: Utterance) -> bool:
    """Whether the reference has words in parentheses, ASCII or full-width."""
    return bool(parenthesized(nfkc(utterance.ref_text)))


def sample_across_speakers(
    utterances: Sequence[Utterance],
    count: int,
    *,
    seed: int,
    namespace: str,
    group: Callable[[Utterance], str] = _speaker,
) -> list[Utterance]:
    """Up to `count` utterances, spread over as many speakers as possible (seeded).

    `group` names what to spread over instead: `by_sentence` takes one recording of each
    sentence before a second of any.
    """
    by_speaker: dict[str, list[Utterance]] = defaultdict(list)
    by_id = {utt.id: utt for utt in utterances}
    for utt_id in ranked(by_id, seed=seed, namespace=f"{namespace}/clips"):
        utt = by_id[utt_id]
        by_speaker[group(utt)].append(utt)
    speakers = ranked(by_speaker, seed=seed, namespace=f"{namespace}/speakers")
    chosen: list[Utterance] = []
    turn = 0
    while len(chosen) < min(count, len(by_id)):
        for speaker in speakers:
            if turn < len(by_speaker[speaker]) and len(chosen) < count:
                chosen.append(by_speaker[speaker][turn])
        turn += 1
    return chosen


def _highlighted(text: str, *, by_kind: bool = False) -> str:
    """The text as HTML, with every parenthesized part marked; with `by_kind`, marked by
    what it holds."""
    marked = html.escape(nfkc(text))
    for part in dict.fromkeys(parenthesized(nfkc(text))):
        tag = f'<mark class="{parenthesized_kind(part)}">' if by_kind else "<mark>"
        marked = marked.replace(html.escape(part), f"{tag}{html.escape(part)}</mark>")
    return marked


class AnswersExist(RuntimeError):
    """An export would overwrite a `clips.tsv` that a person has written answers into."""


def answered_rows(path: Path) -> int:
    """How many rows of an exported file have something in a column a person fills in:
    the last one (`notes`, `said`, `same`), or the last two of a Chinese parentheses
    export (`said_cjk` and `said_latin`)."""
    if not path.exists():
        return 0
    header, *rows = path.read_text(encoding="utf-8").split("\n")
    answers = 2 if tuple(header.split("\t")[-2:]) == SPLIT_ANSWERS else 1
    return sum(any(cell.strip() for cell in row.split("\t")[-answers:]) for row in rows if row)


def export_clips(
    chosen: Sequence[Utterance],
    *,
    data_dir: Path,
    dest: Path,
    title: str,
    note: str,
    answer: str = "notes",
    highlight_parentheses: bool = False,
    by_kind: bool = False,
    reading: Callable[[str], str] | None = None,
) -> Path:
    """Copy the clips to `dest` as 01.flac, 02.flac, ..., with `clips.tsv` and `index.html`.

    `answer` names the empty last column of `clips.tsv`, which only a person fills in.
    With `by_kind` (the Chinese parentheses check) there are two, `said_cjk` and
    `said_latin`, after two columns that list each clip's parentheses of either kind.
    If the folder already has a `clips.tsv` with answers in it, nothing is written and
    `AnswersExist` is raised: a second export must never erase what a person wrote.
    `reading` adds a column that says how each text is read: romaji for Japanese, which is
    machine-made and says so.
    """
    filled = answered_rows(dest / "clips.tsv")
    if filled:
        raise AnswersExist(
            f"{dest / 'clips.tsv'} holds {filled} answer(s) written by a person. Nothing was"
            " exported. Move that folder away first for a fresh export."
        )
    dest.mkdir(parents=True, exist_ok=True)
    answers = list(SPLIT_ANSWERS) if by_kind else [answer]
    kinds = list(KINDS) if by_kind else []
    columns = ["n", "clip", "seconds", "text", *(["romaji"] if reading else []), *kinds, *answers]
    rows = ["\t".join(columns)]
    players = []
    for number, utt in enumerate(chosen, start=1):
        name = f"{number:02d}.flac"
        shutil.copyfile(data_dir / utt.audio_path, dest / name)
        read = [reading(utt.ref_text)] if reading else []
        parts = parts_by_kind(utt.ref_text)
        listed = [" ".join(parts[kind]) for kind in kinds]
        blank = [""] * len(answers)
        rows.append(
            "\t".join(
                [str(number), name, f"{utt.duration_s:.1f}", utt.ref_text, *read, *listed, *blank]
            )
        )
        text = (
            _highlighted(utt.ref_text, by_kind=by_kind)
            if highlight_parentheses
            else html.escape(utt.ref_text)
        )
        players.append(
            f"<tr><td>{number}</td><td>{text}</td>"
            + "".join(f"<td>{html.escape(item)}</td>" for item in read)
            + f"<td>{utt.duration_s:.1f} s</td>"
            f'<td><audio controls preload="none" src="{name}"></audio></td></tr>'
        )
    write_text_atomic(dest / "clips.tsv", "\n".join(rows) + "\n")
    reading_head = "<th>Reading (machine-made, sometimes wrong)</th>" if reading else ""
    page = (
        "<!DOCTYPE html><meta charset='utf-8'><title>" + html.escape(title) + "</title>"
        "<style>body{font-family:sans-serif;max-width:60rem;margin:2rem auto}"
        "td,th{padding:.3rem .6rem;text-align:left;vertical-align:middle}"
        "mark.cjk{background:#cde2fb}mark.latin{background:#fbd9b0}</style>"
        f"<h1>{html.escape(title)}</h1><p>{html.escape(note)}</p>"
        f"<table><tr><th>#</th><th>Text</th>{reading_head}<th>Length</th><th>Listen</th></tr>"
        f"{''.join(players)}</table>"
    )
    write_text_atomic(dest / "index.html", page)
    return dest / "index.html"


@dataclass(frozen=True)
class SaidTally:
    """What a person wrote in the `said` column of one or more exports."""

    yes: int = 0
    no: int = 0
    unclear: int = 0
    blank: int = 0  # not listened to yet

    def __add__(self, other: "SaidTally") -> "SaidTally":
        return SaidTally(
            self.yes + other.yes,
            self.no + other.no,
            self.unclear + other.unclear,
            self.blank + other.blank,
        )

    @property
    def judged(self) -> int:
        return self.yes + self.no


def read_said_by_kind(path: Path) -> dict[str, SaidTally]:
    """Count the answers of a Chinese parentheses export, per kind of parentheses.

    A clip counts for a kind only when its text has parentheses of that kind: there a blank
    is "not heard yet". Where it has none, the cell has to be blank, and an answer is an
    error: it would be an answer about nothing. So is anything but yes, no or unclear.
    """
    counts = {kind: dict.fromkeys((*SAID, "blank"), 0) for kind in KINDS}
    with path.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(
            csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE), 2
        ):
            parts = parts_by_kind(row["text"])
            for kind, column in zip(KINDS, SPLIT_ANSWERS, strict=True):
                if column not in row:
                    raise ValueError(f"{path}: no `{column}` column")
                answer = (row[column] or "").strip().lower()
                if answer and answer not in SAID:
                    raise ValueError(
                        f"{path}, line {line}: `{column}` is yes, no or unclear: {answer!r}"
                    )
                if not parts[kind]:
                    if answer:
                        raise ValueError(
                            f"{path}, line {line}: `{column}` has an answer, and the clip has"
                            " no parentheses of that kind"
                        )
                    continue
                counts[kind][answer or "blank"] += 1
    return {kind: SaidTally(**counts[kind]) for kind in KINDS}


def read_said(path: Path, column: str = "said") -> SaidTally:
    """Count the answers in a `clips.tsv`, or in another file a person fills in whose
    answer column is `column`. Anything but yes, no, unclear or blank is an error: a typo
    must not be read as an answer."""
    counts = dict.fromkeys((*SAID, "blank"), 0)
    with path.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(
            csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE), 2
        ):
            if column not in row:
                raise ValueError(f"{path}: no `{column}` column")
            answer = (row[column] or "").strip().lower()
            if answer and answer not in SAID:
                raise ValueError(
                    f"{path}, line {line}: `{column}` is yes, no or unclear: {answer!r}"
                )
            counts[answer or "blank"] += 1
    return SaidTally(**counts)


def parentheses_rule(tally: SaidTally, min_judged: int = MIN_JUDGED) -> Parentheses | None:
    """The rule a tally gives: keep the words when they were said in more than half of the
    clips judged yes or no, drop them otherwise.

    With fewer than `min_judged` judged clips there is no rule (None): the language stays
    on the default, and the report says so. The threshold was fixed before anyone listened,
    and nothing here looks at an error rate.
    """
    if tally.judged < min_judged:
        return None
    return "keep" if tally.yes > tally.no else "drop"


def split_parentheses_rule(
    cjk: SaidTally, latin: SaidTally, min_judged: int = MIN_JUDGED
) -> Parentheses:
    """The rule two tallies give, one per kind of parentheses, each by `parentheses_rule`:
    kept when said in more than half of the clips judged, with at least `min_judged`
    judged, and dropped otherwise.

    Both kept is "keep", both dropped is "drop", and the two mixed rules keep the one kind
    and drop the other.
    """
    keeps = {
        kind: parentheses_rule(tally, min_judged) == "keep"
        for kind, tally in (("cjk", cjk), ("latin", latin))
    }
    if keeps["cjk"] and keeps["latin"]:
        return "keep"
    if keeps["cjk"]:
        return "keep_cjk"
    return "keep_latin" if keeps["latin"] else "drop"
