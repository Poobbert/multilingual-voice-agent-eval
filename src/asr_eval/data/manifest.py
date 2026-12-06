"""The manifest schema and the files it's stored in.

Adapters turn each source utterance into a `Record` with its split. The build turns the
records of a slice into `Utterance`s by adding the slice name, language and locale.

- Full manifests (`data/manifests/<slice>/<split>.jsonl`, gitignored) hold every field,
  transcripts included.
- Committed ID lists (`manifests/slices/<slice>/<split>.tsv`) hold only the utterance ID,
  speaker ID and duration. Their SHA-256 is the manifest hash that runs record.
"""

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator

Split = Literal["train", "dev", "test"]
SPLITS: tuple[Split, ...] = ("train", "dev", "test")
EVAL_SPLITS: tuple[Split, ...] = ("dev", "test")
MetaValue = str | int | float | bool | None

ID_LIST_HEADER = ("id", "speaker_id", "duration_s")


@dataclass(frozen=True, slots=True)
class Record:
    """One utterance as an adapter reads it, before it's assigned to a slice."""

    id: str  # "<source>/<native id>", unique across the project
    source: str
    split: Split
    speaker_id: str | None  # None only where the source has no speaker IDs (FLEURS)
    duration_s: float  # from the source's metadata
    ref_text: str  # raw, unnormalized
    audio_path: str  # the cached 16 kHz FLAC, relative to the data directory
    meta: Mapping[str, MetaValue] = field(default_factory=dict)


class Utterance(BaseModel):
    """One line of a full manifest: the schema every source shares."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    source: str
    split: Split
    language: str  # en, es, ja, zh or zh-en: picks the normalizer and metric
    locale: str
    slice: str
    speaker_id: str | None  # None only for FLEURS; never a stand-in such as a sentence ID
    duration_s: float = Field(gt=0)
    ref_text: str
    audio_path: str
    meta: dict[str, MetaValue] = Field(default_factory=dict)

    @field_validator("ref_text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("empty reference")
        return value

    @classmethod
    def from_record(cls, record: Record, *, slice: str, language: str, locale: str) -> Self:
        return cls(
            id=record.id,
            source=record.source,
            split=record.split,
            language=language,
            locale=locale,
            slice=slice,
            speaker_id=record.speaker_id,
            duration_s=record.duration_s,
            ref_text=record.ref_text,
            audio_path=record.audio_path,
            meta=dict(record.meta),
        )


def audio_path_for(utt_id: str) -> str:
    """Where the cache keeps an utterance's audio, relative to the data directory."""
    return f"audio16k/{utt_id}.flac"


def write_text_atomic(path: Path, text: str) -> None:
    """Write via a temp file and rename, so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)  # nothing half-written is left behind
        raise


def write_jsonl(path: Path, utterances: Iterable[Utterance]) -> None:
    lines = [utt.model_dump_json() + "\n" for utt in utterances]
    write_text_atomic(path, "".join(lines))


def read_jsonl(path: Path) -> list[Utterance]:
    with path.open(encoding="utf-8") as handle:
        return [Utterance.model_validate_json(line) for line in handle if line.strip()]


def format_id_list(
    utterances: Sequence[Utterance], *, include_speakers: bool, notice: str | None = None
) -> str:
    """The committed TSV: id, speaker_id and duration, sorted by id.

    `speaker_id` stays blank when the source has none (FLEURS) or when its IDs may not be
    shared (Common Voice: client_ids are pseudonymous personal data under the MDC terms).
    `notice`, for a source whose lists must carry its license and attribution, becomes a
    first line starting with `# `; readers skip lines that start with `#`.
    """
    rows = [f"# {notice}"] if notice else []
    rows.append("\t".join(ID_LIST_HEADER))
    for utt in sorted(utterances, key=lambda u: u.id):
        speaker = utt.speaker_id if include_speakers and utt.speaker_id is not None else ""
        rows.append(f"{utt.id}\t{speaker}\t{utt.duration_s:.3f}")
    return "\n".join(rows) + "\n"


@dataclass(frozen=True, slots=True)
class IdRow:
    """One line of a committed ID list."""

    id: str
    speaker_id: str | None  # None where the list leaves the column blank
    duration_s: float


def parse_id_list(text: str) -> list[IdRow]:
    """Read what `format_id_list` writes. Lines that start with `#` are skipped."""
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    if not lines or tuple(lines[0].split("\t")) != ID_LIST_HEADER:
        raise ValueError(f"an ID list starts with the header {ID_LIST_HEADER}")
    rows = []
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) != len(ID_LIST_HEADER) or not fields[0]:
            raise ValueError(f"an ID list line has an id, a speaker and a duration: {line!r}")
        utt_id, speaker, duration = fields
        rows.append(IdRow(utt_id, speaker or None, float(duration)))
    return rows


def id_list_body(text: str) -> str:
    """An ID list without its comment lines: the header and one line per recording.

    This is what a manifest hash covers. The line a list may start with, its source's
    license and attribution, is wording, and wording can change. Which recordings a slice
    holds, each with its speaker and duration, is what a run was made on.
    """
    return "".join(line for line in text.splitlines(keepends=True) if not line.startswith("#"))


def read_id_list(path: Path) -> list[IdRow]:
    return parse_id_list(path.read_text(encoding="utf-8"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump_json(data: object) -> str:
    """Deterministic JSON for committed files: sorted keys, two-space indent, final newline."""
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
