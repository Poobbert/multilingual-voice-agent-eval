"""ASCEND (`CAiRE/ASCEND`): Mandarin–English code-switching conversations, re-split by conversation.

- **Files:** one parquet file per official split (train is in three parts). Columns: `id`,
  `path`, `audio` {bytes, path} (16 kHz WAV), `transcription`, `duration`, `language`
  (zh/en/mixed), `original_speaker_id`, `session_id` and `topic`.
- **IDs:** `id` restarts in every split, so the utterance ID is the audio file name, which
  is unique.
- **Speakers:** the speaker is `original_speaker_id`. The `spkN` in a file name is a
  conversation slot, not a speaker: slots 2k-1 and 2k are the two sides of conversation k.
  Three people took part twice, which links some conversations into larger units.
- **Why re-split:** the official test split has two speakers, and in every test and
  validation conversation the partner's side is in train.
- **The re-split (docs/DATA.md):** speakers and conversations are grouped into disjoint
  units (connected components).
  - Test: the units of the official-test speakers, plus `test_pairs` seeded two-person units.
  - Dev: `dev_pairs` seeded two-person units.
  - Train: every other unit.
- **The official test split** stays available as the `scheme: official` comparability slice.
  Its speakers are inside our test split.

Parquet files are read with `pq.ParquetFile`, not `pq.read_table`. With pyarrow 26.0.1,
`read_table`'s threaded reader makes the interpreter abort at exit on this machine.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from asr_eval.config import AscendSlice, RemoteFile, SlicesConfig, SliceSpec
from asr_eval.data.audio import RawAudio
from asr_eval.data.download import Http, Log, Mirrors, download, hf_url
from asr_eval.data.manifest import SPLITS, Record, Split, audio_path_for
from asr_eval.data.source import SourceAdapter
from asr_eval.data.splits import assign_units

FILENAME = re.compile(r"^ses(?P<session>\d+)_spk(?P<slot>\d+)(?:_\d+)?_L(?P<line>\d+)_")
OFFICIAL_SPLITS: dict[str, Split] = {"train": "train", "validation": "dev", "test": "test"}
META_COLUMNS = ["audio.path", "transcription", "duration", "language", "original_speaker_id",
                "session_id", "topic"]  # fmt: skip


class AscendFormatError(ValueError):
    """ASCEND's data doesn't have the structure this adapter relies on."""


def conversation_of(file_name: str) -> int:
    """Conversation k is made of slots 2k-1 and 2k: `ses1_spk17_L3818_...` is conversation 9."""
    match = FILENAME.match(file_name)
    if match is None:
        raise AscendFormatError(f"unexpected ASCEND file name {file_name!r}")
    return (int(match["slot"]) + 1) // 2


def speaker_name(original_id: int) -> str:
    return f"speaker_{original_id:02d}"


def units_of(conversations: dict[int, set[str]]) -> list[frozenset[str]]:
    """Connected components of speakers linked by conversations."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for speakers in conversations.values():
        first, *rest = sorted(speakers)
        for other in rest:
            parent[find(other)] = find(first)
        find(first)
    groups: dict[str, set[str]] = defaultdict(set)
    for speaker in parent:
        groups[find(speaker)].add(speaker)
    return sorted((frozenset(group) for group in groups.values()), key=sorted)


def unit_name(unit: frozenset[str]) -> str:
    return "+".join(sorted(unit))


@dataclass(frozen=True)
class Row:
    """One ASCEND utterance's metadata, as read from parquet."""

    file: str  # the parquet file it's in
    file_name: str  # the audio file name, unique
    text: str
    duration: float
    tag: str  # zh, en or mixed
    speaker: str
    conversation: int
    session: int
    topic: str
    official_split: Split


def official_split(remote_path: str) -> Split:
    name = remote_path.rsplit("/", 1)[-1].split("-", 1)[0]
    if name not in OFFICIAL_SPLITS:
        raise AscendFormatError(f"can't tell the split of {remote_path}")
    return OFFICIAL_SPLITS[name]


class AscendAdapter(SourceAdapter):
    source = "ascend"
    disjoint_keys = ("conversation",)

    def __init__(self, config: SlicesConfig, raw_dir: Path, log: Log) -> None:
        super().__init__(config, raw_dir, log)
        self._table = ""  # manifests/splits/ascend_speakers.tsv, filled by load()

    def planned_downloads(self) -> list[tuple[Path, RemoteFile]]:
        return [(self.source_dir / r.path, r) for r in self.config.sources.ascend.files]

    def download(self, http: Http) -> None:
        source = self.config.sources.ascend
        for dest, remote in self.planned_downloads():
            url = hf_url(source.repo_id, source.revision, remote.path)
            download(dest, remote, Mirrors([url]), http=http, log=self.log)

    def read_rows(self) -> list[Row]:
        rows = []
        for dest, remote in self.planned_downloads():
            split = official_split(remote.path)
            for item in pq.ParquetFile(dest).read(columns=META_COLUMNS).to_pylist():
                file_name = item["audio"]["path"]
                rows.append(
                    Row(
                        file=remote.path,
                        file_name=file_name,
                        text=item["transcription"],
                        duration=float(item["duration"]),
                        tag=item["language"],
                        speaker=speaker_name(int(item["original_speaker_id"])),
                        conversation=conversation_of(file_name),
                        session=int(item["session_id"]),
                        topic=item["topic"],
                        official_split=split,
                    )
                )
        return rows

    def load(self) -> list[Record]:
        rows = self.read_rows()
        conversations: dict[int, set[str]] = defaultdict(set)
        for row in rows:
            conversations[row.conversation].add(row.speaker)
        odd = {
            conv: sorted(speakers) for conv, speakers in conversations.items() if len(speakers) != 2
        }
        if odd:
            raise AscendFormatError(f"conversations without exactly two speakers: {odd}")
        units = units_of(conversations)
        unit_of = {speaker: unit_name(unit) for unit in units for speaker in unit}
        official_test = {row.speaker for row in rows if row.official_split == "test"}
        settings = self.config.sources.ascend
        assignment = assign_units(
            [unit_name(unit) for unit in units],
            required_test=sorted({unit_of[speaker] for speaker in official_test}),
            candidates=[unit_name(unit) for unit in units if len(unit) == 2],
            n_test=settings.test_pairs,
            n_dev=settings.dev_pairs,
            seed=self.config.seed,
            namespace="ascend/units",
        )
        self._describe(rows, conversations, unit_of, assignment)
        return [
            Record(
                id=f"ascend/{row.file_name.removesuffix('.wav')}",
                source="ascend",
                split=assignment[unit_of[row.speaker]],
                speaker_id=row.speaker,
                duration_s=row.duration,
                ref_text=row.text,
                audio_path=audio_path_for(f"ascend/{row.file_name.removesuffix('.wav')}"),
                meta={
                    "tag": row.tag,
                    "official_split": row.official_split,
                    "conversation": f"conversation_{row.conversation:02d}",
                    "unit": unit_of[row.speaker],
                    "session": row.session,
                    "topic": row.topic,
                    "file": row.file,
                    "file_name": row.file_name,
                },
            )
            for row in rows
        ]

    def _describe(
        self,
        rows: Sequence[Row],
        conversations: dict[int, set[str]],
        unit_of: dict[str, str],
        assignment: dict[str, Split],
    ) -> None:
        """Notes for docs/DATA.md and the committed speaker-to-split table."""
        official: dict[str, set[str]] = defaultdict(set)  # speaker -> official splits
        sides: dict[int, set[str]] = defaultdict(set)  # conversation -> official splits
        for row in rows:
            official[row.speaker].add(row.official_split)
            sides[row.conversation].add(row.official_split)
        by_split = Counter(row.official_split for row in rows)
        speakers_by_official = {
            split: sorted(s for s, splits in official.items() if split in splits)
            for split in SPLITS
        }
        straddling = sum(1 for splits in sides.values() if len(splits) > 1)
        self.notes.append(
            "official splits: "
            + ", ".join(f"{s} {len(speakers_by_official[s])} speakers" for s in SPLITS)
            + f" ({', '.join(f'{s} {by_split[s]} utterances' for s in SPLITS)});"
            f" {straddling} of {len(conversations)} conversations straddle two official splits"
        )
        twice = sorted(
            s for s, n in Counter(s for v in conversations.values() for s in v).items() if n > 1
        )
        self.notes.append(
            f"{len(conversations)} conversations form {len(set(unit_of.values()))} disjoint units;"
            f" {', '.join(twice) or 'nobody'} took part in two conversations"
        )
        for split in ("test", "dev", "train"):
            names = sorted(name for name, s in assignment.items() if s == split)
            n_speakers = sum(len(name.split("+")) for name in names)
            self.notes.append(f"our {split}: {n_speakers} speakers, units {', '.join(names)}")
        convs_of: dict[str, list[int]] = defaultdict(list)
        for conv, speakers in sorted(conversations.items()):
            for speaker in speakers:
                convs_of[speaker].append(conv)
        lines = ["speaker\tunit\tconversations\tsplit\tofficial_split"]
        for speaker in sorted(unit_of):
            lines.append(
                "\t".join(
                    [
                        speaker,
                        unit_of[speaker],
                        ",".join(map(str, convs_of[speaker])),
                        assignment[unit_of[speaker]],
                        ",".join(s for s in SPLITS if s in official[speaker]),
                    ]
                )
            )
        self._table = "\n".join(lines) + "\n"

    def select(self, spec: SliceSpec, records: Sequence[Record]) -> list[Record]:
        assert isinstance(spec, AscendSlice)
        members = [r for r in records if spec.tag is None or r.meta["tag"] == spec.tag]
        if spec.scheme == "official":
            members = [r for r in members if r.meta["official_split"] == "test"]
            if any(r.split != "test" for r in members):
                raise AscendFormatError("an official-test utterance is outside our test split")
        return members

    def raw_audio(self, records: Sequence[Record]) -> Iterator[tuple[Record, RawAudio]]:
        wanted: dict[str, dict[str, Record]] = defaultdict(dict)
        for record in records:
            wanted[str(record.meta["file"])][str(record.meta["file_name"])] = record
        for remote_path, by_name in sorted(wanted.items()):
            parquet = pq.ParquetFile(self.source_dir / remote_path)
            for batch in parquet.iter_batches(columns=["audio"], batch_size=256):
                for audio in batch.column("audio").to_pylist():
                    record = by_name.get(audio["path"])
                    if record is not None:
                        yield record, RawAudio(data=audio["bytes"])

    def split_tables(self) -> dict[str, str]:
        return {"ascend_speakers.tsv": self._table} if self._table else {}

    def provenance(self) -> dict[str, object]:
        source = self.config.sources.ascend
        return {
            "repo_id": source.repo_id,
            "revision": source.revision,
            "test_pairs": source.test_pairs,
            "dev_pairs": source.dev_pairs,
        }
