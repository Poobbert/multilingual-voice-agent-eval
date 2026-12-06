"""Speech-MASSIVE test (`FBK-MT/Speech-MASSIVE-test`): real speech for MASSIVE's test requests.

- **Files:** `<market>/test-*.parquet`, one or more per market, with embedded 16 kHz WAVs.
  Read with `pq.ParquetFile` (see `ascend.py` for why).
- **Columns used:** `id` (the MASSIVE utterance ID), `locale`, `partition`, `utt` (the text
  the speaker was shown), `scenario_str`, `intent_str`, `audio` {bytes, path},
  `is_validated`, `is_transcript_reported`, and the speaker columns.
- **Gated:** the repo asks each account to accept its access conditions, so downloads
  send HF_TOKEN.
- **Evaluation only:** the license is CC BY-NC-SA, and it is the test
  instrument. Nothing here is ever training data, and the build refuses a train record.
- **Slices hold the requests.** A recording is in a slice only when its MASSIVE ID is one
  of its market's tool-call requests (MASSIVE-Agents), so speech and tool calls are scored
  on the same utterances. The other recordings are counted and left out.
- **Two flags, two rules:**
  - `is_validated` false means the audio may not match the text. Those recordings are left
    out of the reported slices and go to a supplement slice (`recordings: unvalidated`),
    so that one extra row can be scored with them included.
  - `is_transcript_reported` means a speaker found the text itself wrong. The recording
    still says what the text says, so it stays in the reported slices; the flag is kept in
    the manifest so that one extra row can be scored without those recordings.
- **Birthplace slices.** A slice can be limited to the speakers born in one country
  (`born:`), from the speaker metadata. That is where a speaker was born, not an accent.
- **Dev and test** both come from this test split: a request in the dev subset puts
  its recording in dev. So dev and test share speakers, which the build logs instead of
  refusing, as nothing trains on this source.
- **Speakers:** `speaker_id` looks like a crowd-platform participant ID and comes with
  age, ethnicity and nationality. So the IDs stay local, as for Common Voice, and the
  committed lists leave the speaker column blank.
- **Durations** aren't a column, so they are read from each WAV's header.
"""

import io
import os
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import pyarrow.parquet as pq
import soundfile

from asr_eval.config import RemoteFile, SliceSpec, SpeechMassiveSlice
from asr_eval.data.audio import RawAudio
from asr_eval.data.download import GatedHf, Http, Mirrors, download, hf_token, hf_url
from asr_eval.data.manifest import EVAL_SPLITS, Record, Split, audio_path_for
from asr_eval.data.massive_agents import MassiveAgents
from asr_eval.data.source import SourceAdapter

SOURCE = "speech_massive"
SMALL_GROUP = 3  # a country or language with fewer speakers than this is not named
META_COLUMNS = [
    "id",
    "locale",
    "partition",
    "utt",
    "scenario_str",
    "intent_str",
    "is_validated",
    "is_transcript_reported",
    "speaker_id",
    "speaker_sex",
    "speaker_age",
    "speaker_country_of_birth",
    "speaker_country_of_residence",
    "speaker_first_language",
]
BATCH = 256


class SpeechMassiveFormatError(ValueError):
    """Speech-MASSIVE's data doesn't have the structure this adapter relies on."""


def market_of(remote_path: str) -> str:
    """`es-ES/test-00000-of-00003.parquet` belongs to market `es-ES`."""
    market, _, name = remote_path.partition("/")
    if not name.startswith("test-"):
        raise SpeechMassiveFormatError(f"not a Speech-MASSIVE test file: {remote_path}")
    return market


def wav_duration(data: bytes) -> float:
    info = soundfile.info(io.BytesIO(data))
    return info.frames / info.samplerate


def utterance_id(market: str, massive_id: str) -> str:
    return f"speech-massive/{market}/{massive_id}"


class SpeechMassiveAdapter(SourceAdapter):
    source = SOURCE
    speakers_in_git = False  # participant IDs stay local
    scope_key = "market"  # each market has its own speakers
    evaluation_only = True
    shared_speakers = True  # dev is carved out of this test split by request
    capped = False  # assistant requests: the request is the unit, so nothing is capped away
    mark_lists = True  # CC BY-NC-SA: committed lists carry the license and attribution
    _tables: list[dict[str, object]] = []  # noqa: RUF012  (replaced by load())

    def planned_downloads(self) -> list[tuple[Path, RemoteFile]]:
        """Every pinned file: the pins say which markets are used."""
        return [(self.source_dir / r.path, r) for r in self.config.sources.speech_massive.files]

    def download(self, http: Http) -> None:
        source = self.config.sources.speech_massive
        planned = self.planned_downloads()
        token = hf_token(source.repo_id, os.environ) if source.gated and planned else None
        for dest, remote in planned:
            url = hf_url(source.repo_id, source.revision, remote.path)
            urls = GatedHf(url, source.repo_id) if source.gated else Mirrors([url])
            download(dest, remote, urls, http=http, log=self.log, bearer=token)

    def load(self) -> list[Record]:
        planned = self.planned_downloads()
        requests = MassiveAgents(self.config, self.raw_dir, self.log)
        with_requests = set(self.config.sources.massive_agents.markets)
        splits: dict[str, dict[str, Split]] = {}
        texts: dict[str, dict[str, str]] = {}
        records = []
        for dest, remote in planned:
            market = market_of(remote.path)
            if market not in splits:
                known = market in with_requests
                splits[market] = requests.split_of(market) if known else {}
                texts[market] = requests.text_of(market) if known else {}
            parquet = pq.ParquetFile(dest)
            for batch in parquet.iter_batches(columns=[*META_COLUMNS, "audio"], batch_size=BATCH):
                for row in batch.to_pylist():
                    records.append(
                        self._record(row, market, remote.path, splits[market], texts[market])
                    )
        self._describe(records, {market: len(ids) for market, ids in splits.items()})
        return records

    def _record(
        self,
        row: dict[str, object],
        market: str,
        file: str,
        split_of: dict[str, Split],
        request_text: dict[str, str],
    ) -> Record:
        if row["locale"] != market:
            raise SpeechMassiveFormatError(f"{file}: a {row['locale']} row in {market}'s file")
        if row["partition"] != "test":
            raise SpeechMassiveFormatError(f"{file}: a {row['partition']} row in the test repo")
        audio = row["audio"]
        assert isinstance(audio, dict)
        massive_id = str(row["id"])
        utt_id = utterance_id(market, massive_id)
        return Record(
            id=utt_id,
            source=SOURCE,
            split=split_of.get(massive_id, "test"),
            speaker_id=str(row["speaker_id"]),
            duration_s=wav_duration(audio["bytes"]),
            ref_text=str(row["utt"]),
            audio_path=audio_path_for(utt_id),
            meta={
                "market": market,
                "massive_id": massive_id,
                "has_request": massive_id in split_of,
                "text_matches_request": request_text.get(massive_id) == str(row["utt"]),
                "scenario": str(row["scenario_str"]),
                "intent": str(row["intent_str"]),
                "is_validated": bool(row["is_validated"]),
                "is_transcript_reported": bool(row["is_transcript_reported"]),
                "speaker_sex": _text(row["speaker_sex"]),
                "speaker_age": _text(row["speaker_age"]),
                "speaker_country_of_birth": _text(row["speaker_country_of_birth"]),
                "speaker_country_of_residence": _text(row["speaker_country_of_residence"]),
                "speaker_first_language": _text(row["speaker_first_language"]),
                "file": file,
                "audio_name": str(audio["path"]),
            },
        )

    def _describe(self, records: Sequence[Record], n_requests: dict[str, int]) -> None:
        """Notes and tables for docs/DATA.md: what joins to the requests, the two flags, and
        who the speakers are."""
        by_market: dict[str, list[Record]] = defaultdict(list)
        for record in records:
            by_market[str(record.meta["market"])].append(record)
        flag_rows: list[list[object]] = []
        origin_rows: dict[str, list[list[object]]] = {key: [] for key, _ in ORIGINS}
        for market, members in sorted(by_market.items()):
            joined = [record for record in members if record.meta["has_request"]]
            covered = len({record.meta["massive_id"] for record in joined})
            differ = sum(1 for record in joined if not record.meta["text_matches_request"])
            self.notes.append(
                f"{market}: {len(members)} test recordings by"
                f" {len({record.speaker_id for record in members})} speakers; {len(joined)} are"
                f" of a tool-call request, covering {covered} of {n_requests.get(market, 0)}"
                f" requests, by {len({record.speaker_id for record in joined})} speakers; the"
                f" rest are in no slice. {differ} of the joined recordings have a text that"
                " differs from the request's"
            )
            for split in EVAL_SPLITS:
                part = [record for record in joined if record.split == split]
                unvalidated = [r for r in part if not r.meta["is_validated"]]
                reported = [r for r in part if r.meta["is_transcript_reported"]]
                headline = [r for r in part if r.meta["is_validated"]]
                flag_rows.append(
                    [
                        market,
                        split,
                        len(part),
                        len(unvalidated),
                        len(reported),
                        sum(1 for r in unvalidated if r.meta["is_transcript_reported"]),
                        len(headline),
                        sum(1 for r in headline if not r.meta["is_transcript_reported"]),
                    ]
                )
            headline = [record for record in joined if record.meta["is_validated"]]
            for key, _ in ORIGINS:
                origin_rows[key] += [[market, *row] for row in origin_counts(headline, key)]
        self._tables = [
            {
                "title": "Speech-MASSIVE: flagged recordings by market",
                "intro": (
                    'Recordings of tool-call requests. "Audio not validated" recordings are'
                    " left out of the reported slices and kept in a supplement slice;"
                    ' "transcript reported" recordings stay in.'
                ),
                "columns": [
                    "Market",
                    "Split",
                    "Recordings",
                    "Audio not validated",
                    "Transcript reported",
                    "Both",
                    "In the reported slice",
                    "Of those, transcript not reported",
                ],
                "rows": flag_rows,
            },
            *(
                {
                    "title": f"Speech-MASSIVE: speakers by {label}",
                    "intro": (
                        "Speakers and recordings in the reported slices (dev and test"
                        f" together), from the speaker metadata. A group with fewer than"
                        f' {SMALL_GROUP} speakers is pooled as "other".'
                    ),
                    "columns": [
                        "Market",
                        label.capitalize(),
                        "Speakers",
                        "Recordings",
                        "Test speakers",
                        "Test recordings",
                    ],
                    "rows": origin_rows[key],
                }
                for key, label in ORIGINS
            ),
        ]

    def report_tables(self) -> list[dict[str, object]]:
        return self._tables

    def select(self, spec: SliceSpec, records: Sequence[Record]) -> list[Record]:
        assert isinstance(spec, SpeechMassiveSlice)
        validated = spec.recordings == "validated"
        return [
            record
            for record in records
            if record.meta["market"] == spec.market
            and record.meta["has_request"]
            and record.meta["is_validated"] == validated
            and (spec.born is None or record.meta["speaker_country_of_birth"] == spec.born)
        ]

    def raw_audio(self, records: Sequence[Record]) -> Iterator[tuple[Record, RawAudio]]:
        wanted: dict[str, dict[str, Record]] = defaultdict(dict)
        for record in records:
            wanted[str(record.meta["file"])][str(record.meta["massive_id"])] = record
        for remote_path, by_id in sorted(wanted.items()):
            parquet = pq.ParquetFile(self.source_dir / remote_path)
            for batch in parquet.iter_batches(columns=["id", "audio"], batch_size=BATCH):
                for row in batch.to_pylist():
                    record = by_id.get(str(row["id"]))
                    if record is not None:
                        yield record, RawAudio(data=row["audio"]["bytes"])

    def provenance(self) -> dict[str, object]:
        source = self.config.sources.speech_massive
        markets = sorted({market_of(remote.path) for remote in source.files})
        return {"repo_id": source.repo_id, "revision": source.revision, "markets": markets}


def _text(value: object) -> str | None:
    return None if value is None else str(value)


# (the meta key, what the table calls it)
ORIGINS = (
    ("speaker_country_of_birth", "country of birth"),
    ("speaker_first_language", "first language"),
    ("speaker_country_of_residence", "country of residence"),
)


def origin_counts(records: Sequence[Record], key: str) -> list[list[object]]:
    """Rows of [group, speakers, recordings, test speakers, test recordings], largest first.

    A group with fewer than `SMALL_GROUP` speakers is not named: such groups are pooled into
    one "other" row. So no country or language is published for one or two people, though
    the "other" row itself can be that small.
    """
    speakers: dict[str, set[str]] = defaultdict(set)
    test_speakers: dict[str, set[str]] = defaultdict(set)
    count: Counter[str] = Counter()
    test_count: Counter[str] = Counter()
    for record in records:
        group = str(record.meta[key])
        speakers[group].add(str(record.speaker_id))
        count[group] += 1
        if record.split == "test":
            test_speakers[group].add(str(record.speaker_id))
            test_count[group] += 1
    large = sorted(
        (g for g in speakers if len(speakers[g]) >= SMALL_GROUP), key=lambda g: -count[g]
    )
    small = [g for g in speakers if len(speakers[g]) < SMALL_GROUP]
    rows: list[list[object]] = [
        [g, len(speakers[g]), count[g], len(test_speakers[g]), test_count[g]] for g in large
    ]
    if small:
        rows.append(
            [
                f"other ({len(small)})",
                len(set().union(*(speakers[g] for g in small))),
                sum(count[g] for g in small),
                len(set().union(*(test_speakers[g] for g in small))),
                sum(test_count[g] for g in small),
            ]
        )
    return rows
