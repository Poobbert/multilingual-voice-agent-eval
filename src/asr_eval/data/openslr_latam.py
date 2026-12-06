"""OpenSLR 61 and 71–75: Google's crowdsourced Latin American Spanish (CC BY-SA 4.0).

- **Files:** per country, per-gender zips of `<file_id>.wav` (48 kHz, 16-bit, mono, flat
  layout) and `line_index_<gender>.tsv`, which holds `file_id<TAB>transcript` lines with
  no header.
- **Speaker:** the file ID minus its last field, so `arf_05679_01463815283` is speaker
  `arf_05679`. The 5-digit number alone repeats across prefixes, so the prefix stays.
- **Splits:** there are none officially. Each country gets a seeded, gender-stratified
  speaker split (`test_speakers`, `dev_speakers`, the rest train). A country with too few
  speakers for that (Puerto Rico) goes entirely to train, so its slice is insufficient.
- **Excluded speakers:** `exclude_speakers` (SLR61's weather-message readers, whose rows
  duplicate a separate corpus) are dropped before the split.
- **Durations** come from the zip's directory: uncompressed size minus the 44-byte header,
  over 96,000 bytes per second. `load` checks one header per zip, and the build checks
  every decoded length.
"""

import re
import struct
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

from asr_eval.config import OpenSlrCorpus, OpenSlrSlice, RemoteFile, SlicesConfig, SliceSpec
from asr_eval.data.audio import RawAudio
from asr_eval.data.download import Http, Log, Mirrors, download, download_parallel
from asr_eval.data.manifest import Record, audio_path_for
from asr_eval.data.source import SourceAdapter
from asr_eval.data.splits import split_speakers

FILE_ID = re.compile(r"^(?P<country>[a-z]{2})(?P<gender>[fm])_\d{5}_\d{11}$")
SAMPLE_RATE = 48_000
BYTES_PER_SECOND = SAMPLE_RATE * 2  # 16-bit mono
WAV_HEADER = 44
GENDERS = {"f": "female", "m": "male"}


class OpenSlrFormatError(ValueError):
    """An OpenSLR file doesn't look the way this adapter expects."""


def speaker_of(file_id: str) -> str:
    if not FILE_ID.match(file_id):
        raise OpenSlrFormatError(f"unexpected OpenSLR file ID {file_id!r}")
    return file_id.rsplit("_", 1)[0]


def parse_line_index(text: str, *, name: str) -> list[tuple[str, str]]:
    """`file_id<TAB>transcript` lines. The transcript is kept as written (raw reference)."""
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        file_id, sep, transcript = line.partition("\t")
        if not sep:
            raise OpenSlrFormatError(f"{name} line {number}: no tab")
        rows.append((file_id.strip(), transcript))
    return rows


def wav_format(header: bytes) -> tuple[int, int, int]:
    """(sample rate, channels, bits) from a RIFF/WAVE header."""
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE" or header[12:16] != b"fmt ":
        raise OpenSlrFormatError("not a canonical WAV header")
    _, channels, rate, _, _, bits = struct.unpack("<HHIIHH", header[20:36])
    return rate, channels, bits


class OpenSlrAdapter(SourceAdapter):
    source = "openslr"

    def __init__(self, config: SlicesConfig, raw_dir: Path, log: Log) -> None:
        super().__init__(config, raw_dir, log)
        # country -> (speaker -> split, speaker -> gender), for split_tables()
        self._assignments: dict[str, tuple[dict[str, str], dict[str, str]]] = {}

    def countries(self) -> list[str]:
        specs = self.config.slices_for("openslr")
        return sorted({spec.country for spec in specs})  # type: ignore[union-attr]

    def corpus(self, country: str) -> OpenSlrCorpus:
        return self.config.sources.openslr.corpora[country]

    def corpus_dir(self, country: str) -> Path:
        return self.source_dir / str(self.corpus(country).resource)

    def planned_downloads(self) -> list[tuple[Path, RemoteFile]]:
        return [
            (self.corpus_dir(country) / remote.path, remote)
            for country in self.countries()
            for remote in self.corpus(country).files
        ]

    def download(self, http: Http) -> None:
        """The mirrors throttle each connection, so zips come as parallel byte ranges."""
        mirrors = self.config.sources.openslr.mirrors
        for country in self.countries():
            resource = self.corpus(country).resource
            bases = [f"{mirror}/{resource}" for mirror in mirrors]
            for remote in self.corpus(country).files:
                dest = self.corpus_dir(country) / remote.path
                if remote.path.endswith(".zip"):
                    download_parallel(dest, remote, bases, http=http, log=self.log)
                else:
                    urls = Mirrors([f"{base}/{remote.path}" for base in bases])
                    download(dest, remote, urls, http=http, log=self.log)

    def _gender_files(self, country: str) -> list[tuple[str, Path, Path]]:
        """(gender, zip, line index) for each gender the corpus has."""
        out = []
        for remote in self.corpus(country).files:
            match = re.fullmatch(r"es_[a-z]{2}_(female|male)\.zip", remote.path)
            if match:
                gender = match.group(1)
                folder = self.corpus_dir(country)
                out.append((gender, folder / remote.path, folder / f"line_index_{gender}.tsv"))
        return out

    def load(self) -> list[Record]:
        records: list[Record] = []
        for country in self.countries():
            records += self._load_country(country)
        return records

    def _load_country(self, country: str) -> list[Record]:
        settings = self.config.sources.openslr
        rows: list[tuple[str, str, str, float]] = []  # file id, text, zip name, duration
        for gender, zip_path, index_path in self._gender_files(country):
            index = parse_line_index(index_path.read_text(encoding="utf-8"), name=index_path.name)
            with zipfile.ZipFile(zip_path) as archive:
                infos = {info.filename: info for info in archive.infolist()}
                first = next((name for name in infos if name.endswith(".wav")), None)
                if first is None:
                    raise OpenSlrFormatError(f"{zip_path.name}: no WAV files")
                rate, channels, bits = wav_format(archive.read(first)[:WAV_HEADER])
                if (rate, channels, bits) != (SAMPLE_RATE, 1, 16):
                    raise OpenSlrFormatError(
                        f"{zip_path.name}: {rate} Hz, {channels} channels, {bits} bits;"
                        " expected 48 kHz 16-bit mono"
                    )
            for file_id, text in index:
                match = FILE_ID.match(file_id)
                if match is None or match["country"] != country:
                    raise OpenSlrFormatError(f"{index_path.name}: unexpected file ID {file_id!r}")
                if GENDERS[match["gender"]] != gender:
                    raise OpenSlrFormatError(f"{index_path.name}: {file_id} isn't {gender}")
                info = infos.get(f"{file_id}.wav")
                if info is None:
                    raise OpenSlrFormatError(f"{zip_path.name}: no audio for {file_id}")
                duration = (info.file_size - WAV_HEADER) / BYTES_PER_SECOND
                rows.append((file_id, text, zip_path.name, duration))

        excluded = {fid for fid, *_ in rows if speaker_of(fid) in settings.exclude_speakers}
        if excluded:
            dropped = sorted({speaker_of(fid) for fid in excluded})
            self.notes.append(
                f"{country}: dropped {len(excluded)} utterances of {len(dropped)} excluded"
                f" speakers ({', '.join(dropped)}): see exclude_speakers in configs/slices.yaml"
            )
            rows = [row for row in rows if row[0] not in excluded]

        speakers = {speaker_of(fid): GENDERS[speaker_of(fid)[2]] for fid, *_ in rows}
        seats = settings.test_speakers + settings.dev_speakers
        if len(speakers) > seats:
            assignment = split_speakers(
                speakers,
                n_test=settings.test_speakers,
                n_dev=settings.dev_speakers,
                seed=self.config.seed,
                namespace=f"openslr/{country}",
            )
        else:
            assignment = dict.fromkeys(speakers, "train")
            self.notes.append(
                f"{country}: {len(speakers)} speakers can't fill {settings.test_speakers} test"
                f" and {settings.dev_speakers} dev seats plus train, so all go to train"
            )
        by_split = Counter(assignment.values())
        genders = Counter(speakers.values())
        self.notes.append(
            f"{country}: {len(speakers)} speakers ({genders['female']} female,"
            f" {genders['male']} male): {by_split['test']} test, {by_split['dev']} dev,"
            f" {by_split['train']} train"
        )
        self._assignments[country] = (assignment, speakers)
        return [
            Record(
                id=f"openslr/{fid}",
                source="openslr",
                split=assignment[speaker_of(fid)],
                speaker_id=speaker_of(fid),
                duration_s=duration,
                ref_text=text,
                audio_path=audio_path_for(f"openslr/{fid}"),
                meta={"country": country, "gender": speakers[speaker_of(fid)], "zip": zip_name},
            )
            for fid, text, zip_name, duration in rows
        ]

    def select(self, spec: SliceSpec, records: Sequence[Record]) -> list[Record]:
        assert isinstance(spec, OpenSlrSlice)
        return [record for record in records if record.meta["country"] == spec.country]

    def raw_audio(self, records: Sequence[Record]) -> Iterator[tuple[Record, RawAudio]]:
        by_zip: dict[tuple[str, str], list[Record]] = defaultdict(list)
        for record in records:
            by_zip[(str(record.meta["country"]), str(record.meta["zip"]))].append(record)
        for (country, zip_name), group in sorted(by_zip.items()):
            with zipfile.ZipFile(self.corpus_dir(country) / zip_name) as archive:
                for record in sorted(group, key=lambda r: r.id):
                    native = record.id.removeprefix("openslr/")
                    yield record, RawAudio(data=archive.read(f"{native}.wav"))

    def split_tables(self) -> dict[str, str]:
        """manifests/splits/openslr_speakers.tsv: every speaker's split (committed)."""
        lines = ["speaker\tcountry\tgender\tsplit"]
        for country in sorted(self._assignments):
            assignment, genders = self._assignments[country]
            for speaker in sorted(assignment):
                lines.append(f"{speaker}\t{country}\t{genders[speaker]}\t{assignment[speaker]}")
        return {"openslr_speakers.tsv": "\n".join(lines) + "\n"}

    def provenance(self) -> dict[str, object]:
        settings = self.config.sources.openslr
        return {
            "resources": {c: self.corpus(c).resource for c in self.countries()},
            "test_speakers": settings.test_speakers,
            "dev_speakers": settings.dev_speakers,
            "exclude_speakers": sorted(settings.exclude_speakers),
        }
