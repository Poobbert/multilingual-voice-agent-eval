"""Common Voice, from Mozilla Data Collective (MDC): download, extraction and the adapter.

- **Download:** each locale is one tar.gz pinned in configs/slices.yaml. MDC hands out a
  short-lived presigned URL per download session. The download resumes, and the archive is
  checked against the pinned SHA-256.
- **Extraction:** only what the manifests need, never the whole archive. The archive itself
  is kept: v27 may go private once v28 ships.
  - `download` takes the TSVs. They sit after every clip in the archive, so this streams
    all of it once, and it leaves a marker so a rerun skips the pass.
  - The build extracts only the clips its dev/test selections use, as `raw_audio` asks for
    them, then stops reading the archive.
  - Clips are written atomically, so one that exists is complete.
  - Both steps check disk space first (`asr_eval.diskspace`).
- **Splits:** the official train/dev/test splits. Common Voice's split tool assigns whole
  speakers (client_ids), and the build asserts that.
- **TSVs:** fields are never quoted, and a sentence can start with `"`, so the TSVs are
  read with QUOTE_NONE.
- **Accents:** a clip's `accents` field holds its speaker's self-reported labels, joined by
  `|`. configs/cv_accents.yaml maps every label to a bucket: Common Voice's own predefined
  labels in clear, and every label a contributor typed by its SHA-256, so that no text a
  contributor typed is in the repo. A label that is not predefined is hashed before lookup.
- **client_ids are pseudonymous personal data under the MDC terms.** They stay in the local
  full manifests, and the committed lists leave the speaker column blank.
"""

import csv
import os
import tarfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

from asr_eval.config import (
    MULTIPLE,
    OTHER,
    UNLABELED,
    AccentMap,
    CommonVoiceSlice,
    CvDataset,
    LabelBuckets,
    RemoteFile,
    SlicesConfig,
    SliceSpec,
    accent_label_digest,
)
from asr_eval.data.audio import RawAudio
from asr_eval.data.download import (
    Http,
    Log,
    MdcTicket,
    MdcUrls,
    check_ticket,
    download,
    is_verified,
    mdc_ticket,
)
from asr_eval.data.manifest import SPLITS, Record, Split, audio_path_for
from asr_eval.data.source import SourceAdapter
from asr_eval.diskspace import DEFAULT_GUARD, GB, SpaceGuard

SOURCE = "common_voice"
SPLIT_TSVS = ("train.tsv", "dev.tsv", "test.tsv")
EXTRA_FILES = ("clip_durations.tsv", "README.md")
TSV_SPACE_BYTES = 1 * GB  # a generous bound on what the TSV pass writes
CLIP_SPACE_MARGIN = 1.5  # extracted clips may run above the archive's average clip size


class CommonVoiceError(ValueError):
    """The Common Voice data doesn't match what the adapter or cv_accents.yaml expects."""


# --- Accent buckets (pure) --------------------------------------------------------------


def split_labels(accents: str, separator: str = "|") -> list[str]:
    return [label.strip() for label in accents.split(separator) if label.strip()]


def accent_bucket(accents: str, label_buckets: Mapping[str, str], separator: str = "|") -> str:
    """A clip's bucket: the regional buckets of its labels, ignoring `other`.

    No label: unlabeled. Only `other` labels: other. One region: that bucket. Two or more
    regions: multiple. A label missing from `label_buckets` raises KeyError.
    """
    labels = split_labels(accents, separator)
    if not labels:
        return UNLABELED
    regional = {label_buckets[label] for label in labels} - {OTHER}
    if not regional:
        return OTHER
    return regional.pop() if len(regional) == 1 else MULTIPLE


def read_tsv(path: Path) -> list[dict[str, str]]:
    """A Common Voice TSV: tab-separated, a header row, fields never quoted."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def label_inventory(
    rows_by_split: Mapping[Split, Sequence[Mapping[str, str]]], separator: str = "|"
) -> dict[str, dict[Split, tuple[int, int]]]:
    """Every accent label: (clips, speakers) per split, for drafting cv_accents.yaml."""
    clips: dict[str, Counter[Split]] = defaultdict(Counter)
    speakers: dict[str, dict[Split, set[str]]] = defaultdict(lambda: defaultdict(set))
    for split, rows in rows_by_split.items():
        for row in rows:
            for label in split_labels(row.get("accents") or "", separator):
                clips[label][split] += 1
                speakers[label][split].add(row["client_id"])
    return {
        label: {split: (clips[label][split], len(speakers[label][split])) for split in SPLITS}
        for label in sorted(clips, key=lambda lab: -sum(clips[lab].values()))
    }


# --- Downloads and extraction -----------------------------------------------------------


def source_dir(raw_dir: Path) -> Path:
    return raw_dir / SOURCE


def archive_path(raw_dir: Path, dataset: CvDataset) -> Path:
    return source_dir(raw_dir) / dataset.file.path


def planned_downloads(
    config: SlicesConfig, raw_dir: Path, locales: Sequence[str] | None = None
) -> list[tuple[Path, CvDataset]]:
    datasets = config.sources.common_voice.datasets
    chosen = list(locales) if locales else list(datasets)
    unknown = [locale for locale in chosen if locale not in datasets]
    if unknown:
        raise ValueError(f"no Common Voice dataset configured for {unknown}")
    return [(archive_path(raw_dir, datasets[locale]), datasets[locale]) for locale in chosen]


def download_archives(
    config: SlicesConfig,
    raw_dir: Path,
    *,
    api_key: str,
    http: Http,
    log: Log,
    locales: Sequence[str] | None = None,
) -> None:
    """Download and verify each locale's archive, one after another."""
    api_url = config.sources.common_voice.api_url
    for dest, dataset in planned_downloads(config, raw_dir, locales):
        if is_verified(dest, dataset.file):
            log(f"{dest.name}: already downloaded and verified")
            continue

        def renew(dataset: CvDataset = dataset) -> MdcTicket:
            ticket = mdc_ticket(api_url, dataset.mdc_id, api_key, http=http, log=log)
            check_ticket(ticket, dataset.file)
            return ticket

        log(f"{dest.name}: asking MDC for a download URL ({dataset.file.size / 1e9:.2f} GB)")
        download(dest, dataset.file, MdcUrls(renew(), renew), http=http, log=log)


class _CountingReader:
    """Counts the compressed bytes tarfile reads, for progress lines."""

    def __init__(self, handle: BinaryIO) -> None:
        self.handle = handle
        self.count = 0

    def read(self, size: int = -1) -> bytes:
        data = self.handle.read(size)
        self.count += len(data)
        return data


def _stream_members(
    archive: Path, log: Log, label: str, every_s: float = 60.0
) -> Iterator[tuple[tarfile.TarFile, tarfile.TarInfo]]:
    total = archive.stat().st_size
    started = last = time.monotonic()
    with archive.open("rb") as raw:
        reader = _CountingReader(raw)
        with tarfile.open(fileobj=reader, mode="r|gz") as tar:  # type: ignore[call-overload]
            for member in tar:
                now = time.monotonic()
                if now - last >= every_s:
                    last = now
                    rate = reader.count / (now - started)
                    left = (total - reader.count) / rate / 60 if rate else 0
                    log(
                        f"{label}: read {reader.count / 1e9:.1f} of {total / 1e9:.1f} GB"
                        f" ({rate / 1e6:.0f} MB/s, about {left:.0f} min left)"
                    )
                yield tar, member


# --- The adapter ------------------------------------------------------------------------


class CommonVoiceAdapter(SourceAdapter):
    source = SOURCE
    speakers_in_git = False  # client_ids stay local (MDC terms)
    scope_key = "cv_locale"  # each locale has its own official splits

    def __init__(
        self,
        config: SlicesConfig,
        raw_dir: Path,
        log: Log,
        *,
        accent_map: AccentMap,
        locales: Sequence[str] | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(config, raw_dir, log)
        self.accent_map = accent_map
        self._locales = list(locales) if locales else None
        self._api_key = api_key
        self.guard: SpaceGuard = DEFAULT_GUARD

    @property
    def release(self) -> str:
        return self.config.sources.common_voice.release

    def locales(self) -> list[str]:
        """Locales with a configured slice (or the ones asked for), in config order."""
        if self._locales:
            return self._locales
        used = {spec.cv_locale for spec in self.config.slices_for(SOURCE)}  # type: ignore[union-attr]
        return [loc for loc in self.config.sources.common_voice.datasets if loc in used]

    def locale_dir(self, locale: str) -> Path:
        """Where a locale's TSVs and clips are extracted (mirrors the archive's layout)."""
        return self.source_dir / "extracted" / self.release / locale

    def planned_downloads(self) -> list[tuple[Path, RemoteFile]]:
        return [
            (dest, dataset.file)
            for dest, dataset in planned_downloads(self.config, self.raw_dir, self.locales())
        ]

    def download(self, http: Http) -> None:
        """Per locale, one at a time: download and verify the archive, then take its TSVs."""
        api_key = self._api_key if self._api_key is not None else os.environ.get("MDC_API_KEY", "")
        for locale in self.locales():
            download_archives(
                self.config,
                self.raw_dir,
                api_key=api_key,
                http=http,
                log=self.log,
                locales=[locale],
            )
            self.extract_tsvs(locale)

    def _marker(self, locale: str, name: str) -> Path:
        return self.locale_dir(locale) / f".{name}"

    def _archive(self, locale: str) -> tuple[Path, CvDataset]:
        dataset = self.config.sources.common_voice.datasets[locale]
        archive = archive_path(self.raw_dir, dataset)
        if not is_verified(archive, dataset.file):
            raise CommonVoiceError(f"{archive.name} isn't downloaded and verified yet")
        return archive, dataset

    def extract_tsvs(self, locale: str) -> None:
        """The split TSVs, clip durations and the datasheet (one pass over the archive)."""
        archive, dataset = self._archive(locale)
        marker = self._marker(locale, "tsvs_extracted")
        if marker.is_file() and marker.read_text().strip() == dataset.file.digest:
            return
        self.log(self.guard.require(TSV_SPACE_BYTES, self.source_dir, f"{locale} TSVs"))
        prefix = f"{self.release}/{locale}/"
        wanted = {prefix + name for name in (*SPLIT_TSVS, *EXTRA_FILES)}
        found = set()
        self.log(f"{locale}: extracting the TSVs from {archive.name} (one full pass)")
        for tar, member in _stream_members(archive, self.log, f"{locale} TSVs"):
            if member.name in wanted and member.isfile():
                tar.extract(member, path=self.source_dir / "extracted", filter="data")
                found.add(member.name)
        missing = sorted(wanted - found - {prefix + "README.md"})
        if missing:
            raise CommonVoiceError(f"{archive.name} has no {missing}")
        marker.write_text(dataset.file.digest + "\n")
        self.log(f"{locale}: TSVs extracted")

    def clip_path(self, locale: str, clip: str) -> Path:
        return self.locale_dir(locale) / "clips" / clip

    def extract_clips(self, locale: str, clips: Iterable[str]) -> int:
        """Extract the given clips (skipping complete ones); return how many were written.

        The archive is read only up to the last clip asked for.
        """
        wanted = {clip for clip in clips if not self.clip_path(locale, clip).is_file()}
        if not wanted:
            return 0
        archive, dataset = self._archive(locale)
        n_clips = sum(1 for _ in read_tsv(self.locale_dir(locale) / "clip_durations.tsv"))
        average = dataset.file.size / max(n_clips, 1)
        need = int(len(wanted) * average * CLIP_SPACE_MARGIN)
        self.log(self.guard.require(need, self.source_dir, f"{locale}: {len(wanted)} clips"))
        prefix = f"{self.release}/{locale}/clips/"
        left = set(wanted)
        self.log(f"{locale}: extracting {len(wanted)} clips from {archive.name}")
        for tar, member in _stream_members(archive, self.log, f"{locale} clips"):
            name = member.name.removeprefix(prefix)
            if name not in left or not member.isfile():
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            dest = self.clip_path(locale, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(handle.read())
            os.replace(tmp, dest)
            left.discard(name)
            if not left:
                break
        if left:
            raise CommonVoiceError(
                f"{archive.name}: {len(left)} clips aren't in the archive, e.g. {sorted(left)[:3]}"
            )
        self.log(f"{locale}: extracted {len(wanted)} clips")
        return len(wanted)

    def rows(self, locale: str) -> dict[Split, list[dict[str, str]]]:
        return {split: read_tsv(self.locale_dir(locale) / f"{split}.tsv") for split in SPLITS}

    def _bucketed(self, locale: str) -> bool:
        return any(
            spec.cv_locale == locale and spec.bucket is not None  # type: ignore[union-attr]
            for spec in self.config.slices_for(SOURCE)
        )

    def load(self) -> list[Record]:
        records: list[Record] = []
        for locale in self.locales():
            records += self._load_locale(locale)
        return records

    def _load_locale(self, locale: str) -> list[Record]:
        rows = self.rows(locale)
        durations = {
            row["clip"]: int(row["duration[ms]"]) / 1000
            for row in read_tsv(self.locale_dir(locale) / "clip_durations.tsv")
        }
        bucketed = self._bucketed(locale)
        label_buckets = self.label_buckets(locale) if bucketed else {}
        if bucketed:
            self._check_labels(locale, rows)
        records = []
        for split, items in rows.items():
            for row in items:
                path = row["path"]
                if path not in durations:
                    raise CommonVoiceError(f"{locale}: no duration for {path}")
                accents = row.get("accents") or ""
                utt_id = f"{SOURCE}/{locale}/{path.removesuffix('.mp3')}"
                records.append(
                    Record(
                        id=utt_id,
                        source=SOURCE,
                        split=split,
                        speaker_id=row["client_id"],
                        duration_s=durations[path],
                        ref_text=row["sentence"],
                        audio_path=audio_path_for(utt_id),
                        meta={
                            "cv_locale": locale,
                            "accents_raw": accents,
                            "bucket": (
                                accent_bucket(accents, label_buckets, self.accent_map.separator)
                                if bucketed
                                else None
                            ),
                            "gender": row.get("gender") or None,
                            "sentence_id": row.get("sentence_id") or None,
                            "clip": path,
                        },
                    )
                )
        self._describe(locale, records, bucketed)
        return records

    def label_buckets(self, locale: str) -> LabelBuckets:
        """The locale's accent label -> bucket map; it must exist for the same release."""
        if self.accent_map.release != self.release:
            raise CommonVoiceError(
                f"cv_accents.yaml is for {self.accent_map.release}, not {self.release}"
            )
        if locale not in self.accent_map.locales:
            raise CommonVoiceError(f"cv_accents.yaml has no accent buckets for {locale}")
        return self.accent_map.locales[locale].label_buckets()

    def _check_labels(self, locale: str, rows: Mapping[Split, Sequence[Mapping[str, str]]]) -> None:
        known = self.label_buckets(locale)
        inventory = label_inventory(rows, self.accent_map.separator)
        unmapped = {label: counts for label, counts in inventory.items() if label not in known}
        if unmapped:
            # The text is shown here, on the machine that holds the data, and goes no
            # further: a label is added to the map by the digest printed beside it.
            lines = [
                f"  {label!r} (sha256 {accent_label_digest(label)}): "
                + ", ".join(f"{split} {c} clips/{s} speakers" for split, (c, s) in counts.items())
                for label, counts in unmapped.items()
            ]
            raise CommonVoiceError(
                f"{locale}: {len(unmapped)} accent labels aren't in configs/cv_accents.yaml."
                " Add each to a bucket's `typed` list by its sha256, never by its text:\n"
                + "\n".join(lines)
            )

    def _describe(self, locale: str, records: Sequence[Record], bucketed: bool) -> None:
        by_split = Counter(r.split for r in records)
        self.notes.append(
            f"{locale}: "
            + ", ".join(f"{s} {by_split[s]} clips" for s in SPLITS)
            + " (official splits)"
        )
        if not bucketed:
            return
        for split in ("test", "dev", "train"):
            clips: Counter[str] = Counter()
            speakers: dict[str, set[str]] = defaultdict(set)
            for record in records:
                if record.split == split:
                    clips[str(record.meta["bucket"])] += 1
                    speakers[str(record.meta["bucket"])].add(str(record.speaker_id))
            listing = ", ".join(
                f"{bucket} {n} ({len(speakers[bucket])} speakers)"
                for bucket, n in clips.most_common()
            )
            self.notes.append(f"{locale} {split} clips by accent bucket: {listing}")

    def wants(self, spec: SliceSpec) -> bool:
        return isinstance(spec, CommonVoiceSlice) and spec.cv_locale in self.locales()

    def select(self, spec: SliceSpec, records: Sequence[Record]) -> list[Record]:
        assert isinstance(spec, CommonVoiceSlice)
        return [
            r
            for r in records
            if r.meta["cv_locale"] == spec.cv_locale
            and (spec.bucket is None or r.meta["bucket"] == spec.bucket)
        ]

    def raw_audio(self, records: Sequence[Record]) -> Iterator[tuple[Record, RawAudio]]:
        """Extract the clips these records need (only those), then hand ffmpeg their files."""
        by_locale: dict[str, list[Record]] = defaultdict(list)
        for record in records:
            by_locale[str(record.meta["cv_locale"])].append(record)
        for locale, group in by_locale.items():
            self.extract_clips(locale, (str(r.meta["clip"]) for r in group))
            for record in group:
                yield record, RawAudio(path=self.clip_path(locale, str(record.meta["clip"])))

    def provenance(self) -> dict[str, object]:
        source = self.config.sources.common_voice
        return {
            "release": source.release,
            "datasets": {
                locale: {
                    "mdc_id": source.datasets[locale].mdc_id,
                    "digest": source.datasets[locale].file.digest,
                }
                for locale in self.locales()
            },
            "accent_map": {
                "release": self.accent_map.release,
                "locales": sorted(self.accent_map.locales),
            },
        }


def format_inventory(
    inventory: Mapping[str, Mapping[Split, tuple[int, int]]], buckets: Mapping[str, str]
) -> Iterable[str]:
    """Rows for `asr-eval data accents`: label, its bucket, clips and speakers per split,
    and the label's SHA-256, which is how a typed label is listed in cv_accents.yaml. The
    labels are printed on the machine that holds the data and are never written to the repo."""
    yield (
        "bucket\ttest clips\ttest spk\tdev clips\tdev spk\ttrain clips\ttrain spk\tlabel\tsha256"
    )
    for label, counts in inventory.items():
        cells = [f"{counts[s][0]}\t{counts[s][1]}" for s in ("test", "dev", "train")]
        row = f"{buckets.get(label, 'UNMAPPED')}\t" + "\t".join(cells)
        yield f"{row}\t{label}\t{accent_label_digest(label)}"
