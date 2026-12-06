"""FLEURS (`google/fleurs`): raw TSVs and audio archives, dev and test only.

- FLEURS is evaluation-only, so its train split is never downloaded.
- The TSVs have no header and seven tab-separated columns: id, file_name,
  raw_transcription, transcription, transcription_chars, num_samples, gender.
- Text can hold unescaped quotes, so lines are split on tabs, never parsed as CSV.
- `id` is the sentence ID, shared by every recording of a sentence. The file name is the
  utterance ID.
- FLEURS has no speaker IDs. `speaker_id` stays None, never a stand-in: the cap and the
  bootstrap use the sentence ID instead (docs/METRICS.md).
- References come from `raw_transcription`, not the pre-normalized `transcription`.
- Audio is 16 kHz float32 WAV inside `audio/<split>.tar.gz`, under `<split>/<file_name>`.
"""

import tarfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

from asr_eval.config import FleursSlice, RemoteFile, SliceSpec, fleurs_files
from asr_eval.data.audio import RawAudio
from asr_eval.data.download import Http, Mirrors, download, hf_url
from asr_eval.data.manifest import Record, Split, audio_path_for
from asr_eval.data.source import SourceAdapter

SAMPLE_RATE = 16_000
SPLITS: tuple[Split, ...] = ("dev", "test")
COLUMNS = 7


class FleursFormatError(ValueError):
    """A FLEURS TSV line doesn't have the expected shape."""


def parse_tsv(text: str, *, subset: str, split: Split) -> list[Record]:
    records = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) != COLUMNS:
            raise FleursFormatError(
                f"{subset}/{split}.tsv line {number}: {len(fields)} fields, expected {COLUMNS}"
            )
        sentence_id, file_name, raw_text, _, _, num_samples, gender = fields
        stem = file_name.removesuffix(".wav")
        utt_id = f"fleurs/{subset}/{stem}"
        records.append(
            Record(
                id=utt_id,
                source="fleurs",
                split=split,
                speaker_id=None,
                duration_s=int(num_samples) / SAMPLE_RATE,
                ref_text=raw_text,
                audio_path=audio_path_for(utt_id),
                meta={
                    "subset": subset,
                    "sentence_id": sentence_id,
                    "gender": gender.lower(),
                    "file_name": file_name,
                },
            )
        )
    return records


class FleursAdapter(SourceAdapter):
    source = "fleurs"
    evaluation_only = True
    has_speakers = False
    sentence_key = "sentence_id"

    def subsets(self) -> list[str]:
        return sorted({spec.subset for spec in self.config.slices_for("fleurs")})  # type: ignore[union-attr]

    def planned_downloads(self) -> list[tuple[Path, RemoteFile]]:
        source = self.config.sources.fleurs
        files = [source.file(path) for subset in self.subsets() for path in fleurs_files(subset)]
        return [(self.source_dir / remote.path, remote) for remote in files]

    def download(self, http: Http) -> None:
        source = self.config.sources.fleurs
        for dest, remote in self.planned_downloads():
            url = hf_url(source.repo_id, source.revision, remote.path)
            download(dest, remote, Mirrors([url]), http=http, log=self.log)

    def load(self) -> list[Record]:
        records = []
        for subset in self.subsets():
            for split in SPLITS:
                path = self.source_dir / "data" / subset / f"{split}.tsv"
                records += parse_tsv(path.read_text(encoding="utf-8"), subset=subset, split=split)
        assert all(r.split in SPLITS for r in records), "FLEURS is evaluation-only"
        self.notes.append(
            f"{len(records)} dev and test utterances in {len(self.subsets())} languages;"
            " no train split is used (evaluation-only)"
        )
        return records

    def select(self, spec: SliceSpec, records: Sequence[Record]) -> list[Record]:
        assert isinstance(spec, FleursSlice)
        return [record for record in records if record.meta["subset"] == spec.subset]

    def raw_audio(self, records: Sequence[Record]) -> Iterator[tuple[Record, RawAudio]]:
        """Stream each archive once, yielding the members that were asked for."""
        wanted: dict[tuple[str, str], dict[str, Record]] = defaultdict(dict)
        for record in records:
            key = (str(record.meta["subset"]), record.split)
            wanted[key][f"{record.split}/{record.meta['file_name']}"] = record
        for (subset, split), members in sorted(wanted.items()):
            archive = self.source_dir / "data" / subset / "audio" / f"{split}.tar.gz"
            found = 0
            with tarfile.open(archive, "r|gz") as tar:
                for member in tar:
                    record = members.get(member.name)
                    if record is None or not member.isfile():
                        continue
                    handle = tar.extractfile(member)
                    if handle is None:
                        continue
                    found += 1
                    yield record, RawAudio(data=handle.read())
            if found < len(members):
                self.log(f"fleurs: {len(members) - found} files missing from {archive.name}")

    def provenance(self) -> dict[str, object]:
        source = self.config.sources.fleurs
        return {"repo_id": source.repo_id, "revision": source.revision, "subsets": self.subsets()}
