"""SLURP: real English recordings of the requests MASSIVE's en-US text was built from.

- **Why:** the English control market has no other real assistant-style speech. SLURP's
  `slurp_id` is MASSIVE's utterance ID, and MASSIVE's test split is SLURP's.
- **Files:** `dataset/slurp/test.jsonl` (one line per sentence, with its recordings) and
  `metadata.json` (who recorded each file), from the GitHub repo at a pinned commit; and
  `slurp_real.tar.gz` from Zenodo, which holds every real recording as FLAC.
- **Headset only:** each prompt was recorded on a close-talk headset (`-headset` in the
  file name) and on distant microphones. Only the headset recordings are used.
- **Status:** each recording has a `status`, in test.jsonl and again in metadata.json. Only
  recordings marked `correct` in both are used; any other would be counted and left out.
- **The speaker code is public:** `usrid` is in `metadata.json` in SLURP's own GitHub
  repository, so a list split by native and non-native speakers says nothing that SLURP
  doesn't publish. Those two lists are committed.
- **Speakers:** `usrid` is `<gender><language>-<number>`: F, M or UNK, then E for a native
  English speaker or O for a native speaker of another language. `UNK-…` gives neither, so
  those recordings are in no slice. Nothing says where a speaker is from, and the text uses
  British spellings, so these slices are `en/slurp/...`, not en-US.
- **Reference text:** SLURP's own `sentence`, which is what the speaker was shown. MASSIVE
  respells some of it ("p. m." for "pm", "color" for "colour"); `text_matches_request`
  records whether the two are identical.
- **Evaluation only:** the audio is CC BY-NC, and it is a test instrument.
  Speaker codes stay out of git, as for Speech-MASSIVE.
- **Dev and test** both come from SLURP's test split: a request in the dev subset
  puts its recordings in dev. So dev and test share speakers, which is logged.
"""

import json
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

from asr_eval.config import RemoteFile, SliceSpec, SlurpSlice
from asr_eval.data.audio import RawAudio, probe
from asr_eval.data.download import Http, Mirrors, download, download_parallel, is_verified
from asr_eval.data.manifest import Record, audio_path_for
from asr_eval.data.massive_agents import MassiveAgents
from asr_eval.data.source import SourceAdapter
from asr_eval.diskspace import DEFAULT_GUARD, SpaceGuard

SOURCE = "slurp"
HEADSET = "-headset.flac"
CORRECT = "correct"  # the only recording status that counts
USRID = re.compile(r"^(?P<gender>F|M|UNK)(?P<language>[EO]?)-\d+$")
KINDS = {"E": "native", "O": "nonnative", "": "unknown"}
GENDERS = {"F": "female", "M": "male", "UNK": "unknown"}
EXTRACT_MARGIN_BYTES = 1 << 30  # room for the headset test recordings, generously


class SlurpFormatError(ValueError):
    """SLURP's data doesn't have the structure this adapter relies on."""


def speaker_kind(usrid: str) -> tuple[str, str]:
    """(native | nonnative | unknown, female | male | unknown) from a speaker code."""
    match = USRID.match(usrid)
    if match is None:
        raise SlurpFormatError(f"unexpected SLURP speaker code {usrid!r}")
    return KINDS[match["language"]], GENDERS[match["gender"]]


def github_url(repo: str, revision: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"


class SlurpAdapter(SourceAdapter):
    source = SOURCE
    speakers_in_git = False
    evaluation_only = True
    shared_speakers = True
    capped = False  # assistant requests: the request is the unit, so nothing is capped away
    mark_lists = True  # the audio is CC BY-NC: committed lists carry license and attribution
    guard: SpaceGuard = DEFAULT_GUARD
    not_correct: int = 0  # headset test recordings left out for their status

    @property
    def audio_dir(self) -> Path:
        return self.source_dir / "audio"

    @property
    def archive(self) -> Path:
        return self.source_dir / self.config.sources.slurp.audio.path

    def _text_file(self, name: str) -> Path:
        return self.source_dir / self.config.sources.slurp.file(name).path

    def planned_downloads(self) -> list[tuple[Path, RemoteFile]]:
        source = self.config.sources.slurp
        return [
            *((self.source_dir / remote.path, remote) for remote in source.files),
            (self.archive, source.audio),
        ]

    def download(self, http: Http) -> None:
        source = self.config.sources.slurp
        for remote in source.files:
            url = github_url(source.repo, source.revision, remote.path)
            download(self.source_dir / remote.path, remote, Mirrors([url]), http=http, log=self.log)
        download_parallel(
            self.archive,
            source.audio,
            [source.audio_base],
            http=http,
            log=self.log,
            workers=source.audio_connections,
        )
        self.extract_audio()

    def headset_files(self) -> dict[str, str]:
        """Every headset recording of the test split that is marked correct: file name ->
        SLURP ID. `not_correct` counts the ones left out."""
        files = {}
        self.not_correct = 0
        with self._text_file("test.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                for recording in row["recordings"]:
                    if not recording["file"].endswith(HEADSET):
                        continue
                    if recording.get("status") != CORRECT:
                        self.not_correct += 1
                        continue
                    files[recording["file"]] = str(row["slurp_id"])
        return files

    def extract_audio(self) -> int:
        """Take the headset test recordings out of the archive; return how many were written."""
        source = self.config.sources.slurp
        if not is_verified(self.archive, source.audio):
            raise SlurpFormatError(f"{self.archive.name} isn't downloaded and verified yet")
        wanted = {name for name in self.headset_files() if not (self.audio_dir / name).is_file()}
        if not wanted:
            return 0
        self.log(self.guard.require(EXTRACT_MARGIN_BYTES, self.source_dir, "SLURP recordings"))
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.log(f"slurp: extracting {len(wanted)} headset test recordings (one full pass)")
        written = 0
        with tarfile.open(self.archive, "r|gz") as tar:
            for member in tar:
                name = member.name.rsplit("/", 1)[-1]
                if name not in wanted or not member.isfile():
                    continue
                handle = tar.extractfile(member)
                if handle is None:
                    continue
                dest = self.audio_dir / name
                temp = dest.with_name(dest.name + ".tmp")
                temp.write_bytes(handle.read())
                temp.replace(dest)
                written += 1
        missing = len(wanted) - written
        if missing:
            raise SlurpFormatError(f"{self.archive.name} lacks {missing} of the recordings listed")
        self.log(f"slurp: {written} recordings extracted")
        return written

    def load(self) -> list[Record]:
        source = self.config.sources.slurp
        metadata = json.loads(self._text_file("metadata.json").read_text(encoding="utf-8"))
        requests = MassiveAgents(self.config, self.raw_dir, self.log)
        split_of = requests.split_of(source.market)
        request_text = requests.text_of(source.market)
        sentences = {}
        with self._text_file("test.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    sentences[str(row["slurp_id"])] = str(row["sentence"])
        records = []
        files = self.headset_files()
        not_correct = self.not_correct
        for name, slurp_id in sorted(files.items()):
            details = metadata[slurp_id]["recordings"][name]
            if details.get("status") != CORRECT:
                not_correct += 1
                continue
            usrid = details["usrid"]
            kind, gender = speaker_kind(usrid)
            utt_id = f"slurp/{name.removesuffix('.flac')}"
            path = self.audio_dir / name
            if not path.is_file():
                raise SlurpFormatError(f"{name} isn't extracted: run asr-eval data download slurp")
            records.append(
                Record(
                    id=utt_id,
                    source=SOURCE,
                    split=split_of.get(slurp_id, "test"),
                    speaker_id=usrid,
                    duration_s=probe(path).duration_s,
                    ref_text=sentences[slurp_id],
                    audio_path=audio_path_for(utt_id),
                    meta={
                        "market": source.market,
                        "massive_id": slurp_id,
                        "has_request": slurp_id in split_of,
                        "text_matches_request": request_text.get(slurp_id) == sentences[slurp_id],
                        "speaker_kind": kind,
                        "gender": gender,
                        "microphone": "headset",
                        "file_name": name,
                    },
                )
            )
        self.notes.append(
            f"only recordings marked {CORRECT!r} in test.jsonl and in metadata.json are used;"
            f" {not_correct} headset recordings of the test split are marked otherwise"
        )
        self._describe(records, len(split_of))
        return records

    def _describe(self, records: Sequence[Record], n_requests: int) -> None:
        """Notes for docs/DATA.md: what joins to the requests, and who the speakers are."""
        joined = [record for record in records if record.meta["has_request"]]
        covered = len({record.meta["massive_id"] for record in joined})
        self.notes.append(
            f"{len(records)} headset recordings in SLURP's test split; {len(joined)} are"
            f" recordings of {self.config.sources.slurp.market} tool-call requests, covering"
            f" {covered} of {n_requests} requests; the rest are in no slice"
        )
        by_kind: dict[str, list[Record]] = defaultdict(list)
        for record in joined:
            by_kind[str(record.meta["speaker_kind"])].append(record)
        for kind in ("native", "nonnative", "unknown"):
            members = by_kind.get(kind, [])
            speakers = len({record.speaker_id for record in members})
            genders = Counter(
                str(r.meta["gender"]) for r in {r.speaker_id: r for r in members}.values()
            )
            detail = ", ".join(f"{count} {gender}" for gender, count in sorted(genders.items()))
            tail = (
                " (in no slice: the speaker code doesn't give a first language)"
                if kind == "unknown"
                else ""
            )
            self.notes.append(
                f"{kind} speakers: {len(members)} recordings by {speakers} speakers"
                f" ({detail or 'none'}){tail}"
            )
        differ = sum(1 for record in joined if not record.meta["text_matches_request"])
        self.notes.append(
            f"{differ} of the {len(joined)} joined recordings have a reference text that differs"
            " from the request's text in MASSIVE (respellings such as 'p. m.' and 'color')"
        )

    def select(self, spec: SliceSpec, records: Sequence[Record]) -> list[Record]:
        assert isinstance(spec, SlurpSlice)
        return [
            record
            for record in records
            if record.meta["has_request"] and record.meta["speaker_kind"] == spec.speakers
        ]

    def raw_audio(self, records: Sequence[Record]) -> Iterator[tuple[Record, RawAudio]]:
        for record in records:
            yield record, RawAudio(path=self.audio_dir / str(record.meta["file_name"]))

    def provenance(self) -> dict[str, object]:
        source = self.config.sources.slurp
        return {
            "repo": source.repo,
            "revision": source.revision,
            "audio": source.audio.path,
            "audio_digest": source.audio.digest,
            "market": source.market,
        }
