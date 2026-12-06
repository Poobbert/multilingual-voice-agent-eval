"""What every source adapter provides to the build (FLEURS, ASCEND, OpenSLR, Common Voice)."""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import ClassVar

from asr_eval.config import RemoteFile, SlicesConfig, SliceSpec
from asr_eval.data.audio import RawAudio
from asr_eval.data.download import Http, Log
from asr_eval.data.manifest import Record


class SourceAdapter(ABC):
    """One dataset: its downloads, its utterances (with splits) and its audio."""

    source: ClassVar[str]
    # False when the source has no speaker IDs (FLEURS): the disjointness check is
    # skipped and logged, the threshold uses utterances only, and the cap stratifies by
    # `sentence_key` instead.
    has_speakers: ClassVar[bool] = True
    sentence_key: ClassVar[str | None] = None
    # Record.meta keys that must also be disjoint across splits (ASCEND: conversations).
    disjoint_keys: ClassVar[tuple[str, ...]] = ()
    # The meta key that names separately split datasets inside one source. Speakers must
    # be disjoint across splits within each (Common Voice: each locale has its own splits,
    # and one client_id can be in Spanish train and Japanese test).
    scope_key: ClassVar[str | None] = None
    # False when speaker IDs may not be shared (Common Voice: MDC terms).
    speakers_in_git: ClassVar[bool] = True
    # True when nothing from this source may ever be training data (evaluation-only: FLEURS,
    # Speech-MASSIVE, SLURP). The build refuses a train record from such a source.
    evaluation_only: ClassVar[bool] = False
    # True when dev is carved out of the source's test split by request, so the same
    # speakers are in dev and test. Only an evaluation-only source may do this: the
    # speaker-disjointness check is then skipped and logged, as it is for FLEURS.
    shared_speakers: ClassVar[bool] = False

    # False for slices of assistant requests: the request is the unit there, and the cap
    # would throw requests away. Speech-only sources keep the cap.
    capped: ClassVar[bool] = True
    # True when the committed ID lists must carry their source's license and attribution
    # (sources under a non-commercial license): each list then starts with a `#` line.
    mark_lists: ClassVar[bool] = False

    def __init__(self, config: SlicesConfig, raw_dir: Path, log: Log) -> None:
        self.config = config
        self.raw_dir = raw_dir
        self.log = log
        self.notes: list[str] = []  # facts for docs/DATA.md, filled in by load()

    @property
    def source_dir(self) -> Path:
        return self.raw_dir / self.source

    @abstractmethod
    def planned_downloads(self) -> list[tuple[Path, RemoteFile]]:
        """Every file `download` fetches: where it goes and its pin."""

    @abstractmethod
    def download(self, http: Http) -> None:
        """Fetch and verify the raw files (resumable)."""

    @abstractmethod
    def load(self) -> list[Record]:
        """Every utterance of every split, from the raw metadata (no audio decoding)."""

    def wants(self, spec: SliceSpec) -> bool:
        """Whether this build covers a slice (Common Voice: only the locales asked for)."""
        return True

    @abstractmethod
    def select(self, spec: SliceSpec, records: Sequence[Record]) -> list[Record]:
        """The records that belong to a slice."""

    @abstractmethod
    def raw_audio(self, records: Sequence[Record]) -> Iterator[tuple[Record, RawAudio]]:
        """Each record's source audio, read in whatever order is cheapest for this source."""

    def provenance(self) -> dict[str, object]:
        """What pins this source's data, for the build report."""
        return {}

    def report_tables(self) -> list[dict[str, object]]:
        """Tables for docs/DATA.md, filled by load(): each has a title, an intro, column
        names and rows. They are stored in the build report and rendered as they are."""
        return []

    def split_tables(self) -> dict[str, str]:
        """Committed tables of a derived split (file name -> TSV text), filled by load()."""
        return {}
