"""What a run is, where it lives, and its files (docs/METRICS.md, "Runs and score files").

A run is named by what it transcribes and how: its identity. The fingerprint of that
identity is in the run's ID, so re-issuing a command finds its own run and resumes it, on
any day and after any commit, and two runs that differ in anything that could change a
transcript can never share a folder.

- `run.json`: the identity, one entry per session, and totals once the run is complete.
- `hyps.jsonl`: one line per recording, appended a batch at a time, never rewritten.
"""

import fcntl
import hashlib
import json
import os
from collections.abc import Collection, Sequence
from datetime import date
from pathlib import Path
from typing import IO, Literal, Self

from pydantic import Field, ValidationError, model_validator

from asr_eval.config import DecodingConfig, Strict
from asr_eval.data.manifest import Split, dump_json, write_text_atomic
from asr_eval.models.base import Vram

RUN_FORMAT = 1
Lang = Literal["forced", "auto"]
# full: every number in the report comes from these. experiment: differs on purpose (a
# decoding variant). scratch: a limit, whisper-tiny or the mock; never committed.
Kind = Literal["full", "experiment", "scratch"]
ROOTS: dict[Kind, str] = {"full": "runs", "experiment": "experiments", "scratch": "scratch"}
RUN_FILE = "run.json"
HYPS_FILE = "hyps.jsonl"
SCORES_FILE = "scores.json"


class RunError(RuntimeError):
    """A run can't start or go on, for a reason the message states."""


# --- Identity ---------------------------------------------------------------------------


class ModelRef(Strict):
    name: str
    backend: str
    repo_id: str | None = None
    revision: str | None = None
    files_sha256: str | None = None  # of the pinned file list: paths, sizes and digests
    dtype: str | None = None
    attention: str | None = None
    batch_size: int


class Limit(Strict):
    n: int = Field(ge=1)  # utterances per slice
    seed: int


class SliceRef(Strict):
    manifest_sha256: str  # of the slice's whole ID list, as in the build report
    utterances: int  # in this run: the whole slice, or the limit
    decode_language: str


class ImportedSource(Strict):
    """Transcripts made outside the harness (`asr-eval import-hyps`)."""

    file_name: str
    sha256: str
    lines: int
    # What the outside tool reported: settings, hardware, timings.
    meta: dict[str, object] = Field(default_factory=dict)


class Identity(Strict):
    """Everything that decides which transcripts a run holds."""

    kind: Kind
    model: ModelRef
    versions: dict[str, str]  # the packages that decode: torch and transformers, or the worker's
    decode_version: str  # models.base.DECODE_VERSION
    variant: str | None  # a named decoding variant; None: the default
    # None only for imported transcripts: how they were decoded is in `imported.meta`.
    decoding: DecodingConfig | None
    lang: Lang
    split: Split
    limit: Limit | None = None
    tag: str | None = None  # tells repeats of one run apart; never on a full run
    slices: dict[str, SliceRef]
    imported: ImportedSource | None = None
    # What else decides a backend's transcripts, as digests: for Qwen3-ASR the names it is
    # given for languages and the lock of its side environment. Empty for Whisper, and then
    # left out of the fingerprint, so the runs made before this field existed keep theirs.
    backend_config: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        if self.kind == "full" and (self.limit or self.variant or self.tag):
            raise ValueError("a full run has no limit, no decoding variant and no tag")
        if self.kind != "scratch" and self.limit:
            raise ValueError("a run with a limit is a scratch run")
        if (self.decoding is None) != (self.imported is not None):
            raise ValueError("a run has decoding settings unless its transcripts were imported")
        return self


def fingerprint(identity: Identity) -> str:
    fields = identity.model_dump(mode="json")
    if not fields["backend_config"]:
        del fields["backend_config"]
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def run_id_for(created: date, identity: Identity) -> str:
    """`<YYYYMMDD>-<model>-<split>-<forced|auto>[-<variant>]-<fp8>`."""
    parts = [f"{created:%Y%m%d}", identity.model.name, identity.split, identity.lang]
    if identity.variant:
        parts.append(identity.variant)
    return "-".join([*parts, fingerprint(identity)[:8]])


# --- run.json ---------------------------------------------------------------------------


class GpuBefore(Strict):
    """What `nvidia-smi` showed while this run was not working the GPU: just before the
    model loaded, and again once the last batch was done. Whoever else is on the GPU."""

    name: str
    used_mib: int | None
    total_mib: int | None
    utilization_pct: list[int]  # samples, in percent; empty when it can't be read
    sampled_over_s: float


class Loaded(Strict):
    """The model as it loaded, not as the config asked."""

    backend: str
    device: str
    dtype: str | None
    attention: str | None
    load_s: float
    versions: dict[str, str]


class Session(Strict):
    """One process working on the run. A killed session never writes its end.

    A refused session never began: the GPU check found the GPU busy and the run stopped
    there. It holds what the check saw (`gpu_before`, `busy_gpu`) and no work.
    """

    started: str  # UTC, ISO 8601
    ended: str | None = None
    outcome: Literal["running", "complete", "failed", "interrupted", "refused"] = "running"
    git_sha: str | None
    git_dirty: bool  # uncommitted changes under src, configs, envs, pyproject.toml or uv.lock
    gpu_before: GpuBefore | None = None
    # Sampled again once the last batch is done: a load that arrived during the run shows
    # here. None for a session that was killed, interrupted, failed or refused, and for runs
    # made before 2026-11-15, which have the sample before only.
    gpu_after: GpuBefore | None = None
    # Why the GPU counted as busy, at the start (a scratch run that went ahead with
    # --allow-busy-gpu, or a session that was refused) or at the end. Any entry means this
    # session's times can't be trusted; a refused session has none.
    busy_gpu: list[str] = Field(default_factory=list)
    loaded: Loaded | None = None
    done_before: int
    done_after: int | None = None
    # Recordings of a half-written batch that were decoded again on resume, and how many of
    # those came out with a different text than the stored one.
    redecoded: int = 0
    redecoded_differing: int = 0
    wall_s: float | None = None
    vram: Vram | None = None


class Totals(Strict):
    recordings: int
    audio_s: float
    decode_s: float  # model time, summed once per batch
    rtfx: float | None  # audio_s / decode_s; None when no model time was measured
    wall_s: float  # every session, loading included
    empty: int  # hypotheses with no text at all
    truncated: int  # hypotheses cut at max_new_tokens
    detected: dict[str, int]  # auto mode: recordings per detected language
    vram: Vram | None
    # Reasons not to quote this run's wall-clock or RTFx: something else was working the GPU
    # at its start or its end; a session was interrupted or failed, so the GPU was not
    # sampled at its end; or a session was killed, so its time is missing as well. An empty
    # list: nothing against quoting them. None: not judged (no GPU, imported transcripts, or
    # a run made before 2026-11-15, which is judged by its sample before the run alone).
    speed_caveats: list[str] | None = None


class RunRecord(Strict):
    format: int = RUN_FORMAT
    run_id: str
    kind: Kind
    status: Literal["running", "complete"]
    created: str  # the day the run was created, YYYY-MM-DD
    fingerprint: str
    identity: Identity
    # asr-eval's own versions when the run was created. scores.json is the authority for the
    # normalizer and metric versions behind a number.
    harness: dict[str, str]
    sessions: list[Session] = Field(default_factory=list)
    totals: Totals | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.fingerprint != fingerprint(self.identity):
            raise ValueError("the fingerprint doesn't match the identity")
        if self.kind != self.identity.kind:
            raise ValueError("kind and identity.kind differ")
        if self.status == "complete":
            if self.totals is None:
                raise ValueError("a complete run has totals")
            if self.identity.imported is None:
                if not self.sessions or self.sessions[-1].outcome != "complete":
                    raise ValueError("a complete run's last session is complete")
                if self.sessions[-1].loaded is None:
                    raise ValueError("a complete run records the model as it loaded")
        return self


def write_record(run_dir: Path, record: RunRecord) -> None:
    write_text_atomic(run_dir / RUN_FILE, dump_json(record.model_dump(mode="json")))


def read_record(run_dir: Path) -> RunRecord:
    path = run_dir / RUN_FILE
    try:
        return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise RunError(f"{path} can't be read as a run: {exc}") from exc


def all_runs(results_dir: Path) -> list[Path]:
    """Every run folder under the three roots."""
    return sorted(
        path.parent
        for root in ROOTS.values()
        for path in (results_dir / root).glob(f"*/{RUN_FILE}")
    )


def find_run(results_dir: Path, run_id: str) -> Path:
    """A run's folder by its ID, in whichever root it is."""
    found = [results_dir / root / run_id for root in ROOTS.values()]
    found = [path for path in found if (path / RUN_FILE).is_file()]
    if not found:
        raise RunError(f"no run {run_id!r} under {results_dir}")
    return found[0]


def find_same(results_dir: Path, identity: Identity) -> Path | None:
    """The folder of the run with this identity, if one exists (on any day)."""
    suffix = f"-{fingerprint(identity)[:8]}"
    for run_dir in all_runs(results_dir):
        if run_dir.name.endswith(suffix):
            if read_record(run_dir).identity == identity:
                return run_dir
            raise RunError(
                f"{run_dir} shares its fingerprint's first 8 digits with this run but is a"
                " different run; move it aside"
            )
    return None


def rivals(results_dir: Path, identity: Identity) -> dict[str, list[str]]:
    """Other full runs of the same model, split and language mode that hold a slice this
    run holds, each with the slices they share.

    results/runs/ holds at most one run per model, split, language mode and slice: the
    report reads them, and two would give it two answers for a slice.
    """
    if identity.kind != "full":
        return {}
    mine = fingerprint(identity)
    out = {}
    for path in sorted((results_dir / ROOTS["full"]).glob(f"*/{RUN_FILE}")):
        other = read_record(path.parent)
        same = (other.identity.model.name, other.identity.split, other.identity.lang) == (
            identity.model.name,
            identity.split,
            identity.lang,
        )
        shared = sorted(set(other.identity.slices) & set(identity.slices))
        if same and shared and other.fingerprint != mine:
            out[other.run_id] = shared
    return out


# --- hyps.jsonl -------------------------------------------------------------------------


class HypLine(Strict):
    id: str
    text: str  # raw, as the model wrote it
    language: str | None  # the forced language; None in an auto run
    detected: str | None  # the detected language; None in a forced run
    duration_s: float
    batch: int | None = None  # its batch in the plan
    batch_n: int | None = None  # how many recordings that batch held
    batch_s: float | None = None  # that batch's model time
    # batch_s / batch_n: this recording's share of its batch, not a per-utterance latency.
    latency_s: float | None = None
    n_tokens: int | None = None
    truncated: bool = False

    def dumps(self) -> str:
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False) + "\n"


def parse_hyps(data: bytes, where: str) -> dict[str, HypLine]:
    """Complete lines only. A bad line or a repeated ID raises: nothing is repaired."""
    hyps: dict[str, HypLine] = {}
    for number, raw in enumerate(data.split(b"\n")[:-1], start=1):
        try:
            line = HypLine.model_validate_json(raw)
        except ValidationError as exc:
            raise RunError(f"{where}, line {number}: not a hypothesis line: {exc}") from exc
        if line.id in hyps:
            raise RunError(f"{where}, line {number}: {line.id} is there twice")
        hyps[line.id] = line
    return hyps


def read_hyps(path: Path) -> dict[str, HypLine]:
    """A finished run's hypotheses. A file that doesn't end in a newline is refused."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise RunError(f"{path} ends in a half-written line: resume the run before scoring it")
    return parse_hyps(data, str(path))


class HypStore:
    """`hyps.jsonl` while a run is writing it: locked, appended a batch at a time.

    The lock is on the file itself, so it is gone the moment its process dies, however it
    dies.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: IO[bytes] | None = None

    def lock(self) -> IO[bytes]:
        """Take the file's lock, or raise if another process holds it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise RunError(f"another process is writing {self.path}") from None
        self._handle = handle
        return handle

    def open(self, expected: Collection[str]) -> tuple[dict[str, HypLine], int]:
        """Lock the file and read what earlier sessions finished.

        Returns the hypotheses and how many bytes of a torn last line were dropped. Only
        that one repair is made: a session killed mid-write leaves a line without its
        newline, and everything after the last newline is cut off. Anything else that is
        wrong (a line that doesn't parse, an ID twice, an ID this run doesn't hold) raises.
        """
        handle = self.lock()
        handle.seek(0)
        data = handle.read()
        torn = len(data) - (data.rfind(b"\n") + 1)
        if torn:
            data = data[: len(data) - torn]
            handle.truncate(len(data))
            handle.flush()
            os.fsync(handle.fileno())
        hyps = parse_hyps(data, str(self.path))
        foreign = sorted(set(hyps) - set(expected))
        if foreign:
            raise RunError(
                f"{self.path} holds {len(foreign)} recordings this run doesn't, such as"
                f" {foreign[0]}"
            )
        return hyps, torn

    def append(self, lines: Sequence[HypLine]) -> None:
        """One write for the batch, then flush and fsync: a crash loses at most a batch."""
        if self._handle is None:
            raise RunError("the hypothesis store is not open")
        self._handle.write("".join(line.dumps() for line in lines).encode("utf-8"))
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
