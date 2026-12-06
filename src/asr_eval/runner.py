"""Turning slices into stored hypotheses.

A run starts from the slices it was asked for. Each slice's local manifest is checked
against the build report and the committed ID list; the recordings are gathered once each,
however many slices hold them; every file's header is read; and the batches are planned.
All of that happens before a model is loaded, so a run that can't finish fails in seconds.

The batch plan is a pure function of the recordings and the batch size. A resumed run
therefore decodes the same batches as an uninterrupted one.
"""

import fcntl
import hashlib
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from fnmatch import fnmatchcase
from pathlib import Path

from asr_eval import __version__
from asr_eval.config import (
    DecodingConfig,
    MetricsConfig,
    ModelsConfig,
    ModelSpec,
    PinnedModel,
    SlicesConfig,
    SliceSpec,
)
from asr_eval.data.audio import SAMPLE_RATE, probe
from asr_eval.data.build import (
    adapter_class,
    full_manifest_path,
    id_list,
    id_list_path,
    load_report,
    report_split,
)
from asr_eval.data.manifest import (
    EVAL_SPLITS,
    Split,
    Utterance,
    dump_json,
    id_list_body,
    parse_id_list,
    read_jsonl,
    sha256_text,
)
from asr_eval.metrics import METRIC_VERSION
from asr_eval.models.base import DECODE_VERSION, AsrModel, Audio, Hypothesis, Vram
from asr_eval.normalize import NORM_VERSION
from asr_eval.runs import (
    HYPS_FILE,
    ROOTS,
    RUN_FILE,
    GpuBefore,
    HypLine,
    HypStore,
    Identity,
    Kind,
    Lang,
    Limit,
    Loaded,
    ModelRef,
    RunError,
    RunRecord,
    Session,
    SliceRef,
    Totals,
    find_same,
    fingerprint,
    read_hyps,
    read_record,
    rivals,
    run_id_for,
    write_record,
)

Log = Callable[[str], None]
PROGRESS_EVERY_S = 30.0  # a progress line in the log this often, at most
# How much of the GPU's memory may be in use after the first batch, ours and others'
# together. Above it the run stops: see `check_memory`.
VRAM_LIMIT_SHARE = 0.9
# Paths whose uncommitted changes could change a transcript. Docs don't.
CODE_PATHS = ("src", "configs", "envs", "pyproject.toml", "uv.lock")


class PlanError(RuntimeError):
    """A run can't start: nothing to transcribe, a manifest that changed, a file that is missing."""


@dataclass(frozen=True)
class SliceWork:
    """One slice of a run: what is scored for it, and the hash of its whole ID list."""

    spec: SliceSpec
    utterances: tuple[Utterance, ...]  # after any --limit
    manifest_sha256: str  # of the slice's whole list, as the build report has it


@dataclass(frozen=True, slots=True)
class Recording:
    """One file to transcribe, once, whatever slices it is in."""

    id: str
    path: Path
    n_samples: int  # from the file's header
    language: str  # the forced language

    @property
    def duration_s(self) -> float:
        return self.n_samples / SAMPLE_RATE


@dataclass(frozen=True)
class Batch:
    index: int  # its place in the plan, from 0
    language: str
    recordings: tuple[Recording, ...]


# --- Slices -----------------------------------------------------------------------------


def _built(report: Mapping[str, object], name: str, split: Split) -> bool:
    """Whether the build report says this slice was built for this split."""
    return "sha256" in report_split(report, name, split)


def select_slices(
    config: SlicesConfig,
    patterns: Sequence[str],
    split: Split,
    data_dir: Path,
    *,
    report: Mapping[str, object],
    log: Log = print,
) -> list[SliceSpec]:
    """The slices a run covers: those a pattern names that were built for the split.

    Nothing is dropped in silence. A pattern that names no slice is a typo and stops the
    run. So does a slice that was built for the split but whose manifest is not on disk,
    and a slice named outright that has no such split. A slice that a glob picks up and that
    has no such split (`zh-en/ascend-official` has only test) is left out, and the log says so.
    """
    if split not in EVAL_SPLITS:
        raise PlanError(f"runs transcribe dev or test, never {split}")
    chosen: list[SliceSpec] = []
    named: set[str] = set()
    for pattern in patterns:
        matched = [spec for spec in config.slices if fnmatchcase(spec.name, pattern)]
        if not matched:
            raise PlanError(f"no slice matches {pattern!r}")
        named |= {spec.name for spec in matched if spec.name == pattern}
        chosen += [spec for spec in matched if spec not in chosen]
    kept = []
    for spec in chosen:
        on_disk = full_manifest_path(data_dir, spec.name, split).is_file()
        if on_disk:
            kept.append(spec)
        elif _built(report, spec.name, split):
            raise PlanError(
                f"{spec.name} was built for {split}, but its manifest is not at"
                f" {full_manifest_path(data_dir, spec.name, split)}: rebuild it"
                " (`asr-eval data build`) before running"
            )
        elif spec.name in named:
            raise PlanError(f"{spec.name} has no {split} split")
        else:
            log(f"left out: {spec.name} has no {split} split")
    if not kept:
        raise PlanError(f"none of {[spec.name for spec in chosen]} has a {split} manifest")
    return sorted(kept, key=lambda spec: spec.name)


def _list_difference(local: str, committed: str) -> str:
    ours = {row.id for row in parse_id_list(local)}
    theirs = {row.id for row in parse_id_list(committed)}
    if ours == theirs:
        return "the same recordings, with a speaker or a duration that differs"
    return (
        f"{len(ours - theirs)} recordings only in the local manifest,"
        f" {len(theirs - ours)} only in the committed list"
    )


def load_slice(
    spec: SliceSpec,
    split: Split,
    *,
    config: SlicesConfig,
    report: Mapping[str, object],
    data_dir: Path,
    manifests_dir: Path,
) -> tuple[list[Utterance], str]:
    """A slice's utterances and manifest hash, after checking that nothing drifted.

    The local manifest has to give the hash in the build report, and the committed ID list,
    where there is one, has to list the same recordings. A withheld slice has no committed
    list: its hash in the report is all git holds. The license line a list may carry is
    not compared: it is no part of the hash, and a reworded license stops no run
    (`asr-eval data check` is what says a list's line is stale).
    """
    utterances = read_jsonl(full_manifest_path(data_dir, spec.name, split))
    wrong = [utt.id for utt in utterances if utt.slice != spec.name or utt.split != split]
    if wrong:
        raise PlanError(f"{spec.name} {split}: {len(wrong)} lines belong to another slice or split")
    made = id_list(utterances, adapter_class(spec.source), config)
    text, digest = made.text, made.sha256
    recorded = report_split(report, spec.name, split).get("sha256")
    hint = "run `asr-eval data check`, then rebuild if it reports a problem"
    if recorded != digest:
        raise PlanError(
            f"{spec.name} {split}: the local manifest doesn't match the build report; {hint}"
        )
    committed = id_list_path(manifests_dir, spec.name, split)
    if spec.withheld:
        if committed.exists():
            raise PlanError(f"{spec.name} {split}: a withheld list is in {committed}; remove it")
    elif not committed.is_file():
        raise PlanError(f"{spec.name} {split}: no committed ID list at {committed}; {hint}")
    elif id_list_body(theirs := committed.read_text(encoding="utf-8")) != id_list_body(text):
        raise PlanError(
            f"{spec.name} {split}: the committed ID list differs from the local manifest"
            f" ({_list_difference(text, theirs)}); {hint}"
        )
    return utterances, digest


def limited(
    utterances: Sequence[Utterance], n: int, *, seed: int, slice_name: str
) -> list[Utterance]:
    """`n` utterances of a slice, the same ones whatever order the manifest is in.

    Each ID is hashed with the project seed and the slice name, and the `n` smallest hashes
    win, so the sample doesn't follow the manifest's order (which is by speaker).
    """

    def rank(utt: Utterance) -> str:
        return hashlib.sha256(f"{seed}/limit/{slice_name}/{utt.id}".encode()).hexdigest()

    return sorted(utterances, key=rank)[:n]


def gather(
    config: SlicesConfig,
    patterns: Sequence[str],
    split: Split,
    *,
    limit: int | None,
    report: Mapping[str, object],
    data_dir: Path,
    manifests_dir: Path,
    log: Log = print,
    seed: int | None = None,
) -> list[SliceWork]:
    """The slices a command names, checked, each with the utterances it covers.

    `seed` draws a `--limit` sample. None is the project's seed, for a new run. A run that
    exists is read back with the seed in its identity: its sample is the one it
    transcribed, whatever the config says today.
    """
    works = []
    for spec in select_slices(config, patterns, split, data_dir, report=report, log=log):
        utterances, digest = load_slice(
            spec,
            split,
            config=config,
            report=report,
            data_dir=data_dir,
            manifests_dir=manifests_dir,
        )
        if limit is not None:
            utterances = limited(
                utterances,
                limit,
                seed=config.seed if seed is None else seed,
                slice_name=spec.name,
            )
        works.append(SliceWork(spec, tuple(sorted(utterances, key=lambda u: u.id)), digest))
    return works


# --- Recordings -------------------------------------------------------------------------


def recordings_of(
    works: Sequence[SliceWork],
    data_dir: Path,
    *,
    max_audio_s: float | None,
    tolerance_s: float = 0.1,
) -> list[Recording]:
    """Every recording of the run once, with its forced language and its length in samples.

    A recording in two slices has to be the same file, forced to the same language, in both:
    it is transcribed once. Each file's header is read here, so a missing or odd file, one
    too long for the model, or one whose length is not what its manifest says (another file
    under the same name) stops the run before the model loads.
    """
    first: dict[str, tuple[str, str, str]] = {}  # id -> (slice, audio path, forced language)
    listed_s: dict[str, float] = {}
    clashes: dict[tuple[str, str], int] = {}
    for work in works:
        forced = work.spec.forced_language
        for utt in work.utterances:
            listed_s.setdefault(utt.id, utt.duration_s)
            name, audio_path, language = first.setdefault(
                utt.id, (work.spec.name, utt.audio_path, forced)
            )
            if (audio_path, language) != (utt.audio_path, forced):
                clashes[(name, work.spec.name)] = clashes.get((name, work.spec.name), 0) + 1
    if clashes:
        detail = "; ".join(f"{a} and {b}: {n} recordings" for (a, b), n in sorted(clashes.items()))
        raise PlanError(
            "a recording is transcribed once, so the slices that hold it must agree on its"
            f" file and forced language ({detail})"
        )
    recordings, problems = [], []
    for utt_id in sorted(first):
        _, audio_path, language = first[utt_id]
        path = data_dir / audio_path
        if not path.is_file():
            problems.append(f"{utt_id}: no file at {path}")
            continue
        try:
            info = probe(path)
        except (RuntimeError, OSError) as exc:
            problems.append(f"{utt_id}: unreadable: {exc}")
            continue
        if info.sample_rate != SAMPLE_RATE or info.channels != 1 or info.frames == 0:
            problems.append(
                f"{utt_id}: {info.sample_rate} Hz, {info.channels} channels, {info.frames} frames"
            )
        elif abs(info.duration_s - listed_s[utt_id]) > tolerance_s:
            problems.append(
                f"{utt_id}: the file lasts {info.duration_s:.2f} s and its manifest says"
                f" {listed_s[utt_id]:.2f} s"
            )
        elif max_audio_s is not None and info.frames > max_audio_s * SAMPLE_RATE:
            problems.append(
                f"{utt_id}: {info.duration_s:.2f} s, over the model's {max_audio_s:g} s"
            )
        else:
            recordings.append(Recording(utt_id, path, info.frames, language))
    if problems:
        shown = "\n  ".join(problems[:10])
        more = f"\n  and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise PlanError(f"{len(problems)} recordings can't be transcribed:\n  {shown}{more}")
    return recordings


# --- Batches ----------------------------------------------------------------------------


def plan_batches(recordings: Sequence[Recording], batch_size: int) -> list[Batch]:
    """Cut the recordings into batches: one language each, similar lengths, longest first.

    Within a language, recordings are sorted by length (longest first, ties by ID) and cut
    every `batch_size`. The batches then run longest first, so the one that needs the most
    memory comes at the start, and an out-of-memory error shows in the first minute.

    The plan depends on nothing but its arguments: not on their order, the language mode, or
    what an earlier session finished.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    by_language: dict[str, list[Recording]] = {}
    for recording in recordings:
        by_language.setdefault(recording.language, []).append(recording)
    cut: list[tuple[Recording, ...]] = []
    for group in by_language.values():
        group.sort(key=lambda r: (-r.n_samples, r.id))
        cut += [tuple(group[i : i + batch_size]) for i in range(0, len(group), batch_size)]
    cut.sort(key=lambda batch: (-batch[0].n_samples, batch[0].language, batch[0].id))
    return [Batch(index, batch[0].language, batch) for index, batch in enumerate(cut)]


# --- Identity ---------------------------------------------------------------------------


def model_ref(name: str, spec: ModelSpec) -> ModelRef:
    if not isinstance(spec, PinnedModel):
        return ModelRef(name=name, backend=spec.backend, batch_size=spec.batch_size)
    pins = [remote.model_dump() for remote in sorted(spec.files, key=lambda r: r.path)]
    return ModelRef(
        name=name,
        backend=spec.backend,
        repo_id=spec.repo_id,
        revision=spec.revision,
        files_sha256=sha256_text(dump_json(pins)),
        dtype=spec.dtype,
        attention=getattr(spec, "attention", None),
        batch_size=spec.batch_size,
    )


def kind_of(
    spec: ModelSpec, *, limit: int | None, variant: str | None, experiment: bool, scratch: bool
) -> Kind:
    """Which of the three folders a run belongs in (docs/METRICS.md, "Runs and score files")."""
    smoke_only = isinstance(spec, PinnedModel) and spec.smoke_only
    if scratch or limit is not None or spec.backend == "mock" or smoke_only:
        return "scratch"
    return "experiment" if experiment or variant else "full"


def identity_for(
    name: str,
    spec: ModelSpec,
    works: Sequence[SliceWork],
    *,
    split: Split,
    lang: Lang,
    decoding: DecodingConfig,
    variant: str | None,
    versions: Mapping[str, str],
    seed: int,
    limit: int | None = None,
    tag: str | None = None,
    experiment: bool = False,
    scratch: bool = False,
    backend_config: Mapping[str, str] | None = None,
) -> Identity:
    kind = kind_of(spec, limit=limit, variant=variant, experiment=experiment, scratch=scratch)
    if kind == "full" and tag:
        raise RunError(
            "a tag tells repeats of one run apart, and results/runs/ holds no repeats:"
            " add --experiment, --scratch or a --limit"
        )
    return Identity(
        kind=kind,
        model=model_ref(name, spec),
        versions=dict(versions),
        decode_version=DECODE_VERSION,
        variant=variant,
        decoding=decoding,
        lang=lang,
        split=split,
        limit=None if limit is None else Limit(n=limit, seed=seed),
        tag=tag,
        backend_config=dict(backend_config or {}),
        slices={
            work.spec.name: SliceRef(
                manifest_sha256=work.manifest_sha256,
                utterances=len(work.utterances),
                decode_language=work.spec.forced_language,
            )
            for work in works
        },
    )


# --- Sessions ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GitState:
    sha: str | None
    dirty: bool  # uncommitted changes under CODE_PATHS


def git_state(repo: Path) -> GitState:
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return done.stdout

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--", *CODE_PATHS)
    return GitState(sha.strip() if sha else None, status is None or bool(status.strip()))


def new_record(
    identity: Identity, today: date, *, git_sha: str | None = None, **fields: object
) -> RunRecord:
    """A run's record on the day it is created: running, unless `fields` say otherwise.

    `git_sha` is for a run with no session to carry it: an import.
    """
    start: dict[str, object] = {
        "run_id": run_id_for(today, identity),
        "kind": identity.kind,
        "status": "running",
        "created": today.isoformat(),
        "fingerprint": fingerprint(identity),
        "identity": identity,
        "harness": {
            "asr_eval": __version__,
            "norm_version": NORM_VERSION,
            "metric_version": METRIC_VERSION,
            **({"git_sha": git_sha} if git_sha else {}),
        },
    }
    return RunRecord.model_validate({**start, **fields})


def refuse_rivals(results_dir: Path, identity: Identity) -> None:
    others = rivals(results_dir, identity)
    if others:
        shared = sorted({name for names in others.values() for name in names})
        shown = ", ".join(shared[:4]) + (f" and {len(shared) - 4} more" if len(shared) > 4 else "")
        raise RunError(
            f"results/{ROOTS['full']}/ already holds {', '.join(others)} for"
            f" {identity.model.name}, {identity.split}, {identity.lang}, with {len(shared)} of"
            f" this run's slices ({shown}), and something that decides its transcripts differs"
            " from this command. The report reads one run per model, split, language mode and"
            " slice: pass --experiment to keep both, or delete the old run's folder."
        )


def open_run(
    results_dir: Path, identity: Identity, *, today: date, log: Log
) -> tuple[Path, RunRecord]:
    """The run's folder and record: the existing ones if this identity ran before, new otherwise."""
    existing = find_same(results_dir, identity)
    if existing is not None:
        record = read_record(existing)
        log(f"run {record.run_id}: found in {existing.parent.name}/, status {record.status}")
        return existing, record
    refuse_rivals(results_dir, identity)
    record = new_record(identity, today)
    run_dir = results_dir / ROOTS[identity.kind] / record.run_id
    write_record(run_dir, record)
    log(f"run {record.run_id}: created in {run_dir.parent.name}/")
    return run_dir, record


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def hyp_lines(batch: Batch, hyps: Sequence[Hypothesis], lang: Lang) -> list[HypLine]:
    if len(hyps) != len(batch.recordings):
        raise RunError(
            f"batch {batch.index}: the model returned {len(hyps)} hypotheses for"
            f" {len(batch.recordings)} recordings"
        )
    n = len(batch.recordings)
    return [
        HypLine(
            id=recording.id,
            text=hyp.text,
            language=batch.language if lang == "forced" else None,
            detected=hyp.detected_language,
            duration_s=recording.duration_s,
            batch=batch.index,
            batch_n=n,
            batch_s=hyp.batch_s,
            latency_s=hyp.batch_s / n,
            n_tokens=hyp.n_tokens,
            truncated=hyp.truncated,
        )
        for recording, hyp in zip(batch.recordings, hyps, strict=True)
    ]


def check_memory(
    vram: Vram | None, before: GpuBefore | None, batch_size: int, batch: int = 0
) -> None:
    """Stop a run once a batch has all but filled the GPU's memory.

    It is checked after every batch, not only the first: the first batch holds the longest
    audio, but memory follows how much text is decoded, and a hypothesis that loops to the
    token limit can come in any batch. A batch that doesn't fit should fail, but under WSL2
    the driver spills into system memory instead: the run goes on at a crawl, and every time
    it measures is meaningless. So the run stops here and says what to change.
    """
    if vram is None or before is None or before.total_mib is None:
        return
    in_use = vram.reserved_mib + (before.used_mib or 0)
    if in_use > VRAM_LIMIT_SHARE * before.total_mib:
        raise RunError(
            f"batch {batch} left {in_use} of {before.total_mib} MiB of GPU memory in use"
            f" ({vram.reserved_mib} reserved by this run): batches of {batch_size} don't fit."
            " Under WSL2 the driver would spill into system memory and the run would crawl,"
            " with timings that mean nothing. Use a smaller batch size."
        )


def speed_caveats(sessions: Sequence[Session]) -> list[str] | None:
    """Why a run's wall-clock and RTFx should not be quoted; empty when nothing speaks
    against it; None when no session checked a GPU at all (the mock).

    A session that stopped early has no sample at its end. Whether its time is in the total
    depends on how it stopped: one that failed or was interrupted wrote its time on the way
    out, and a killed one wrote nothing. A refused session did no work, so it adds no time
    and no caveat. Sessions are numbered as `run.json` lists them.
    """
    worked = [
        (number, session)
        for number, session in enumerate(sessions, start=1)
        if session.outcome != "refused"
    ]
    if all(session.gpu_before is None for _, session in worked):
        return None
    caveats = []
    for number, session in worked:
        caveats += [f"session {number}: {reason}" for reason in session.busy_gpu]
        if session.gpu_after is not None:
            continue
        if session.wall_s is None:
            caveats.append(
                f"session {number} was killed: its time is not in the total, and the GPU was"
                " not sampled at its end"
            )
        elif session.outcome == "failed":
            caveats.append(f"session {number} failed: the GPU was not sampled at its end")
        elif session.outcome == "interrupted":
            caveats.append(f"session {number} was interrupted: the GPU was not sampled at its end")
        else:
            caveats.append(f"session {number}: the GPU was not sampled at its end")
    return caveats


def totals_of(hyps: Mapping[str, HypLine], sessions: Sequence[Session]) -> Totals:
    audio_s = sum(line.duration_s for line in hyps.values())
    decode_s = sum(line.latency_s or 0.0 for line in hyps.values())
    peaks = [session.vram for session in sessions if session.vram is not None]
    return Totals(
        recordings=len(hyps),
        audio_s=audio_s,
        decode_s=decode_s,
        rtfx=audio_s / decode_s if decode_s > 0 else None,
        wall_s=sum(session.wall_s or 0.0 for session in sessions),
        empty=sum(1 for line in hyps.values() if not line.text.strip()),
        truncated=sum(1 for line in hyps.values() if line.truncated),
        detected=dict(
            sorted(Counter(line.detected for line in hyps.values() if line.detected).items())
        ),
        vram=max(peaks, key=lambda vram: vram.reserved_mib) if peaks else None,
        speed_caveats=speed_caveats(sessions),
    )


def check_complete(run_dir: Path, record: RunRecord, expected: set[str], log: Log) -> None:
    """A run whose record says complete: nothing to do, unless its hypotheses say otherwise.

    The file is never committed, so on another machine it is simply not there, and that is
    said. A file that is there has to hold exactly the run's recordings.
    """
    path = run_dir / HYPS_FILE
    if not path.is_file():
        log(
            f"run {record.run_id}: already complete. Its {HYPS_FILE} is not on this machine"
            " (hypotheses are never committed), so it can't be scored again here"
        )
        return
    have = set(read_hyps(path))
    if have != expected:
        raise RunError(
            f"run {record.run_id} is marked complete, but its {HYPS_FILE} holds"
            f" {len(have & expected)} of its {len(expected)} recordings: the file was damaged"
            " after the run. Restore it, or delete the run's folder and run again."
        )
    log(f"run {record.run_id}: already complete, nothing to do")


def _closed(sessions: Sequence[Session]) -> list[Session]:
    """Earlier sessions as a new one finds them: one still marked running was killed."""
    return [
        s.model_copy(update={"outcome": "interrupted"}) if s.outcome == "running" else s
        for s in sessions
    ]


def record_refusal(
    run_dir: Path,
    record: RunRecord,
    *,
    git: GitState,
    gpu_before: GpuBefore,
    reasons: Sequence[str],
) -> RunRecord:
    """Put on record a session that the GPU check stopped before it began.

    `run.json` is then the trace of what stood in the run's way: the samples and the
    reasons. The session holds no work, and nothing is written but the record: no
    hypothesis file is made for a run that has transcribed nothing.
    """
    path = run_dir / HYPS_FILE
    done = path.read_bytes().count(b"\n") if path.is_file() else 0
    now = _now()
    session = Session(
        started=now,
        ended=now,
        outcome="refused",
        git_sha=git.sha,
        git_dirty=git.dirty,
        gpu_before=gpu_before,
        busy_gpu=list(reasons),
        done_before=done,
        done_after=done,
    )
    update = {"sessions": [*_closed(record.sessions), session]}
    record = RunRecord.model_validate({**record.model_dump(), **update})
    write_record(run_dir, record)
    return record


def transcribe(
    run_dir: Path,
    record: RunRecord,
    model: AsrModel,
    batches: Sequence[Batch],
    *,
    git: GitState,
    gpu_before: GpuBefore | None,
    log: Log,
    stall_after: int | None = None,
    busy_at_start: Sequence[str] = (),
    gpu_after: "GpuCheck | None" = None,
) -> RunRecord:
    """Work through the batches that aren't finished, and keep `run.json` current.

    A finished batch is skipped. A batch that an earlier session left half-written is
    decoded again whole, as it was planned, and only its missing lines are appended; the
    lines it already had are compared with the new ones and any difference is counted.

    `stall_after=k` blocks forever once this session has written k batches: the
    kill-and-restart tests need a process that is certainly mid-run when it is killed.
    """
    lang = record.identity.lang
    expected = {recording.id for batch in batches for recording in batch.recordings}
    if record.status == "complete":
        check_complete(run_dir, record, expected, log)
        return record
    store = HypStore(run_dir / HYPS_FILE)
    done, torn = store.open(expected)
    if torn:
        log(f"dropped a half-written last line ({torn} bytes): its batch is decoded again")
    started = time.monotonic()
    sessions = _closed(record.sessions)
    session = Session(
        started=_now(),
        git_sha=git.sha,
        git_dirty=git.dirty,
        gpu_before=gpu_before,
        busy_gpu=list(busy_at_start),
        done_before=len(done),
    )

    def save(status: str = "running", **changes: object) -> RunRecord:
        nonlocal session, record
        session = session.model_copy(update=changes)
        update: dict[str, object] = {"sessions": [*sessions, session], "status": status}
        if status == "complete":
            update["totals"] = totals_of(done, [*sessions, session])
        # model_copy skips validation; going through the dict runs every validator again.
        record = RunRecord.model_validate({**record.model_dump(), **update})
        write_record(run_dir, record)
        return record

    save()
    log(f"{len(done)} of {len(expected)} recordings are already transcribed")
    try:
        info = model.load()
        loaded = Loaded(**{name: getattr(info, name) for name in Loaded.model_fields})
        earlier = next((s.loaded for s in reversed(sessions) if s.loaded is not None), None)
        if earlier is not None and (
            earlier.model_copy(update={"load_s": 0.0}) != loaded.model_copy(update={"load_s": 0.0})
        ):
            raise RunError(
                "this run was started on another setup than it would be resumed on, and a"
                f" transcript could differ. Then: {earlier.model_dump(exclude={'load_s'})}."
                f" Now: {loaded.model_dump(exclude={'load_s'})}. Finish it on the setup it"
                " started on, or start a new run."
            )
        save(loaded=loaded)
        written = redecoded = differing = 0
        last_log = time.monotonic()
        for batch in batches:
            missing = [recording.id for recording in batch.recordings if recording.id not in done]
            if not missing:
                continue
            audio = [Audio(r.id, r.path, r.n_samples) for r in batch.recordings]
            hyps = model.transcribe(audio, batch.language if lang == "forced" else None)
            lines = hyp_lines(batch, hyps, lang)
            again = [line for line in lines if line.id in done]
            redecoded += len(again)
            differing += sum(1 for line in again if line.text != done[line.id].text)
            new = [line for line in lines if line.id not in done]
            store.append(new)
            done.update((line.id, line) for line in new)
            written += 1
            vram = model.vram()
            if vram is not None and (session.vram is None or vram != session.vram):
                save(vram=vram)  # on record before the check below can stop the run
            check_memory(vram, gpu_before, record.identity.model.batch_size, batch.index)
            if time.monotonic() - last_log >= PROGRESS_EVERY_S:
                last_log = time.monotonic()
                log(
                    f"batch {batch.index + 1} of {len(batches)}: {len(done)} of"
                    f" {len(expected)} recordings done"
                )
            if stall_after is not None and written >= stall_after:
                log(f"stalling after {written} batches, as asked")
                while True:
                    time.sleep(3600)
        if differing:
            log(f"{differing} of {redecoded} recordings decoded again came out differently")
        wall_s, vram = time.monotonic() - started, model.vram()
        # The GPU once more, now that this run has stopped working it: a load that arrived
        # while it ran spoils its times as surely as one that was there at the start.
        after, busy = None, list(session.busy_gpu)
        if gpu_after is not None:
            model.close()
            after, at_end = gpu_after()
            busy += [f"at the end: {reason}" for reason in at_end]
        return save(
            "complete",
            outcome="complete",
            ended=_now(),
            done_after=len(done),
            redecoded=redecoded,
            redecoded_differing=differing,
            wall_s=wall_s,
            vram=vram,
            gpu_after=after,
            busy_gpu=busy,
        )
    except BaseException as exc:
        outcome = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        save(outcome=outcome, ended=_now(), done_after=len(done), wall_s=time.monotonic() - started)
        raise
    finally:
        store.close()
        model.close()


# --- A whole run ------------------------------------------------------------------------


class GpuBusy(RunError):
    """Something else holds the GPU's memory or its compute. Yours to clear."""


@dataclass(frozen=True)
class RunOptions:
    """What `asr-eval run` was asked for."""

    model: str
    slices: tuple[str, ...]
    split: Split = "dev"
    limit: int | None = None
    lang: Lang = "forced"
    variant: str | None = None  # a named decoding variant
    experiment: bool = False
    scratch: bool = False
    tag: str | None = None
    fresh: bool = False  # a scratch run only: throw away what it has and start again
    batch_size: int | None = None  # in place of the model's own; never on a full run
    allow_busy_gpu: bool = False  # a scratch run only: start though the GPU is busy


ModelFactory = Callable[..., AsrModel]
# Returns what was seen on the GPU, and the reasons not to start (empty: go ahead).
GpuCheck = Callable[[], tuple[GpuBefore, list[str]]]


@contextmanager
def gpu_lock(data_dir: Path) -> Iterator[None]:
    """One GPU run at a time on this machine: a second would spoil both runs' timings."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / ".gpu.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GpuBusy("another asr-eval GPU run is in progress on this machine") from None
        yield


def run_asr(
    options: RunOptions,
    *,
    slices_config: SlicesConfig,
    models_config: ModelsConfig,
    metrics_config: MetricsConfig,
    data_dir: Path,
    manifests_dir: Path,
    results_dir: Path,
    repo: Path,
    today: date,
    log: Log,
    factory: ModelFactory,
    versions: Mapping[str, str],
    backend_config: Mapping[str, str] | None = None,
    gpu_check: GpuCheck | None = None,
    gpu_after: GpuCheck | None = None,
    stall_after: int | None = None,
) -> tuple[Path, RunRecord]:
    """Everything `asr-eval run` does, in the order that fails fastest.

    Manifests, the test-split guard, the git state, every audio file's header and the batch
    plan come first; only then the GPU is checked and the model loaded. A run that is
    already complete is found before the model is built: building a pinned model hashes
    its files, gigabytes of them, and a finished run needs none of that.

    A new run's folder is made once the GPU has been checked. A command that another GPU
    run locks out has seen nothing and leaves nothing. One that finds the GPU busy leaves a
    refused session in `run.json`, with what the check saw.
    """
    from asr_eval.scoring import require_frozen  # scoring imports this module

    try:
        spec = models_config.model(options.model)
        decoding = models_config.decoding_for(options.variant)
    except KeyError as exc:
        raise RunError(str(exc.args[0])) from exc
    if options.lang not in ("forced", "auto"):
        raise RunError(f"--lang is forced or auto, not {options.lang!r}")
    if options.batch_size is not None:
        kind = kind_of(
            spec,
            limit=options.limit,
            variant=options.variant,
            experiment=options.experiment,
            scratch=options.scratch,
        )
        if kind == "full":
            raise RunError(
                "a full run uses the batch size in configs/models.yaml, so that every full run"
                " of a model is decoded the same way: add --experiment, --scratch or a --limit,"
                " or change the config"
            )
        spec = spec.model_copy(update={"batch_size": options.batch_size})
    works = gather(
        slices_config,
        options.slices,
        options.split,
        limit=options.limit,
        report=load_report(manifests_dir),
        data_dir=data_dir,
        manifests_dir=manifests_dir,
        log=log,
    )
    require_frozen(options.split, (work.spec.language for work in works), metrics_config)
    identity = identity_for(
        options.model,
        spec,
        works,
        split=options.split,
        lang=options.lang,
        decoding=decoding,
        variant=options.variant,
        versions=versions,
        seed=slices_config.seed,
        limit=options.limit,
        tag=options.tag,
        experiment=options.experiment,
        scratch=options.scratch,
        backend_config=backend_config,
    )
    git = git_state(repo)
    if identity.kind != "scratch" and git.dirty:
        raise RunError(
            f"uncommitted changes under {', '.join(CODE_PATHS)}: commit them first. A run"
            f" kept in results/{ROOTS[identity.kind]}/ records the commit it ran on."
        )
    if stall_after is not None and identity.kind != "scratch":
        raise RunError("the stall hook is for scratch runs only")
    if options.variant and options.split == "test":
        raise RunError(
            f"the decoding variant {options.variant!r} is measured on dev only: every system"
            " decodes test the same way"
        )
    if options.allow_busy_gpu and identity.kind != "scratch":
        raise RunError(
            f"--allow-busy-gpu is for scratch runs only: a run kept in results/"
            f"{ROOTS[identity.kind]}/ has its speed quoted, so it starts on a quiet GPU or"
            " not at all. Free the GPU, or add --scratch."
        )
    if options.fresh:
        if identity.kind != "scratch":
            raise RunError(
                "--fresh throws a run's hypotheses away, so it is for scratch runs only:"
                f" this one would be kept in results/{ROOTS[identity.kind]}/"
            )
        stale = find_same(results_dir, identity)
        if stale is not None:
            # Under the run's own lock: a run that another process is writing is not removed.
            store = HypStore(stale / HYPS_FILE)
            store.lock()
            try:
                shutil.rmtree(stale)
            finally:
                store.close()
            log(f"--fresh: removed the scratch run {stale.name}")
    texts = {utt.id: utt.ref_text for work in works for utt in work.utterances}
    existing = find_same(results_dir, identity)
    if existing is None:
        refuse_rivals(results_dir, identity)
    else:
        record = read_record(existing)
        if record.status == "complete":
            log(f"{len(works)} slices, {len(texts)} recordings")
            log(f"run {record.run_id}: found in {existing.parent.name}/, status {record.status}")
            check_complete(existing, record, set(texts), log)
            return existing, record
    model = factory(
        options.model, spec, models_config, decoding, texts=texts, models_dir=data_dir / "models"
    )
    recordings = recordings_of(
        works,
        data_dir,
        max_audio_s=model.max_audio_s,
        tolerance_s=slices_config.rules.duration_tolerance_s,
    )
    batches = plan_batches(recordings, spec.batch_size)
    hours = sum(recording.duration_s for recording in recordings) / 3600
    log(
        f"{len(works)} slices, {len(recordings)} recordings ({hours:.2f} h),"
        f" {len(batches)} batches of up to {spec.batch_size}"
    )
    if gpu_check is None:
        run_dir, record = open_run(results_dir, identity, today=today, log=log)
        record = transcribe(
            run_dir, record, model, batches, git=git, gpu_before=None, log=log,
            stall_after=stall_after,
        )  # fmt: skip
        return run_dir, record
    with gpu_lock(data_dir):
        gpu_before, reasons = gpu_check()
        run_dir, record = open_run(results_dir, identity, today=today, log=log)
        if reasons and not options.allow_busy_gpu:
            record_refusal(run_dir, record, git=git, gpu_before=gpu_before, reasons=reasons)
            log(f"run {record.run_id}: not started. What the GPU check saw is in its {RUN_FILE}")
            raise GpuBusy("; ".join(reasons))
        if reasons:
            log("going ahead on a busy GPU, as asked: this run's speed figures are not for quoting")
        record = transcribe(
            run_dir, record, model, batches, git=git, gpu_before=gpu_before, log=log,
            stall_after=stall_after, busy_at_start=reasons, gpu_after=gpu_after,
        )  # fmt: skip
    return run_dir, record
