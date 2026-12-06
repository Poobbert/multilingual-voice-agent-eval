"""`asr-eval data build` and `asr-eval data check`: from raw data to checked slice manifests.

For each source, the build:
1. loads every utterance of every split from the raw metadata;
2. asserts unique IDs and speaker-disjoint splits, plus any extra keys (ASCEND:
   conversations). FLEURS has no speaker IDs, so its check is skipped and logged;
3. per slice and split, excludes empty references and out-of-bounds durations (counted),
   and caps dev and test at `rules.cap`, stratified by speaker (FLEURS: by sentence).
   Comparability slices keep the published split whole: no cap and no duration exclusion;
4. lets test decide the status: reported (the reporting minimum met), insufficient,
   comparability, or supplement;
5. caches dev and test audio of every slice but the insufficient ones, verifies every file,
   drops and logs the ones that fail, and re-checks the thresholds;
6. writes the full manifests (data/manifests/, with transcripts), the committed ID lists
   (manifests/slices/) and the build report (manifests/build_report.json).

Train manifests are written in full, with no cap and no audio yet: caching it is left to
training-data preparation, which is planned.
"""

import importlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from rich.console import Console
from rich.table import Table

from asr_eval.config import AccentMap, Rules, SlicesConfig, SliceSpec
from asr_eval.data.audio import (
    BYTES_PER_SECOND,
    CacheJob,
    CacheStats,
    audio_problems,
    cache_audio,
    ffmpeg_version,
    is_cached,
)
from asr_eval.data.download import Log
from asr_eval.data.manifest import (
    EVAL_SPLITS,
    SPLITS,
    Record,
    Split,
    Utterance,
    dump_json,
    format_id_list,
    id_list_body,
    read_jsonl,
    sha256_text,
    write_jsonl,
    write_text_atomic,
)
from asr_eval.data.source import SourceAdapter
from asr_eval.data.splits import (
    Counts,
    OverlapError,
    assert_disjoint,
    count,
    meets_thresholds,
    stratified_cap,
)
from asr_eval.diskspace import DEFAULT_GUARD, SpaceGuard

REPORT_VERSION = 1
EXCLUSIONS = ("empty_reference", "too_short", "too_long")
ADAPTERS = {
    "fleurs": "asr_eval.data.fleurs:FleursAdapter",
    "ascend": "asr_eval.data.ascend:AscendAdapter",
    "openslr": "asr_eval.data.openslr_latam:OpenSlrAdapter",
    "common_voice": "asr_eval.data.common_voice:CommonVoiceAdapter",
    "speech_massive": "asr_eval.data.speech_massive:SpeechMassiveAdapter",
    "slurp": "asr_eval.data.slurp:SlurpAdapter",
}


class BuildError(RuntimeError):
    """The data breaks a rule the build asserts (overlapping splits, a failed priority slice)."""


def adapter_class(source: str) -> type[SourceAdapter]:
    module, _, name = ADAPTERS[source].partition(":")
    return getattr(importlib.import_module(module), name)


def make_adapter(
    source: str,
    config: SlicesConfig,
    accent_map: AccentMap,
    raw_dir: Path,
    log: Log,
    *,
    locales: Sequence[str] | None = None,
) -> SourceAdapter:
    """An adapter; `locales` narrows Common Voice to some of its configured locales."""
    cls = adapter_class(source)
    if source == "common_voice":
        return cls(config, raw_dir, log, accent_map=accent_map, locales=locales)  # type: ignore[call-arg]
    return cls(config, raw_dir, log)


# --- Paths ------------------------------------------------------------------------------


def report_path(manifests_dir: Path) -> Path:
    return manifests_dir / "build_report.json"


def full_manifest_path(data_dir: Path, slice_name: str, split: Split) -> Path:
    return data_dir / "manifests" / slice_name / f"{split}.jsonl"


def id_list_path(manifests_dir: Path, slice_name: str, split: Split) -> Path:
    return manifests_dir / "slices" / slice_name / f"{split}.tsv"


# --- Selection (pure) -------------------------------------------------------------------


def exclusion_reason(record: Record, rules: Rules) -> str | None:
    if not record.ref_text.strip():
        return "empty_reference"
    if record.duration_s < rules.min_duration_s:
        return "too_short"
    if record.duration_s > rules.max_duration_s:
        return "too_long"
    return None


@dataclass
class SplitSelection:
    pool: int  # the slice's utterances in this split, before anything is excluded
    excluded: dict[str, int]  # reason -> count
    capped_from: int | None  # how many were eligible, when the cap applied
    records: list[Record]
    bad_audio: dict[str, str] = field(default_factory=dict)  # utterance ID -> problem


@dataclass
class SliceBuild:
    spec: SliceSpec
    splits: dict[Split, SplitSelection]
    status: str = "pending"  # reported | insufficient | comparability | supplement
    reason: str | None = None  # why a slice is insufficient


def stratum_of(adapter: type[SourceAdapter]) -> Callable[[Record], str]:
    if adapter.has_speakers:
        return lambda record: str(record.speaker_id)
    key = adapter.sentence_key
    if key is None:
        raise ValueError(f"{adapter.source}: without speaker IDs, set sentence_key")
    return lambda record: str(record.meta[key])


def counts_of(records: Sequence[Record], adapter: type[SourceAdapter]) -> Counts:
    key = adapter.sentence_key
    return count(
        [record.duration_s for record in records],
        [record.speaker_id for record in records],
        [str(record.meta[key]) for record in records] if key else None,
    )


def select_split(
    members: Sequence[Record],
    split: Split,
    *,
    spec: SliceSpec,
    rules: Rules,
    seed: int,
    adapter: type[SourceAdapter],
) -> SplitSelection:
    pool = [record for record in members if record.split == split]
    excluded = dict.fromkeys(EXCLUSIONS, 0)
    eligible = []
    whole = spec.role == "comparability"  # keep the published split whole
    for record in pool:
        reason = exclusion_reason(record, rules)
        if whole and reason in ("too_short", "too_long"):
            reason = None
        if reason is None:
            eligible.append(record)
        else:
            excluded[reason] += 1
    capped_from = None
    if not whole and adapter.capped and split in EVAL_SPLITS and len(eligible) > rules.cap:
        capped_from = len(eligible)
        eligible = stratified_cap(
            eligible,
            rules.cap,
            stratum=stratum_of(adapter),
            key=lambda record: record.id,
            seed=seed,
            namespace=f"{spec.name}/{split}",
        )
    return SplitSelection(len(pool), excluded, capped_from, eligible)


def decide_status(build: SliceBuild, rules: Rules, adapter: type[SourceAdapter]) -> None:
    """Test decides: reported at the reporting minimum; comparability slices are exempt."""
    if build.spec.role in ("comparability", "supplement"):
        build.status, build.reason = build.spec.role, None
        return
    test = build.splits.get("test")
    if test is None or not test.records:
        build.status, build.reason = "insufficient", "no test utterances"
        return
    counts = counts_of(test.records, adapter)
    if meets_thresholds(counts, rules):
        build.status, build.reason = "reported", None
        return
    speakers = "unknown" if counts.speakers is None else counts.speakers
    build.status = "insufficient"
    build.reason = (
        f"test has {counts.utterances} utterances and {speakers} speakers;"
        f" the reporting minimum is {rules.min_utterances} and {rules.min_speakers}"
    )


class _HasSpeaker(Protocol):
    split: Split
    speaker_id: str | None
    meta: Mapping[str, object]


def speaker_scopes(
    items: Iterable[_HasSpeaker], adapter: type[SourceAdapter]
) -> dict[str, dict[Split, set[str]]]:
    """Speakers per split, within each separately split dataset of the source (its scope)."""
    scopes: dict[str, dict[Split, set[str]]] = defaultdict(lambda: defaultdict(set))
    for item in items:
        if item.speaker_id is None:
            continue
        scope = str(item.meta[adapter.scope_key]) if adapter.scope_key else ""
        scopes[scope][item.split].add(item.speaker_id)
    return scopes


def cross_scope_speakers(scopes: Mapping[str, Mapping[Split, set[str]]]) -> set[str]:
    """Speakers in train of one scope and in dev or test of another: never to be trained on."""
    shared = set()
    for scope, by_split in scopes.items():
        held_out = set().union(*(s.get("dev", set()) | s.get("test", set())
                                 for other, s in scopes.items() if other != scope))  # fmt: skip
        shared |= by_split.get("train", set()) & held_out
    return shared


def check_disjoint(records: Sequence[Record], adapter: type[SourceAdapter]) -> list[str]:
    """Assert disjoint splits; return the log lines that say what was checked."""
    notes = []
    in_train = sum(1 for record in records if record.split == "train")
    if adapter.evaluation_only and in_train:
        raise BuildError(
            f"{adapter.source} is evaluation-only, but {in_train} of its records"
            " are in a train split"
        )
    if adapter.shared_speakers:
        if not adapter.evaluation_only:
            raise BuildError(
                f"{adapter.source}: only an evaluation-only source may share speakers between"
                " dev and test"
            )
        scopes = speaker_scopes(records, adapter)
        shared = sum(len(s.get("dev", set()) & s.get("test", set())) for s in scopes.values())
        notes.append(
            f"speaker disjointness is not asserted: dev is carved out of the test split by"
            f" request, so {shared} speakers are in both dev and test; the source is"
            " evaluation-only and never training data"
        )
    elif adapter.has_speakers:
        missing = next((r.id for r in records if r.speaker_id is None), None)
        if missing is not None:
            raise BuildError(f"{missing}: no speaker ID")
        scopes = speaker_scopes(records, adapter)
        for scope, by_split in sorted(scopes.items()):
            assert_disjoint(" ".join(filter(None, [adapter.source, scope, "speakers"])), by_split)
        if adapter.scope_key:
            sizes = "; ".join(f"{scope}: {_split_sizes(s)}" for scope, s in sorted(scopes.items()))
            notes.append(
                f"speakers are disjoint across splits within each {adapter.scope_key} ({sizes})"
            )
            shared = cross_scope_speakers(scopes)
            if shared:
                notes.append(
                    f"{len(shared)} speakers are in one {adapter.scope_key}'s train split and"
                    " another's dev or test split; they must be dropped from any training data"
                )
        else:
            notes.append(f"speakers are disjoint across splits ({_split_sizes(scopes[''])})")
    else:
        notes.append(
            "speaker disjointness can't be checked: the source has no speaker IDs"
            " (it is evaluation-only)"
        )
    for key in adapter.disjoint_keys:
        by_key: dict[Split, set[str]] = defaultdict(set)
        for record in records:
            by_key[record.split].add(str(record.meta[key]))
        assert_disjoint(f"{adapter.source} {key}s", by_key)
        notes.append(f"{key}s are disjoint across splits ({_split_sizes(by_key)})")
    return notes


def _split_sizes(by_split: Mapping[Split, set[str]]) -> str:
    return ", ".join(f"{split} {len(by_split.get(split, ()))}" for split in SPLITS)


# --- Building ---------------------------------------------------------------------------


@dataclass
class SourceBuild:
    source: str
    adapter: type[SourceAdapter]
    slices: list[SliceBuild]
    checks: list[str]
    notes: list[str]
    provenance: dict[str, object]
    split_tables: dict[str, str] = field(default_factory=dict)
    audio: dict[str, int] = field(default_factory=dict)
    tables: list[dict[str, object]] = field(default_factory=list)


def plan_source(adapter: SourceAdapter, log: Log) -> tuple[SourceBuild, list[Record]]:
    """Steps 1–4: load, check, select and decide each slice's status. No audio yet."""
    config = adapter.config
    records = adapter.load()
    dupes = [utt_id for utt_id, n in Counter(r.id for r in records).items() if n > 1]
    if dupes:
        raise BuildError(f"{adapter.source}: duplicate utterance IDs, e.g. {dupes[:3]}")
    try:
        checks = check_disjoint(records, type(adapter))
    except OverlapError as exc:
        raise BuildError(str(exc)) from exc
    slices = []
    for spec in config.slices_for(adapter.source):
        if not adapter.wants(spec):
            continue
        members = adapter.select(spec, records)
        splits = {
            split: select_split(
                members,
                split,
                spec=spec,
                rules=config.rules,
                seed=config.seed,
                adapter=type(adapter),
            )
            for split in SPLITS
        }
        build = SliceBuild(spec, splits)
        decide_status(build, config.rules, type(adapter))
        slices.append(build)
    for check in checks:
        log(f"{adapter.source}: {check}")
    source_build = SourceBuild(
        adapter.source,
        type(adapter),
        slices,
        checks,
        list(adapter.notes),
        adapter.provenance(),
        adapter.split_tables(),
        tables=adapter.report_tables(),
    )
    return source_build, records


def eval_records(source_build: SourceBuild) -> dict[str, Record]:
    """Dev and test records of every slice but the insufficient ones: these need audio."""
    needed: dict[str, Record] = {}
    for build in source_build.slices:
        if build.status != "insufficient":
            for split in EVAL_SPLITS:
                for record in build.splits[split].records:
                    needed[record.id] = record
    return needed


def cache_source_audio(
    adapter: SourceAdapter,
    records: Mapping[str, Record],
    *,
    data_dir: Path,
    workers: int,
    log: Log,
    guard: SpaceGuard = DEFAULT_GUARD,
) -> CacheStats:
    missing = [r for r in records.values() if not is_cached(data_dir / r.audio_path)]
    log(f"{adapter.source}: {len(records) - len(missing)} files cached, {len(missing)} to decode")
    if not missing:
        return CacheStats()
    need = int(sum(r.duration_s for r in missing) * BYTES_PER_SECOND)
    log(guard.require(need, data_dir, f"caching {len(missing)} {adapter.source} files"))
    started = time.monotonic()
    last = [started]

    def progress(stats: CacheStats) -> None:
        done = stats.decoded + len(stats.failed)
        now = time.monotonic()
        if now - last[0] >= 30 or done == len(missing):
            last[0] = now
            rate = done / max(now - started, 1e-9)
            left = (len(missing) - done) / rate / 60 if rate else float("inf")
            log(
                f"{adapter.source}: decoded {done}/{len(missing)} ({rate:.0f}/s,"
                f" about {left:.0f} min left)"
            )

    jobs = (
        CacheJob(record.id, data_dir / record.audio_path, raw)
        for record, raw in adapter.raw_audio(missing)
    )
    stats = cache_audio(jobs, workers=workers, on_done=progress)
    for utt_id, error in sorted(stats.failed.items()):
        log(f"{adapter.source}: could not decode {utt_id}: {error}")
    return stats


def verify_audio(
    source_build: SourceBuild, *, data_dir: Path, rules: Rules, log: Log, adapter: SourceAdapter
) -> None:
    """Drop utterances whose cached audio fails a check, then re-decide each status."""
    problems = audio_problems(
        (
            (record.id, data_dir / record.audio_path, record.duration_s)
            for record in eval_records(source_build).values()
        ),
        tolerance_s=rules.duration_tolerance_s,
    )
    for utt_id, problem in sorted(problems.items()):
        log(f"{source_build.source}: dropping {utt_id}: audio {problem}")
    for build in source_build.slices:
        for split in EVAL_SPLITS:
            selection = build.splits[split]
            bad = {r.id: problems[r.id] for r in selection.records if r.id in problems}
            if bad:
                selection.bad_audio.update(bad)
                selection.records = [r for r in selection.records if r.id not in bad]
        if build.status != "comparability":
            decide_status(build, rules, type(adapter))


def split_entry(
    selection: SplitSelection, adapter: type[SourceAdapter], rules: Rules
) -> dict[str, object]:
    counts = counts_of(selection.records, adapter)
    return {
        "pool": selection.pool,
        "excluded": dict(selection.excluded),
        "bad_audio": len(selection.bad_audio),
        "capped_from": selection.capped_from,
        "utterances": counts.utterances,
        "speakers": counts.speakers,
        "sentences": counts.sentences,
        # Unrounded, so hours and means are rounded once, when rendered.
        "seconds": counts.seconds,
        "meets_thresholds": meets_thresholds(counts, rules),
    }


def write_source(
    source_build: SourceBuild,
    adapter: type[SourceAdapter],
    config: SlicesConfig,
    *,
    data_dir: Path,
    manifests_dir: Path,
) -> dict[str, dict[str, object]]:
    """Write the manifests and return the report entries of this source's slices."""
    entries = {}
    for build in source_build.slices:
        spec = build.spec
        for split in SPLITS:  # clear what an earlier build left
            full_manifest_path(data_dir, spec.name, split).unlink(missing_ok=True)
            id_list_path(manifests_dir, spec.name, split).unlink(missing_ok=True)
        split_entries: dict[str, object] = {}
        for split in SPLITS:
            selection = build.splits[split]
            if not selection.pool:
                continue
            entry = split_entry(selection, adapter, config.rules)
            utts = [
                Utterance.from_record(
                    r, slice=spec.name, language=spec.language, locale=spec.locale
                )
                for r in selection.records
            ]
            if utts and (split == "train" or build.status != "insufficient"):
                write_jsonl(full_manifest_path(data_dir, spec.name, split), utts)
            if utts and split in EVAL_SPLITS and build.status != "insufficient":
                listed = id_list(utts, adapter, config)
                entry["sha256"] = listed.sha256
                if not spec.withheld:  # a withheld list stays local: only its checksum is kept
                    path = id_list_path(manifests_dir, spec.name, split)
                    write_text_atomic(path, listed.text)
                    entry["manifest"] = path.relative_to(manifests_dir.parent).as_posix()
            split_entries[split] = entry
        entries[spec.name] = {
            "source": spec.source,
            "role": spec.role,
            "priority": spec.priority,
            "language": spec.language,
            "locale": spec.locale,
            "metric": spec.metric,
            "status": build.status,
            "reason": build.reason,
            "note": spec.note,
            "withheld": spec.withheld,
            "splits": split_entries,
        }
    return entries


def list_notice(adapter: type[SourceAdapter], config: SlicesConfig) -> str | None:
    """The license and attribution line for a source whose committed lists must carry one."""
    if not adapter.mark_lists:
        return None
    attribution = getattr(config.sources, adapter.source)
    return (
        f"Recording IDs and durations from {adapter.source}. License: {attribution.license}."
        f" Attribution: {attribution.citation}"
    )


@dataclass(frozen=True)
class IdList:
    """A slice's ID list as the build writes it, and the manifest hash that names it."""

    text: str  # the committed file: a license line where the source needs one, then the list
    sha256: str  # the manifest hash: of the header and the recording lines, never that line


def id_list(
    utterances: Sequence[Utterance], adapter: type[SourceAdapter], config: SlicesConfig
) -> IdList:
    """A slice's ID list and its manifest hash. Nothing else makes either.

    The build writes the text and records the hash; the check, every run and every score
    make both again from the local manifest and compare. The hash is in each run's
    identity, so it covers what a run was made on and nothing else: the license line is
    left out of it (`id_list_body`), and rewording a license or a citation in
    `configs/slices.yaml` changes the committed lists and no run.
    """
    text = format_id_list(
        utterances, include_speakers=adapter.speakers_in_git, notice=list_notice(adapter, config)
    )
    return IdList(text, sha256_text(id_list_body(text)))


def load_report(manifests_dir: Path) -> dict[str, object]:
    path = report_path(manifests_dir)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def report_split(report: Mapping[str, object], name: str, split: str) -> Mapping[str, object]:
    """What the build report says about one split of a slice; empty when it says nothing.

    The one place that walks `slices`, the slice, `splits`, the split. A report that is not
    there, a slice that was never built and a split it does not have all read as nothing.
    """
    node: object = report
    for key in ("slices", name, "splits", split):
        node = node.get(key) if isinstance(node, Mapping) else None
    return node if isinstance(node, Mapping) else {}


def build(
    adapters: Sequence[SourceAdapter],
    config: SlicesConfig,
    *,
    data_dir: Path,
    manifests_dir: Path,
    workers: int = 12,
    audio: bool = True,
    limit: int | None = None,
    log: Log = print,
    guard: SpaceGuard = DEFAULT_GUARD,
) -> list[SourceBuild]:
    """Build each source. `audio=False` and `limit` are dry runs: nothing is written."""
    results = []
    for adapter in adapters:
        source_build, _ = plan_source(adapter, log)
        results.append(source_build)
        for item in source_build.slices:
            if item.status == "insufficient":
                log(f"{adapter.source}: {item.spec.name} is insufficient: {item.reason}")
        if not audio:
            continue
        needed = eval_records(source_build)
        if limit is not None:
            sample = dict(list(needed.items())[:limit])
            started = time.monotonic()
            stats = cache_source_audio(
                adapter, sample, data_dir=data_dir, workers=workers, log=log, guard=guard
            )
            elapsed = time.monotonic() - started
            log(
                f"{adapter.source}: timing run decoded {stats.decoded} files in {elapsed:.1f} s;"
                f" {len(needed)} files are needed in all"
            )
            continue
        stats = cache_source_audio(
            adapter, needed, data_dir=data_dir, workers=workers, log=log, guard=guard
        )
        verify_audio(source_build, data_dir=data_dir, rules=config.rules, log=log, adapter=adapter)
        source_build.audio = {"needed": len(needed), "decoded_now": stats.decoded}
        priority_failures = [
            b.spec.name for b in source_build.slices if b.spec.priority and b.status != "reported"
        ]
        if priority_failures:
            raise BuildError(f"priority slices can't be reported: {priority_failures}")
    if audio and limit is None:
        write_report(results, config, data_dir=data_dir, manifests_dir=manifests_dir)
    return results


def write_report(
    results: Sequence[SourceBuild],
    config: SlicesConfig,
    *,
    data_dir: Path,
    manifests_dir: Path,
) -> None:
    """Write manifests, and merge these sources into the build report (others are kept)."""
    report = load_report(manifests_dir)
    sources = dict(report.get("sources", {}))  # type: ignore[arg-type]
    slices = dict(report.get("slices", {}))  # type: ignore[arg-type]
    requests = report.get("requests")  # written by `data requests`; a build keeps it
    built = {spec.name for result in results for spec in (b.spec for b in result.slices)}
    slices = {name: entry for name, entry in slices.items() if name not in built}
    for result in results:
        slices.update(
            write_source(
                result, result.adapter, config, data_dir=data_dir, manifests_dir=manifests_dir
            )
        )
        attribution = getattr(config.sources, result.source)
        sources[result.source] = {
            "checks": result.checks,
            "notes": result.notes,
            "provenance": result.provenance,
            "license": attribution.license,
            "citation": attribution.citation,
            "tables": result.tables,
        }
        for name, text in result.split_tables.items():
            write_text_atomic(manifests_dir / "splits" / name, text)
    order = [spec.name for spec in config.slices if spec.name in slices]
    report = {
        "version": REPORT_VERSION,
        "slice_order": order,  # config order; JSON keys are sorted
        "seed": config.seed,
        "rules": config.rules.model_dump(),
        "ffmpeg": ffmpeg_version(),
        "sources": dict(sorted(sources.items())),
        "slices": {name: slices[name] for name in order},
    }
    if requests is not None:
        report["requests"] = requests
    write_text_atomic(report_path(manifests_dir), dump_json(report))


def render(results: Sequence[SourceBuild], console: Console) -> None:
    table = Table(title="asr-eval data build")
    for column in ("Slice", "Status", "Test utts", "Test spk", "Test h", "Dev utts", "Train h"):
        table.add_column(column)
    for result in results:
        for build in result.slices:
            test = counts_of(build.splits["test"].records, result.adapter)
            dev = counts_of(build.splits["dev"].records, result.adapter)
            train = counts_of(build.splits["train"].records, result.adapter)
            speakers = "–" if test.speakers is None else str(test.speakers)
            table.add_row(
                build.spec.name,
                build.status,
                str(test.utterances),
                speakers,
                f"{test.hours:.2f}",
                str(dev.utterances),
                f"{train.hours:.2f}",
            )
    console.print(table)


# --- Checking ---------------------------------------------------------------------------


def check(
    config: SlicesConfig,
    *,
    data_dir: Path,
    manifests_dir: Path,
    sources: Sequence[str] | None = None,
    log: Log = print,
    adapters: Mapping[str, type[SourceAdapter]] | None = None,
) -> list[str]:
    """Re-check the built manifests against every integrity rule; return problems."""
    report = load_report(manifests_dir)
    if not report:
        return [f"no build report at {report_path(manifests_dir)}; run asr-eval data build"]
    entries: Mapping[str, Mapping[str, object]] = report["slices"]  # type: ignore[assignment]
    built_sources = sorted({str(e["source"]) for e in entries.values()})
    problems: list[str] = []
    for source in sources or built_sources:
        adapter = adapters[source] if adapters else adapter_class(source)
        problems += check_source(
            adapter, config, entries, data_dir=data_dir, manifests_dir=manifests_dir, log=log
        )
    return problems


def check_source(
    adapter: type[SourceAdapter],
    config: SlicesConfig,
    entries: Mapping[str, Mapping[str, object]],
    *,
    data_dir: Path,
    manifests_dir: Path,
    log: Log,
) -> list[str]:
    source = adapter.source
    rules = config.rules
    problems: list[str] = []
    utterances: list[Utterance] = []
    keys: dict[str, dict[Split, set[str]]] = {
        key: defaultdict(set) for key in adapter.disjoint_keys
    }
    audio_items: list[tuple[str, Path, float]] = []  # (label, cached file, expected seconds)
    for spec in config.slices_for(source):
        entry = entries.get(spec.name)
        if entry is None:
            problems.append(f"{spec.name}: not built")
            continue
        split_entries: Mapping[str, Mapping[str, object]] = entry["splits"]  # type: ignore[assignment]
        for split in SPLITS:
            path = full_manifest_path(data_dir, spec.name, split)
            split_entry_ = split_entries.get(split)
            listed = split_entry_ is not None and "sha256" in split_entry_
            if not path.exists():
                if listed or (split == "train" and split_entry_ and split_entry_["utterances"]):
                    problems.append(f"{spec.name}/{split}: full manifest missing: {path}")
                continue
            try:
                utts = read_jsonl(path)  # validates the schema: no empty references
            except ValueError as exc:
                problems.append(f"{spec.name}/{split}: invalid manifest: {exc}")
                continue
            problems += _check_utterances(
                spec.name, split, utts, adapter, rules, whole=spec.role == "comparability"
            )
            utterances += utts
            for utt in utts:
                for key in adapter.disjoint_keys:
                    keys[key][split].add(str(utt.meta[key]))
            if split in EVAL_SPLITS and listed:
                made = id_list(utts, adapter, config)
                tsv = id_list_path(manifests_dir, spec.name, split)
                committed = tsv.read_text(encoding="utf-8") if tsv.is_file() else None
                if spec.withheld:
                    if tsv.exists():
                        problems.append(
                            f"{spec.name}/{split}: {tsv} is a withheld list and must not be in"
                            " manifests/"
                        )
                elif committed is None or id_list_body(committed) != id_list_body(made.text):
                    problems.append(f"{spec.name}/{split}: {tsv} doesn't match the full manifest")
                elif committed != made.text:
                    # The same recordings under another license line: no run is touched by
                    # it, but the list must carry the line the config gives.
                    problems.append(
                        f"{spec.name}/{split}: the license line of {tsv} is not the one"
                        " configs/slices.yaml gives now; rebuild to rewrite it"
                    )
                if split_entry_ is not None and split_entry_.get("sha256") != made.sha256:
                    problems.append(f"{spec.name}/{split}: manifest hash differs from the report")
                for utt in utts:
                    label = f"{spec.name}/{split}: {utt.id}"
                    audio_items.append((label, data_dir / utt.audio_path, utt.duration_s))
    bad_audio = audio_problems(audio_items, tolerance_s=rules.duration_tolerance_s)
    problems += [f"{label}: audio {problem}" for label, problem in sorted(bad_audio.items())]
    n_audio = len(audio_items)
    if adapter.evaluation_only and any(utt.split == "train" for utt in utterances):
        problems.append(f"{source} is evaluation-only but has train utterances")
    if adapter.shared_speakers:
        log(
            f"{source}: speaker disjointness skipped: dev is carved out of the test split by"
            " request (evaluation-only)"
        )
    elif adapter.has_speakers:
        for scope, by_split in sorted(speaker_scopes(utterances, adapter).items()):
            problems += _overlap_problems(
                " ".join(filter(None, [source, scope, "speakers"])), by_split
            )
    else:
        log(f"{source}: speaker disjointness skipped: no speaker IDs (evaluation-only)")
    for key, by_split in keys.items():
        problems += _overlap_problems(f"{source} {key}s", by_split)
    log(f"{source}: checked manifests and {n_audio} audio files: {len(problems)} problems")
    return problems


def _check_utterances(
    name: str,
    split: Split,
    utts: Sequence[Utterance],
    adapter: type[SourceAdapter],
    rules: Rules,
    *,
    whole: bool = False,  # a comparability slice: the duration bounds don't apply
) -> list[str]:
    problems = []
    dupes = [utt_id for utt_id, n in Counter(u.id for u in utts).items() if n > 1]
    if dupes:
        problems.append(f"{name}/{split}: duplicate IDs, e.g. {dupes[:3]}")
    for utt in utts:
        if utt.split != split or utt.slice != name:
            problems.append(f"{name}/{split}: {utt.id} says {utt.slice}/{utt.split}")
        if not whole and not rules.duration_ok(utt.duration_s):
            problems.append(
                f"{name}/{split}: {utt.id} lasts {utt.duration_s} s, outside the duration bounds"
            )
        if adapter.has_speakers and utt.speaker_id is None:
            problems.append(f"{name}/{split}: {utt.id} has no speaker ID")
        if not adapter.has_speakers and utt.speaker_id is not None:
            problems.append(f"{name}/{split}: {utt.id} has a speaker ID, but the source has none")
    return problems


def _overlap_problems(what: str, by_split: Mapping[Split, set[str]]) -> list[str]:
    try:
        assert_disjoint(what, by_split)
    except OverlapError as exc:
        return [str(exc)]
    return []
