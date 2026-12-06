"""Transcripts made outside the harness, scored against the same manifests.

`asr-eval import-hyps` is how any black-box system comes in, and the planned on-device
runs. The file is JSON lines, one object per recording:

    {"id": "<recording ID>", "text": "<what the system wrote>"}

with two optional keys, `detected` (a language) and `latency_s` (seconds). Anything else in
a line is refused, so a typo can't pass for data. The transcripts are stored exactly as
given and scored by the code that scores a harness run.
"""

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from datetime import date
from pathlib import Path

from asr_eval.config import MetricsConfig, ModelsConfig, SlicesConfig, valid_model_name
from asr_eval.data.build import load_report
from asr_eval.data.manifest import Split, write_text_atomic
from asr_eval.runner import CODE_PATHS, GitState, Log, gather, new_record, refuse_rivals
from asr_eval.runs import (
    HYPS_FILE,
    ROOTS,
    HypLine,
    Identity,
    ImportedSource,
    Kind,
    Lang,
    ModelRef,
    RunError,
    RunRecord,
    SliceRef,
    Totals,
    find_same,
    read_record,
    write_record,
)
from asr_eval.scoring import require_frozen

KEYS = frozenset({"id", "text", "detected", "latency_s"})
META_LIMIT_BYTES = 16 * 1024
# A recording ID is "<source>/<native id>". `--meta` goes into a committed run.json, and no
# recording ID belongs there, wherever in a string it stands: after other words, in a list
# written out as text. A slice name can hold a source's name too (zh-en/ascend/en), but
# there it follows a language and a slash, and a slice name is no recording.
_RECORDING_ID = re.compile(
    r"(?<![\w/-])(fleurs|openslr|common_voice|ascend|speech-massive|slurp|massive-agents)/\S+"
)
# The shortest name that is taken for a recording's when it stands without a slash. A
# shorter one (a MASSIVE number such as 1597) can't be told from a setting or a count.
MIN_BARE_NAME = 8
_TOKEN = re.compile(r"""[^\s,;:=|"'()\[\]{}<>]+""")
_EXTENSION = re.compile(r"\.[A-Za-z0-9]{2,5}$")


def _no_constant(name: str) -> float:
    raise ValueError(f"{name} is not a number a result can hold")


def loads_strict(text: str) -> object:
    """JSON as the standard has it: `NaN` and `Infinity` are refused."""
    return json.loads(text, parse_constant=_no_constant)


def check_meta(meta: object) -> dict[str, object]:
    """What `--meta` may hold: one JSON object, small, with no recording ID in it.

    It is recorded as it is in a committed file, so it is for settings, hardware and
    timings, not for anything about a recording.
    """
    if not isinstance(meta, dict):
        raise RunError("--meta must hold one JSON object")
    size = len(json.dumps(meta, ensure_ascii=False).encode("utf-8"))
    if size > META_LIMIT_BYTES:
        raise RunError(f"--meta is {size:,} bytes: over the {META_LIMIT_BYTES:,} a record carries")
    for text in _strings(meta):
        found = _RECORDING_ID.search(text)
        if found:
            raise RunError(
                f"--meta holds what looks like a recording ID ({found.group()!r}): it goes"
                " into a committed file, which holds none"
            )
    return meta


def _strings(value: object) -> list[str]:
    """Every string in a JSON value, keys included."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for key, item in value.items() for s in (str(key), *_strings(item))]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    return []


def native_names(recording_id: str) -> set[str]:
    """What a recording is called where its source is left off: the rest of its ID, and
    that ID's last part. A name with no slash counts from `MIN_BARE_NAME` characters up."""
    rest = recording_id.split("/", 1)[-1]
    names = {recording_id, rest, rest.rsplit("/", 1)[-1]}
    return {name for name in names if "/" in name or len(name) >= MIN_BARE_NAME}


def _names_in(text: str) -> Iterator[str]:
    """Each way a piece of `text` could name a recording: every token, and every tail of a
    token that is a path, with and without a file extension."""
    for token in _TOKEN.findall(text):
        parts = [part for part in re.split(r"[/\\]", token.rstrip(".")) if part]
        for start in range(len(parts)):
            tail = "/".join(parts[start:])
            yield tail
            yield _EXTENSION.sub("", tail)


def check_meta_recordings(meta: object, recording_ids: Iterable[str]) -> None:
    """Refuse a `--meta` that names one of the run's own recordings in any form.

    `check_meta` knows the shape of an ID; this knows the recordings. It finds the forms
    with no source in front (`es-ES/1597`, a Common Voice file name), and an ID inside a
    path. For a withheld slice a name in the committed record would say which recordings
    are in it.
    """
    known = {name for utt_id in recording_ids for name in native_names(utt_id)}
    for text in _strings(meta):
        for name in _names_in(text):
            if name in known:
                raise RunError(
                    f"--meta names a recording of this run ({name!r}, in {text[:80]!r}): it"
                    " goes into a committed file, which holds nothing about a recording"
                )


def parse_import(data: bytes, where: str) -> dict[str, dict[str, object]]:
    """The file's lines by recording ID. Anything doubtful is refused, with its line number."""
    if b"\x00" in data:
        raise RunError(f"{where} holds a NUL byte: it is not a text file")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise RunError(f"{where} is not UTF-8: {exc}") from exc
    rows: dict[str, dict[str, object]] = {}
    # Lines end at a line feed and nowhere else: a transcript may itself hold U+2028 or
    # U+0085, which `splitlines` would cut at.
    for number, line in enumerate(text.split("\n"), start=1):
        line = line.removesuffix("\r")
        if not line.strip():
            continue
        try:
            row = loads_strict(line)
        except ValueError as exc:
            raise RunError(f"{where}, line {number}: not JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise RunError(f"{where}, line {number}: not a JSON object")
        unknown = sorted(set(row) - KEYS)
        if unknown:
            raise RunError(
                f"{where}, line {number}: unknown keys {unknown}; allowed: {sorted(KEYS)}"
            )
        utt_id, heard = row.get("id"), row.get("text")
        if not isinstance(utt_id, str) or not utt_id:
            raise RunError(f"{where}, line {number}: `id` must be a recording ID")
        if not isinstance(heard, str):
            raise RunError(f"{where}, line {number}: `text` must be a string (it may be empty)")
        detected, latency = row.get("detected"), row.get("latency_s")
        if detected is not None and not isinstance(detected, str):
            raise RunError(f"{where}, line {number}: `detected` must be a language or null")
        if latency is not None and (
            isinstance(latency, bool)
            or not isinstance(latency, int | float)
            or not math.isfinite(latency)
            or latency < 0
        ):
            raise RunError(
                f"{where}, line {number}: `latency_s` must be a number of seconds, zero or"
                " more, or null"
            )
        try:
            f"{utt_id}{heard}{detected or ''}".encode()
        except UnicodeEncodeError as exc:
            raise RunError(
                f"{where}, line {number}: holds a character that can't be stored as UTF-8"
                f" ({exc.reason})"
            ) from exc
        if utt_id in rows:
            raise RunError(f"{where}, line {number}: {utt_id} is there twice")
        rows[utt_id] = row
    return rows


def import_hyps(
    file: Path,
    *,
    system: str,
    patterns: Sequence[str],
    split: Split,
    lang: Lang,
    meta: dict[str, object],
    kind: Kind,
    slices_config: SlicesConfig,
    models_config: ModelsConfig,
    metrics_config: MetricsConfig,
    data_dir: Path,
    manifests_dir: Path,
    results_dir: Path,
    today: date,
    log: Log,
    git: GitState,
) -> tuple[Path, RunRecord]:
    """Store a file of outside transcripts as a complete run. Nothing is ever overwritten.

    The file has to cover every recording of every slice named, and nothing else: a slice
    scored on part of its recordings would not be the slice. The same file imported again
    is found and left alone. Test transcripts are refused, like test audio in `asr-eval
    run`, until the rules of every language in them are frozen: nothing is stored.
    """
    if not valid_model_name(system):
        raise RunError(f"a system name looks like 'mlx-whisper-small-4bit': {system!r}")
    if system in models_config.models:
        raise RunError(
            f"{system!r} is a model of this harness: give the outside system its own name"
        )
    meta = check_meta(meta)
    if kind != "scratch":
        # A run that is kept says how its transcripts were made and on which commit of
        # this repo it came in, as a harness run does.
        if not meta:
            raise RunError(
                "an import that is kept needs --meta: the outside system's settings are part"
                " of its record. Add them, or pass --scratch."
            )
        if git.dirty:
            raise RunError(
                f"uncommitted changes under {', '.join(CODE_PATHS)}: commit them first. A run"
                f" kept in results/{ROOTS[kind]}/ records the commit it came in on."
            )
    data = file.read_bytes()
    rows = parse_import(data, file.name)
    works = gather(
        slices_config,
        patterns,
        split,
        limit=None,
        report=load_report(manifests_dir),
        data_dir=data_dir,
        manifests_dir=manifests_dir,
    )
    require_frozen(split, (work.spec.language for work in works), metrics_config)
    check_meta_recordings(meta, (utt.id for work in works for utt in work.utterances))
    wanted = {utt.id: (utt, work.spec.forced_language) for work in works for utt in work.utterances}
    unknown = sorted(set(rows) - set(wanted))
    if unknown:
        raise RunError(
            f"{file.name}: {len(unknown)} IDs are not in the {split} manifests of the slices"
            f" named, such as {unknown[0]}"
        )
    short = [
        f"{work.spec.name} {have} of {len(work.utterances)}"
        for work in works
        if (have := sum(1 for utt in work.utterances if utt.id in rows)) < len(work.utterances)
    ]
    if short:
        raise RunError(
            f"{file.name} doesn't cover every recording of: {'; '.join(short)}. Name only the"
            " slices it covers in full."
        )
    identity = Identity(
        kind=kind,
        model=ModelRef(name=system, backend="imported", batch_size=1),
        versions={},
        decode_version="imported",
        variant=None,
        decoding=None,
        lang=lang,
        split=split,
        slices={
            work.spec.name: SliceRef(
                manifest_sha256=work.manifest_sha256,
                utterances=len(work.utterances),
                decode_language=work.spec.forced_language,
            )
            for work in works
        },
        imported=ImportedSource(
            file_name=file.name,
            sha256=hashlib.sha256(data).hexdigest(),
            lines=len(rows),
            meta=meta,
        ),
    )
    existing = find_same(results_dir, identity)
    if existing is not None:
        log(f"{file.name} is already imported as {existing.name}: left as it is")
        return existing, read_record(existing)
    refuse_rivals(results_dir, identity)
    lines = [
        HypLine(
            id=utt_id,
            text=str(rows[utt_id]["text"]),
            language=wanted[utt_id][1] if lang == "forced" else None,
            detected=rows[utt_id].get("detected"),  # type: ignore[arg-type]
            duration_s=wanted[utt_id][0].duration_s,
            latency_s=rows[utt_id].get("latency_s"),  # type: ignore[arg-type]
        )
        for utt_id in sorted(rows)
    ]
    audio_s = sum(line.duration_s for line in lines)
    timed = all(line.latency_s is not None for line in lines)
    decode_s = sum(line.latency_s or 0.0 for line in lines) if timed else 0.0
    record = new_record(
        identity,
        today,
        git_sha=git.sha,
        status="complete",
        totals=Totals(
            recordings=len(lines),
            audio_s=audio_s,
            decode_s=decode_s,
            rtfx=audio_s / decode_s if decode_s > 0 else None,
            wall_s=0.0,
            empty=sum(1 for line in lines if not line.text.strip()),
            truncated=0,
            detected=dict(
                sorted(Counter(line.detected for line in lines if line.detected).items())
            ),
            vram=None,
        ),
    )
    run_dir = results_dir / ROOTS[kind] / record.run_id
    write_text_atomic(run_dir / HYPS_FILE, "".join(line.dumps() for line in lines))
    write_record(run_dir, record)
    log(f"imported {len(lines)} transcripts of {system} as {record.run_id}, in {ROOTS[kind]}/")
    return run_dir, record
