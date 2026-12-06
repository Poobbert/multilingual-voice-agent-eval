"""Import one Voice Memo of a numbered list: split it on silence, one clip per sentence.

The fallback recording route. A speaker reads their numbered list into one
recording, pausing about two seconds between sentences, and sends the file.

- **Splitting** uses loudness only. Speech recognition is never involved, so a clip can't
  be lost or mislabeled because a recognizer got it wrong.
- **When the number of clips equals the number of sentences,** they are mapped in order.
- **When it doesn't,** nothing is saved yet. Clips and sentences are lined up by length
  (a clip's duration against the sentence's length in morae), and only the stretch that
  doesn't line up one to one goes into a small review folder: a page with those clips to
  play and each sentence with its romaji, and `fix.tsv`. The operator fills in which
  sentence each clip holds, by ear, and `apply_fix` saves the result. The tool proposes;
  it never fills that column in.
- **What "in order" cannot see.** Assistant requests are about the same length, so when a
  stray clip and a missing sentence cancel out, the count is right, the lengths fit, and
  every clip in between sits under the wrong sentence. Loudness and length can't tell.
  Three things narrow this: the speaker's own report (`skipped`, and `reread` for a
  sentence read twice after a slip, where the second take is kept); `check.html`, a page
  of every saved clip beside its sentence, written on every import for the operator to
  spot-check; and the log, which says how each clip was mapped, so clips "in order" can be
  checked again later.
- **Planned, not built yet:** local speech recognition may flag one thing, for the
  operator's ears only: that a clip matches a neighbouring sentence better than its own.
  It never drops or relabels a clip; the operator decides, and every change is logged.
- **Output** matches the recorder's: `recordings/<speaker>/<speaker>_<id>.wav` and lines
  in `session_log.jsonl`, with the method ("memo"), the device as reported, and the
  file's codec.
"""

import html
import json
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile

from asr_eval.normalize.ja_reading import romaji, spoken_kana, tokenize

FRAME_S = 0.02
SMALL_KANA = set("ァィゥェォャュョヮ")
NOT_A_SENTENCE = "-"
PAD_S = 0.3  # quiet kept at each end of a clip, so a soft ending isn't cut
POOR_FIT = math.log(2.0)  # a clip twice as long, or half as long, as its sentence should take
FIX_HEADER = "segment\tstart\tseconds\tproposed\tsentence"


class MemoError(RuntimeError):
    """The memo can't be imported as asked. The message says what to do."""


@dataclass(frozen=True)
class Sentence:
    n: int  # its number on the speaker's list
    item_id: str  # the MASSIVE ID
    text: str


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float

    @property
    def seconds(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class MediaInfo:
    container: str
    codec: str
    sample_rate: int
    channels: int
    bit_rate: int | None
    seconds: float


# --- reading the file -------------------------------------------------------------------


def probe_media(path: Path) -> MediaInfo:
    """Container, codec and rate of an audio file, from ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise MemoError(f"ffprobe can't read {path.name}: {result.stderr.strip()[-200:]}")
    data = json.loads(result.stdout)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise MemoError(f"{path.name} has no audio stream")
    rate = audio.get("bit_rate") or data["format"].get("bit_rate")
    return MediaInfo(
        container=str(data["format"].get("format_name", "")),
        codec=str(audio.get("codec_name", "")),
        sample_rate=int(audio["sample_rate"]),
        channels=int(audio.get("channels", 1)),
        bit_rate=int(rate) if rate else None,
        seconds=float(data["format"].get("duration", 0.0)),
    )


def decode(path: Path, sample_rate: int) -> np.ndarray:
    """The whole file as mono float32 at its own sample rate (no resampling here)."""
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-ac", "1"]
    command += ["-ar", str(sample_rate), "-f", "f32le", "-"]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        raise MemoError(f"ffmpeg can't decode {path.name}: {result.stderr.decode()[-200:]}")
    return np.frombuffer(result.stdout, dtype=np.float32)


# --- splitting on silence (pure) --------------------------------------------------------


def frame_levels(samples: np.ndarray, rate: int) -> np.ndarray:
    """Loudness in dB of each 20 ms frame."""
    size = max(int(rate * FRAME_S), 1)
    count = len(samples) // size
    if count == 0:
        return np.zeros(0)
    frames = samples[: count * size].astype(np.float64).reshape(count, size)
    rms = np.sqrt((frames**2).mean(axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-7))


def speech_threshold(levels: np.ndarray) -> float:
    """A level between the recording's own background and its speech."""
    quiet, loud = np.percentile(levels, 10), np.percentile(levels, 95)
    return float(quiet + max(6.0, 0.35 * (loud - quiet)))


def speech_runs(samples: np.ndarray, rate: int, min_silence_s: float) -> list[tuple[int, int]]:
    """Runs of loud frames, as (first frame, last frame + 1), joined across short pauses."""
    levels = frame_levels(samples, rate)
    if len(levels) == 0 or np.percentile(levels, 95) - np.percentile(levels, 10) < 6.0:
        return []  # no frame stands out from the rest: silence, or noise throughout
    loud = levels > speech_threshold(levels)
    runs: list[list[int]] = []
    for index in np.flatnonzero(loud):
        if runs and index - runs[-1][1] < min_silence_s / FRAME_S:
            runs[-1][1] = int(index) + 1
        else:
            runs.append([int(index), int(index) + 1])
    return [(first, last) for first, last in runs]


def split_on_silence(
    samples: np.ndarray,
    rate: int,
    *,
    min_silence_s: float = 0.8,
    min_speech_s: float = 0.25,
    pad_s: float = PAD_S,
) -> list[Segment]:
    """Stretches of speech separated by at least `min_silence_s` of quiet.

    Shorter pauses stay inside a segment, sounds shorter than `min_speech_s` are ignored
    (a click, a tap on the phone; `short_sounds` counts them), and each segment keeps up to
    `pad_s` of quiet at both ends.
    """
    total_s = len(samples) / rate
    segments = [
        Segment(first * FRAME_S, last * FRAME_S)
        for first, last in speech_runs(samples, rate, min_silence_s)
        if (last - first) * FRAME_S >= min_speech_s
    ]
    padded = []
    for position, segment in enumerate(segments):
        before = segments[position - 1].end_s if position else 0.0
        after = segments[position + 1].start_s if position + 1 < len(segments) else total_s
        start = max(segment.start_s - pad_s, (before + segment.start_s) / 2, 0.0)
        end = min(segment.end_s + pad_s, (segment.end_s + after) / 2, total_s)
        padded.append(Segment(round(float(start), 3), round(float(end), 3)))
    return padded


def short_sounds(
    samples: np.ndarray, rate: int, *, min_silence_s: float = 0.8, min_speech_s: float = 0.25
) -> int:
    """How many sounds were too short to be a clip. They are left out, and counted."""
    runs = speech_runs(samples, rate, min_silence_s)
    return sum(1 for first, last in runs if (last - first) * FRAME_S < min_speech_s)


# --- lining clips up with sentences by length (pure) ------------------------------------


def mora_count(text: str) -> int:
    """About how long a sentence takes to say: its morae, from the dictionary reading."""
    count = 0
    for token in tokenize(text):
        kana = spoken_kana(token)
        count += sum(1 for ch in kana if not ch.isspace() and ch not in SMALL_KANA)
    return max(count, 1)


@dataclass(frozen=True)
class Step:
    """One step of the alignment: these clips hold these sentences."""

    segments: tuple[int, ...]  # indices into the segment list
    sentences: tuple[int, ...]  # indices into the sentence list

    @property
    def plain(self) -> bool:
        return len(self.segments) == 1 and len(self.sentences) == 1


def pace_of(durations: Sequence[float], lengths: Sequence[int]) -> float:
    """Seconds per mora for this speaker, from the middle clip and the middle sentence."""
    return float(np.median(durations)) / float(np.median(lengths))


def misfit(seconds: float, morae: int, pace: float) -> float:
    """How far a clip's length is from what its sentence should take: 0 is exact, and
    log 2 is twice as long or half as long."""
    return abs(math.log(max(seconds, 1e-3) / (pace * morae)))


def align(durations: Sequence[float], lengths: Sequence[int]) -> list[Step]:
    """Line clips up with sentences in order, by length alone.

    A clip may hold one sentence, two clips may be one sentence (a pause in the middle), one
    clip may hold two sentences (a missing pause), a clip may be no sentence at all, and a
    sentence may have no clip. The cheapest such reading of the whole recording wins.
    """
    if not durations or not lengths:
        steps = [Step((i,), ()) for i in range(len(durations))]
        return steps + [Step((), (j,)) for j in range(len(lengths))]
    pace = pace_of(durations, lengths)

    def fit(seconds: float, morae: int) -> float:
        return misfit(seconds, morae, pace)

    odd, gone = 0.35, 1.2  # the price of a join or a double, and of a stray clip or sentence
    n, m = len(durations), len(lengths)
    cost = [[math.inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            here = cost[i][j]
            if here == math.inf:
                continue
            moves = []
            if i < n and j < m:
                moves.append((1, 1, fit(durations[i], lengths[j])))
            if i + 1 < n and j < m:
                moves.append((2, 1, odd + fit(durations[i] + durations[i + 1], lengths[j])))
            if i < n and j + 1 < m:
                moves.append((1, 2, odd + fit(durations[i], lengths[j] + lengths[j + 1])))
            if i < n:
                moves.append((1, 0, gone))
            if j < m:
                moves.append((0, 1, gone))
            for di, dj, price in moves:
                if here + price < cost[i + di][j + dj]:
                    cost[i + di][j + dj] = here + price
                    back[i + di][j + dj] = (di, dj)
    steps = []
    i, j = n, m
    while (i, j) != (0, 0):
        move = back[i][j]
        assert move is not None
        di, dj = move
        steps.append(Step(tuple(range(i - di, i)), tuple(range(j - dj, j))))
        i, j = i - di, j - dj
    return steps[::-1]


def unresolved(steps: Sequence[Step], doubtful: Sequence[int] = ()) -> list[int]:
    """The steps the operator has to check by ear: everything that isn't one clip, one
    sentence, and every step in `doubtful`, each with the step on either side of it."""
    marked = set()
    for position, step in enumerate(steps):
        if not step.plain or position in doubtful:
            marked.update(p for p in (position - 1, position, position + 1) if 0 <= p < len(steps))
    return sorted(marked)


# --- the import -------------------------------------------------------------------------


@dataclass
class MemoPlan:
    """What an import worked out, before anything is saved."""

    speaker: str
    source: Path
    info: MediaInfo
    segments: list[Segment]
    sentences: list[Sentence]
    mapping: dict[int, tuple[int, ...]]  # sentence index -> clip indices, where decided
    review_segments: list[int] = field(default_factory=list)  # clips for the operator to place
    review_sentences: list[int] = field(default_factory=list)
    proposed: dict[int, int] = field(default_factory=dict)  # clip index -> sentence index
    how: str = "in order"
    first_takes: dict[int, int] = field(default_factory=dict)  # sentence index -> clip set aside
    ignored_sounds: int = 0  # sounds too short to be a clip

    @property
    def needs_review(self) -> bool:
        return bool(self.review_segments or self.review_sentences)


def plan_import(
    speaker: str,
    source: Path,
    sentences: Sequence[Sentence],
    samples: np.ndarray,
    info: MediaInfo,
    *,
    reread: Sequence[int] = (),
) -> MemoPlan:
    """Split the recording and decide which clip holds which sentence, where that is clear.

    `reread` lists the numbers of sentences the speaker says they read twice, after a slip.
    Each is expected as two clips in a row; the second is kept and the first set aside.
    """
    segments = split_on_silence(samples, info.sample_rate)
    ignored = short_sounds(samples, info.sample_rate)
    sentences = list(sentences)
    spoken = [max(segment.seconds - 2 * PAD_S, 0.1) for segment in segments]
    lengths = [mora_count(sentence.text) for sentence in sentences]
    # What is expected on the recording, in order: (sentence index, is this the take to keep).
    slots = [
        (index, keep)
        for index, sentence in enumerate(sentences)
        for keep in ((False, True) if sentence.n in reread else (True,))
    ]
    if len(segments) == len(slots) and segments:
        # Equal counts can still hide a stray clip and a missing pause that cancel out, so
        # "in order" is trusted only when every clip is about as long as its sentence. That
        # catches a shift across sentences of different lengths, not across similar ones.
        expected = [lengths[index] for index, _ in slots]
        pace = pace_of(spoken, expected)
        if all(misfit(d, n, pace) <= POOR_FIT for d, n in zip(spoken, expected, strict=True)):
            plan = MemoPlan(speaker, source, info, segments, sentences, {}, ignored_sounds=ignored)
            for clip, (index, keep) in enumerate(slots):
                if keep:
                    plan.mapping[index] = (clip,)
                else:
                    plan.first_takes[index] = clip
            return plan
    steps = align(spoken, lengths)
    pace = pace_of(spoken, lengths) if spoken and lengths else 1.0
    doubtful = [
        position
        for position, step in enumerate(steps)
        if step.plain
        and misfit(spoken[step.segments[0]], lengths[step.sentences[0]], pace) > POOR_FIT
    ]
    open_steps = set(unresolved(steps, doubtful))
    plan = MemoPlan(
        speaker, source, info, segments, sentences, {}, how="by length", ignored_sounds=ignored
    )
    for position, step in enumerate(steps):
        if position not in open_steps:
            plan.mapping[step.sentences[0]] = step.segments
            continue
        plan.review_segments += step.segments
        plan.review_sentences += step.sentences
        if len(step.sentences) == 1:
            plan.proposed.update(dict.fromkeys(step.segments, step.sentences[0]))
    return plan


def clip_samples(samples: np.ndarray, rate: int, segments: Sequence[Segment]) -> np.ndarray:
    """One clip: from the start of its first segment to the end of its last."""
    return samples[int(segments[0].start_s * rate) : int(segments[-1].end_s * rate)]


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    soundfile.write(temp, samples, rate, format="WAV", subtype="PCM_16")
    temp.replace(path)


def write_review(plan: MemoPlan, samples: np.ndarray, review_dir: Path) -> Path:
    """The clips to place, the sentences they may hold (with romaji), and `fix.tsv`."""
    review_dir.mkdir(parents=True, exist_ok=True)
    rate = plan.info.sample_rate
    rows, players = [], []
    for index in plan.review_segments:
        segment = plan.segments[index]
        name = f"seg_{index + 1:03d}.wav"
        write_wav(review_dir / name, clip_samples(samples, rate, [segment]), rate)
        guess = plan.proposed.get(index)
        proposed = str(plan.sentences[guess].n) if guess is not None else NOT_A_SENTENCE
        rows.append(f"{index + 1:03d}\t{segment.start_s:.2f}\t{segment.seconds:.1f}\t{proposed}\t")
        players.append(
            f"<tr><td>{index + 1:03d}</td><td>{segment.start_s:.1f} s</td>"
            f"<td>{segment.seconds:.1f} s</td><td>{html.escape(proposed)}</td>"
            f'<td><audio controls preload="none" src="{name}"></audio></td></tr>'
        )
    listed = [
        (s.n, s.text, romaji(s.text)) for s in (plan.sentences[i] for i in plan.review_sentences)
    ]
    comments = [
        f"# Voice Memo import for {plan.speaker}: {len(plan.review_segments)} clips to place"
        " by ear.",
        "# Fill in the last column: the number of the sentence each clip holds.",
        f"# Write {NOT_A_SENTENCE} for a clip that is not a sentence (a cough, a false start).",
        "# Give two clips the same number to join them into one. `proposed` is a guess from",
        "# the clips' lengths, nothing more. Sentences in this stretch (romaji is machine-made):",
        *(f"#   {n}\t{text}\t{reading}" for n, text, reading in listed),
    ]
    fix_path = review_dir / "fix.tsv"
    fix_path.write_text("\n".join([*comments, FIX_HEADER, *rows]) + "\n", encoding="utf-8")
    sentence_rows = "".join(
        f"<tr><td>{n}</td><td lang='ja'>{html.escape(text)}</td>"
        f"<td>{html.escape(reading)}</td></tr>"
        for n, text, reading in listed
    )
    page = (
        "<!DOCTYPE html><meta charset='utf-8'><title>Fix by ear</title>"
        "<style>body{font-family:sans-serif;max-width:60rem;margin:2rem auto}"
        "td,th{padding:.3rem .6rem;text-align:left;vertical-align:top}</style>"
        f"<h1>{html.escape(plan.speaker)}: clips to place by ear</h1>"
        "<p>Play each clip and write its sentence number in the last column of fix.tsv."
        " The romaji is machine-made and can be wrong for names and numbers.</p>"
        "<h2>Clips</h2><table><tr><th>clip</th><th>starts at</th><th>length</th>"
        f"<th>guess</th><th>listen</th></tr>{''.join(players)}</table>"
        "<h2>Sentences in this stretch</h2><table><tr><th>number</th><th>Japanese</th>"
        f"<th>romaji (machine-made)</th></tr>{sentence_rows}</table>"
    )
    (review_dir / "index.html").write_text(page, encoding="utf-8")
    return fix_path


def read_fix(path: Path, plan: MemoPlan) -> dict[int, tuple[int, ...]]:
    """The operator's decisions from `fix.tsv`: sentence index -> clip indices."""
    by_number = {plan.sentences[i].n: i for i in plan.review_sentences}
    decided: dict[int, list[int]] = {}
    seen = set()
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [line for line in lines if not line.startswith("#") and line != FIX_HEADER]
    for row in rows:
        fields = row.split("\t")
        if len(fields) != 5:
            raise MemoError(f"{path.name}: expected 5 tab-separated columns in {row!r}")
        segment, answer = int(fields[0]) - 1, fields[4].strip()
        if segment not in plan.review_segments:
            raise MemoError(f"{path.name}: clip {fields[0]} isn't one of the clips to place")
        seen.add(segment)
        if not answer:
            raise MemoError(
                f"{path.name}: clip {fields[0]} has no answer yet. Write a sentence number, or"
                f" {NOT_A_SENTENCE} if it isn't a sentence"
            )
        if answer == NOT_A_SENTENCE:
            continue
        if not answer.isdigit() or int(answer) not in by_number:
            raise MemoError(
                f"{path.name}: clip {fields[0]} says {answer!r}; the sentences in this stretch are"
                f" {sorted(by_number)}"
            )
        decided.setdefault(by_number[int(answer)], []).append(segment)
    missing = sorted(set(plan.review_segments) - seen)
    if missing:
        raise MemoError(f"{path.name}: rows are missing for clips {[m + 1 for m in missing]}")
    for sentence, clips in decided.items():
        if clips != list(range(clips[0], clips[0] + len(clips))):
            raise MemoError(
                f"{path.name}: sentence {plan.sentences[sentence].n} is given clips that aren't"
                " next to each other"
            )
    return {sentence: tuple(clips) for sentence, clips in decided.items()}


def save_clips(
    plan: MemoPlan,
    samples: np.ndarray,
    recordings_dir: Path,
    *,
    by_ear: dict[int, tuple[int, ...]] | None = None,
    skipped: Sequence[str] = (),  # the item IDs the speaker said they skipped
    device: str | None = None,
) -> dict[str, int]:
    """Write one WAV per sentence and log every clip, skip and missing sentence."""
    folder = recordings_dir / plan.speaker
    folder.mkdir(parents=True, exist_ok=True)
    rate = plan.info.sample_rate
    source = {
        "method": "memo",
        "device": device,
        "source_file": plan.source.name,
        "source_codec": plan.info.codec,
        "source_container": plan.info.container,
        "source_sample_rate": rate,
        "source_bit_rate": plan.info.bit_rate,
    }
    events: list[dict[str, object]] = [
        {
            "event": "device",
            **source,
            "source_seconds": round(plan.info.seconds, 2),
            "clips_found": len(plan.segments),
            "short_sounds_ignored": plan.ignored_sounds,
        }
    ]
    for index, clip in plan.first_takes.items():
        # A sentence read twice: the first take is kept aside, never deleted.
        sentence = plan.sentences[index]
        name = f"{plan.speaker}_{sentence.item_id}.wav.first-take"
        write_wav(
            folder / "_replaced" / name, clip_samples(samples, rate, [plan.segments[clip]]), rate
        )
        events.append({"event": "replaced", "id": sentence.item_id, "file": name, "method": "memo"})
    events += [
        {"event": "skip", "id": item_id, "reason": "unnatural", "method": "memo"}
        for item_id in skipped
    ]
    mapping = {**plan.mapping, **(by_ear or {})}
    saved = 0
    for index, sentence in enumerate(plan.sentences):
        clips = mapping.get(index)
        if not clips:
            events.append({"event": "missing", "id": sentence.item_id, "method": "memo"})
            continue
        audio = clip_samples(samples, rate, [plan.segments[c] for c in clips])
        name = f"{plan.speaker}_{sentence.item_id}.wav"
        write_wav(folder / name, audio, rate)
        saved += 1
        events.append(
            {
                "event": "clip",
                "id": sentence.item_id,
                "file": name,
                "container": "wav",
                "seconds": round(len(audio) / rate, 3),
                "mapping": "by ear" if by_ear and index in by_ear else plan.how,
                **source,
            }
        )
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with (folder / "session_log.jsonl").open("a", encoding="utf-8") as out:
        for event in events:
            record = {**event, "time": stamp, "speaker": plan.speaker}
            out.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "saved": saved,
        "missing": sum(1 for e in events if e["event"] == "missing"),
        "skipped": len(skipped),
    }


def write_check_page(plan: MemoPlan, recordings_dir: Path, review_dir: Path) -> Path:
    """`check.html`: every saved clip beside its sentence and romaji, to spot-check by ear.

    An import "in order" is not verified by anything but counts and lengths, so this page
    is written every time. It plays the clips from the recordings folder.
    """
    folder = recordings_dir / plan.speaker
    rows = []
    for sentence in plan.sentences:
        clip = folder / f"{plan.speaker}_{sentence.item_id}.wav"
        player = (
            f'<audio controls preload="none" src="../../recordings/{plan.speaker}/{clip.name}">'
            "</audio>"
            if clip.is_file()
            else "no clip"
        )
        rows.append(
            f"<tr><td>{sentence.n}</td><td lang='ja'>{html.escape(sentence.text)}</td>"
            f"<td>{html.escape(romaji(sentence.text))}</td><td>{player}</td></tr>"
        )
    page = (
        "<!DOCTYPE html><meta charset='utf-8'><title>Check by ear</title>"
        "<style>body{font-family:sans-serif;max-width:64rem;margin:2rem auto}"
        "td,th{padding:.3rem .6rem;text-align:left;vertical-align:middle}</style>"
        f"<h1>{html.escape(plan.speaker)}: every clip beside its sentence</h1>"
        "<p>Clips mapped in order are checked by count and length only. If a stray sound and a"
        " missing sentence cancel out, the clips between them are one sentence off: play a few"
        " along the list to be sure. The romaji is machine-made.</p>"
        "<table><tr><th>#</th><th>Japanese</th><th>romaji (machine-made)</th><th>clip</th></tr>"
        f"{''.join(rows)}</table>"
    )
    review_dir.mkdir(parents=True, exist_ok=True)
    path = review_dir / "check.html"
    path.write_text(page, encoding="utf-8")
    return path
