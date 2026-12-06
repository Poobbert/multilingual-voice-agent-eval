"""The audio cache: every utterance decoded once to 16 kHz mono 16-bit FLAC.

ffmpeg decodes and resamples with its default resampler, as Whisper's own `load_audio`
does. Each file is written under a temp name and then renamed, so a crash never leaves a
half-written file that looks finished. The build skips files that already exist.
"""

import errno
import os
import re
import subprocess
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile

SAMPLE_RATE = 16_000
FFMPEG_TIMEOUT_S = 120
# Upper bound on what one cached second takes on disk: 16-bit PCM (FLAC is smaller).
BYTES_PER_SECOND = SAMPLE_RATE * 2
DISK_FULL = ("No space left on device", "Disk quota exceeded")


class AudioError(RuntimeError):
    """ffmpeg couldn't decode a file."""


@dataclass(frozen=True)
class RawAudio:
    """Source audio for ffmpeg: a file it can read, or bytes piped to its stdin."""

    path: Path | None = None
    data: bytes | None = None

    def __post_init__(self) -> None:
        if (self.path is None) == (self.data is None):
            raise ValueError("RawAudio needs exactly one of path and data")


def ffmpeg_command(source: str, dest: Path) -> list[str]:
    """Decode the first audio stream to 16 kHz mono 16-bit FLAC."""
    return [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        source,
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-sample_fmt",
        "s16",
        "-c:a",
        "flac",
        "-f",
        "flac",
        str(dest),
    ]


def temp_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".tmp")


def is_cached(dest: Path) -> bool:
    """A cached file exists only once it is complete (it's renamed into place)."""
    return dest.is_file()


def decode_to_flac(raw: RawAudio, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_path(dest)
    source = str(raw.path) if raw.path is not None else "pipe:0"
    try:
        result = subprocess.run(
            ffmpeg_command(source, tmp),
            input=raw.data,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        tmp.unlink(missing_ok=True)
        raise AudioError(f"ffmpeg timed out after {FFMPEG_TIMEOUT_S} s") from exc
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        stderr = result.stderr.decode("utf-8", "replace").strip()
        if any(marker in stderr for marker in DISK_FULL):
            # The disk, not the file, failed: stop the build instead of dropping the file.
            raise OSError(errno.ENOSPC, f"ffmpeg couldn't write {dest.name}: disk full")
        lines = stderr.splitlines()
        raise AudioError(lines[-1] if lines else f"ffmpeg exited with {result.returncode}")
    os.replace(tmp, dest)


@dataclass(frozen=True)
class CacheJob:
    utt_id: str
    dest: Path
    raw: RawAudio


@dataclass
class CacheStats:
    decoded: int = 0
    failed: dict[str, str] = field(default_factory=dict)  # utterance ID -> ffmpeg's error


def cache_audio(
    jobs: Iterable[CacheJob],
    *,
    workers: int,
    on_done: Callable[[CacheStats], None] | None = None,
) -> CacheStats:
    """Decode jobs in parallel; a failure is recorded, not raised.

    At most 2 x `workers` jobs are in flight, so memory stays flat when jobs carry bytes
    from an archive that the caller streams.
    """
    stats = CacheStats()
    pending: dict[Future[None], str] = {}

    def collect(done: Iterable[Future[None]]) -> None:
        for future in done:
            utt_id = pending.pop(future)
            error = future.exception()
            if error is None:
                stats.decoded += 1
            elif isinstance(error, AudioError):
                stats.failed[utt_id] = str(error)
            else:
                raise error
            if on_done is not None:
                on_done(stats)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for job in jobs:
            while len(pending) >= 2 * workers:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                collect(done)
            pending[pool.submit(decode_to_flac, job.raw, job.dest)] = job.utt_id
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            collect(done)
    return stats


@dataclass(frozen=True)
class AudioInfo:
    sample_rate: int
    channels: int
    frames: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.sample_rate


def probe(path: Path) -> AudioInfo:
    info = soundfile.info(str(path))
    return AudioInfo(sample_rate=info.samplerate, channels=info.channels, frames=info.frames)


def read_samples(path: Path) -> np.ndarray:
    """A cached clip as float32 samples in [-1, 1]. Anything but 16 kHz mono raises."""
    samples, sample_rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE or samples.shape[1] != 1:
        raise AudioError(
            f"{path}: {sample_rate} Hz with {samples.shape[1]} channels;"
            f" the cache holds {SAMPLE_RATE} Hz mono"
        )
    return samples[:, 0]


def decoded_frames(path: Path, block_frames: int = 1 << 16) -> int:
    """Decode the whole file and count its frames; a damaged stream raises."""
    frames = 0
    with soundfile.SoundFile(str(path)) as handle:
        while block := len(handle.read(block_frames, dtype="int16")):
            frames += block
    return frames


def audio_problem(path: Path, expected_s: float, tolerance_s: float) -> str | None:
    """Why a cached file can't be used; None if it decodes fully, at 16 kHz mono, at length.

    Every sample is decoded, not just the header: a file cut short (say, by a disk that
    filled up mid-write) can have an intact header.
    """
    if not path.is_file():
        return "missing"
    try:
        info = probe(path)
    except (RuntimeError, OSError) as exc:
        return f"unreadable: {exc}"
    if info.sample_rate != SAMPLE_RATE:
        return f"sample rate {info.sample_rate} Hz"
    if info.channels != 1:
        return f"{info.channels} channels"
    if info.frames == 0:
        return "no audio"
    if abs(info.duration_s - expected_s) > tolerance_s:
        return f"lasts {info.duration_s:.3f} s; the metadata says {expected_s:.3f} s"
    try:
        frames = decoded_frames(path)
    except (RuntimeError, OSError) as exc:
        return f"unreadable: {exc}"
    if frames != info.frames:
        return f"decodes to {frames} frames; its header says {info.frames}"
    return None


def audio_problems(
    items: Iterable[tuple[str, Path, float]], *, tolerance_s: float, workers: int = 12
) -> dict[str, str]:
    """`audio_problem` for many (key, path, expected seconds) at once; returns the bad ones.

    Threads are enough: libsndfile does the decoding outside the GIL.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            key: pool.submit(audio_problem, path, expected_s, tolerance_s)
            for key, path, expected_s in items
        }
    return {key: problem for key, future in futures.items() if (problem := future.result())}


def ffmpeg_version() -> str:
    """ffmpeg's version string, for the build report ("6.1.1-3ubuntu5")."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-version"], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r"ffmpeg version (\S+)", out)
    return match.group(1) if match else out.splitlines()[0]
