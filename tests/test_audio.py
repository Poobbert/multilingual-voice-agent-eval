"""The audio cache: ffmpeg to 16 kHz mono FLAC, crash safety and the checks on cached files.

Audio is generated at test time: no audio is kept in git. These tests run ffmpeg.
"""

import io
import subprocess

import numpy as np
import pytest
import soundfile

from asr_eval.data.audio import (
    SAMPLE_RATE,
    AudioError,
    CacheJob,
    RawAudio,
    audio_problem,
    cache_audio,
    decode_to_flac,
    ffmpeg_version,
    is_cached,
    probe,
    read_samples,
    temp_path,
)


def tone(seconds, rate, channels=1):
    t = np.arange(int(seconds * rate)) / rate
    wave = 0.3 * np.sin(2 * np.pi * 440 * t)
    return np.stack([wave] * channels, axis=1) if channels > 1 else wave


def write(path, seconds, rate, *, channels=1, subtype="PCM_16", fmt="WAV"):
    soundfile.write(str(path), tone(seconds, rate, channels), rate, subtype=subtype, format=fmt)
    return path


def test_48k_int16_stereo_wav_becomes_16k_mono_flac(tmp_path):
    src = write(tmp_path / "in.wav", 1.0, 48_000, channels=2)
    dest = tmp_path / "out" / "a.flac"
    decode_to_flac(RawAudio(path=src), dest)
    info = soundfile.info(str(dest))
    assert (info.samplerate, info.channels, info.format, info.subtype) == (
        SAMPLE_RATE,
        1,
        "FLAC",
        "PCM_16",
    )
    assert abs(info.frames - 16_000) <= 2


def test_float32_wav_with_fact_chunk_becomes_16_bit(tmp_path):
    # FLEURS ships IEEE-float WAVs with a fact chunk; Python's wave module can't read them.
    src = write(tmp_path / "in.wav", 1.5, 16_000, subtype="FLOAT")
    assert b"fact" in src.read_bytes()[:100]
    dest = tmp_path / "b.flac"
    decode_to_flac(RawAudio(path=src), dest)
    info = soundfile.info(str(dest))
    assert (info.samplerate, info.subtype, info.frames) == (16_000, "PCM_16", 24_000)


def test_mp3_becomes_flac(tmp_path):
    wav = write(tmp_path / "in.wav", 1.0, 48_000)
    mp3 = tmp_path / "in.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(wav),
            "-c:a",
            "libmp3lame",
            str(mp3),
        ],
        check=True,
    )
    dest = tmp_path / "c.flac"
    decode_to_flac(RawAudio(path=mp3), dest)
    info = probe(dest)
    assert (info.sample_rate, info.channels) == (16_000, 1)
    assert abs(info.duration_s - 1.0) < 0.1  # MP3 adds a little encoder padding


def test_bytes_go_through_stdin(tmp_path):
    buffer = io.BytesIO()
    soundfile.write(buffer, tone(0.5, 48_000), 48_000, format="WAV", subtype="PCM_16")
    dest = tmp_path / "d.flac"
    decode_to_flac(RawAudio(data=buffer.getvalue()), dest)
    assert abs(probe(dest).frames - 8_000) <= 2


def test_corrupt_input_raises_and_leaves_nothing(tmp_path):
    dest = tmp_path / "e.flac"
    with pytest.raises(AudioError):
        decode_to_flac(RawAudio(data=b"this is not audio" * 100), dest)
    assert list(tmp_path.iterdir()) == []


def test_leftover_temp_file_never_counts_as_cached(tmp_path):
    dest = tmp_path / "f.flac"
    temp_path(dest).write_bytes(b"half a file from a crash")
    assert not is_cached(dest)
    decode_to_flac(RawAudio(path=write(tmp_path / "in.wav", 0.5, 16_000)), dest)
    assert is_cached(dest)
    assert not temp_path(dest).exists()


def test_raw_audio_needs_exactly_one_source(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        RawAudio()
    with pytest.raises(ValueError, match="exactly one"):
        RawAudio(path=tmp_path, data=b"x")


def test_cache_audio_records_failures_without_stopping(tmp_path):
    good = write(tmp_path / "good.wav", 0.5, 48_000)
    jobs = [
        CacheJob(f"u{i}", tmp_path / "out" / f"u{i}.flac", RawAudio(path=good)) for i in range(5)
    ]
    jobs.insert(2, CacheJob("bad", tmp_path / "out" / "bad.flac", RawAudio(data=b"junk")))
    stats = cache_audio(jobs, workers=2)
    assert stats.decoded == 5
    assert list(stats.failed) == ["bad"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [f"u{i}.flac" for i in range(5)]


# --- Checks on cached files -------------------------------------------------------------


def test_audio_problem_accepts_a_good_file(tmp_path):
    path = write(tmp_path / "ok.flac", 2.0, 16_000, fmt="FLAC")
    assert audio_problem(path, expected_s=2.05, tolerance_s=0.1) is None


@pytest.mark.parametrize(
    ("make", "expected", "reason"),
    [
        (lambda p: None, 1.0, "missing"),
        (lambda p: p.write_bytes(b"junk"), 1.0, "unreadable"),
        (lambda p: write(p, 1.0, 8_000, fmt="FLAC"), 1.0, "sample rate 8000 Hz"),
        (lambda p: write(p, 1.0, 16_000, channels=2, fmt="FLAC"), 1.0, "2 channels"),
        (
            lambda p: write(p, 1.0, 16_000, fmt="FLAC"),
            1.5,
            "lasts 1.000 s; the metadata says 1.500",
        ),
    ],
    ids=["missing", "unreadable", "rate", "stereo", "duration"],
)
def test_audio_problem_reasons(tmp_path, make, expected, reason):
    path = tmp_path / "x.flac"
    make(path)
    problem = audio_problem(path, expected_s=expected, tolerance_s=0.1)
    assert problem is not None
    assert problem.startswith(reason)


def test_ffmpeg_version():
    assert ffmpeg_version()[0].isdigit() or ffmpeg_version().startswith("n")


def test_a_full_disk_stops_caching_instead_of_dropping_files(tmp_path, monkeypatch):
    from asr_eval.data import audio

    def full(*args, **kwargs):
        return subprocess.CompletedProcess(args, 1, b"", b"av_write: No space left on device\n")

    monkeypatch.setattr(audio.subprocess, "run", full)
    jobs = [CacheJob("u1", tmp_path / "u1.flac", RawAudio(data=b"x"))]
    with pytest.raises(OSError, match="disk full"):
        cache_audio(jobs, workers=1)


def test_a_truncated_file_with_an_intact_header_is_unreadable(tmp_path):
    # soundfile.info alone passes a FLAC cut to a third of its bytes.
    path = write(tmp_path / "cut.flac", 5.0, 16_000, fmt="FLAC")
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 3])
    assert soundfile.info(str(path)).frames == 80_000  # the header still says 5 s
    problem = audio_problem(path, expected_s=5.0, tolerance_s=0.1)
    assert problem is not None
    assert problem.startswith(("unreadable", "decodes to"))


def test_audio_problems_checks_many_files_at_once(tmp_path):
    from asr_eval.data.audio import audio_problems

    good = write(tmp_path / "good.flac", 1.0, 16_000, fmt="FLAC")
    items = [("a", good, 1.0), ("b", tmp_path / "missing.flac", 1.0), ("c", good, 3.0)]
    problems = audio_problems(items, tolerance_s=0.1, workers=2)
    assert set(problems) == {"b", "c"}
    assert problems["b"] == "missing"


def test_read_samples_gives_float32_mono_at_full_length(tmp_path):
    path = write(tmp_path / "a.flac", 0.5, SAMPLE_RATE, fmt="FLAC")
    samples = read_samples(path)
    assert samples.dtype == np.float32
    assert samples.shape == (8000,)
    # 16-bit FLAC of a 0.3-amplitude tone: the peak comes back within one quantization step.
    assert abs(float(np.abs(samples).max()) - 0.3) < 1 / 32768


@pytest.mark.parametrize(
    ("rate", "channels", "message"),
    [(48_000, 1, "48000 Hz with 1 channels"), (SAMPLE_RATE, 2, "16000 Hz with 2 channels")],
)
def test_read_samples_refuses_anything_but_16k_mono(tmp_path, rate, channels, message):
    path = write(tmp_path / "a.flac", 0.1, rate, channels=channels, fmt="FLAC")
    with pytest.raises(AudioError, match=message):
        read_samples(path)
