"""FLEURS adapter on a tiny FLEURS-shaped fixture built at test time (TSVs + tar.gz of WAVs)."""

import copy
import hashlib
import io
import tarfile
from contextlib import contextmanager

import numpy as np
import pytest
import soundfile
import yaml

from asr_eval import settings
from asr_eval.config import SlicesConfig
from asr_eval.data.build import build, check
from asr_eval.data.download import HttpResponse, hf_url, is_verified
from asr_eval.data.fleurs import FleursAdapter, FleursFormatError, parse_tsv

RULES = {
    "min_speakers": 10,
    "min_utterances": 3,
    "cap": 1000,
    "min_duration_s": 0.3,
    "max_duration_s": 30.0,
    "duration_tolerance_s": 0.1,
}


def float_wav(seconds):
    buffer = io.BytesIO()
    samples = (0.2 * np.sin(np.arange(int(seconds * 16_000)) / 7)).astype(np.float32)
    soundfile.write(buffer, samples, 16_000, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def row(sentence, name, raw, seconds, gender="FEMALE"):
    samples = int(seconds * 16_000)
    return "\t".join([sentence, name, raw, raw.lower(), "c h a r s", str(samples), gender])


# (split, sentence id, file name, raw transcription, seconds)
ROWS = [
    ("dev", "11", "101.wav", "Hello there.", 1.0),
    ("dev", "11", "102.wav", "Hello there.", 1.2),
    ("dev", "12", "103.wav", 'He said "hi" to me', 0.8),
    ("dev", "13", "104.wav", "A long one.", 31.0),  # over 30 s: excluded
    ("test", "21", "201.wav", "Testing, one two.", 1.0),
    ("test", "22", "202.wav", "Numbers 1, 2, 3.", 1.5),
    ("test", "22", "203.wav", "Numbers 1, 2, 3.", 1.1),
]


def git_sha1(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def make_fleurs(root, subset="en_us", rows=ROWS):
    """Write data/<subset>/{dev,test}.tsv and audio/{dev,test}.tar.gz; return their bytes."""
    files = {}
    for split in ("dev", "test"):
        lines = [row(s, n, raw, sec) for sp, s, n, raw, sec in rows if sp == split]
        files[f"data/{subset}/{split}.tsv"] = ("\n".join(lines) + "\n").encode()
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for sp, _, name, _, seconds in rows:
                if sp != split or seconds > 30:
                    continue
                data = float_wav(seconds)
                info = tarfile.TarInfo(f"{split}/{name}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        files[f"data/{subset}/audio/{split}.tar.gz"] = buffer.getvalue()
    for path, data in files.items():
        dest = root / "fleurs" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return files


def fixture_config(files):
    raw = copy.deepcopy(yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text()))
    pins = []
    for path, data in files.items():
        if path.endswith(".tsv"):
            digest = f"git-sha1:{git_sha1(data)}"
        else:
            digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        pins.append({"path": path, "size": len(data), "digest": digest})
    raw["sources"]["fleurs"]["files"] = pins
    raw["rules"] = RULES
    raw["slices"] = [
        {
            "name": "en/fleurs",
            "source": "fleurs",
            "subset": "en_us",
            "language": "en",
            "locale": "en-US",
            "metric": "wer",
        }
    ]
    return SlicesConfig.model_validate(raw)


@pytest.fixture
def world(tmp_path):
    files = make_fleurs(tmp_path / "raw")
    config = fixture_config(files)
    lines = []
    return config, FleursAdapter(config, tmp_path / "raw", lines.append), files, lines


def test_parse_tsv_keeps_unescaped_quotes_and_raw_text():
    text = row("12", "103.wav", 'He said "hi" to me', 0.8) + "\n"
    (record,) = parse_tsv(text, subset="en_us", split="dev")
    assert record.ref_text == 'He said "hi" to me'
    assert record.id == "fleurs/en_us/103"
    assert record.speaker_id is None
    assert record.duration_s == pytest.approx(0.8)
    assert record.meta == {
        "subset": "en_us",
        "sentence_id": "12",
        "gender": "female",
        "file_name": "103.wav",
    }
    assert record.audio_path == "audio16k/fleurs/en_us/103.flac"


def test_parse_tsv_rejects_a_bad_line():
    with pytest.raises(FleursFormatError, match="line 2: 3 fields"):
        parse_tsv(row("1", "a.wav", "x", 1.0) + "\na\tb\tc\n", subset="en_us", split="dev")


def test_load_reads_dev_and_test_only(world):
    _, adapter, _, _ = world
    records = adapter.load()
    assert {r.split for r in records} == {"dev", "test"}
    assert len(records) == len(ROWS)
    assert any("evaluation-only" in note for note in adapter.notes)


def test_raw_audio_streams_only_requested_members(world):
    _, adapter, _, lines = world
    records = adapter.load()
    wanted = [r for r in records if r.id in ("fleurs/en_us/102", "fleurs/en_us/202")]
    got = list(adapter.raw_audio(wanted))
    assert sorted(r.id for r, _ in got) == ["fleurs/en_us/102", "fleurs/en_us/202"]
    assert all(raw.data[:4] == b"RIFF" for _, raw in got)
    missing = next(r for r in records if r.id == "fleurs/en_us/104")  # not in the archive
    assert list(adapter.raw_audio([missing])) == []
    assert any("1 files missing" in line for line in lines)


def test_build_and_check_on_the_fixture(world, tmp_path):
    config, adapter, _, lines = world
    data_dir, manifests_dir = tmp_path / "data", tmp_path / "manifests"
    (result,) = build(
        [adapter],
        config,
        data_dir=data_dir,
        manifests_dir=manifests_dir,
        workers=2,
        log=lines.append,
    )
    (fleurs,) = result.slices
    assert fleurs.status == "reported"
    dev, test = fleurs.splits["dev"], fleurs.splits["test"]
    assert dev.excluded["too_long"] == 1
    assert len(dev.records) == 3
    assert len(test.records) == 3
    assert any("can't be checked" in c for c in result.checks)
    assert check(config, data_dir=data_dir, manifests_dir=manifests_dir, log=lines.append) == []


class FakeHub:
    def __init__(self, files, config):
        source = config.sources.fleurs
        self.by_url = {hf_url(source.repo_id, source.revision, p): d for p, d in files.items()}
        self.urls = []

    @contextmanager
    def get(self, url, headers):
        self.urls.append(url)
        yield HttpResponse(200, {}, io.BytesIO(self.by_url[url]))


def test_download_fetches_pinned_files_from_the_hub(world, tmp_path):
    config, _, files, lines = world
    adapter = FleursAdapter(config, tmp_path / "fresh", lines.append)
    hub = FakeHub(files, config)
    adapter.download(hub)
    assert len(hub.urls) == 4
    assert all("/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/" in url for url in hub.urls)
    for dest, remote in adapter.planned_downloads():
        assert is_verified(dest, remote)


def test_real_config_plans_four_pinned_files_per_language(tmp_path):
    from asr_eval.config import fleurs_files, load_slices_config

    adapter = FleursAdapter(load_slices_config(), tmp_path, print)
    planned = adapter.planned_downloads()
    # {dev, test} x {tsv, audio} for every FLEURS language with a slice. The expected set
    # comes from the config, so adding a language there needs no change here.
    expected = {path for subset in adapter.subsets() for path in fleurs_files(subset)}
    assert {remote.path for _, remote in planned} == expected
    assert len(planned) == 4 * len(adapter.subsets())
    assert {"en_us", "ja_jp", "ko_kr", "fr_fr", "pt_br"} <= set(adapter.subsets())
