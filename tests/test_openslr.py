"""OpenSLR adapter: speaker IDs, the speaker split, exclusions and audio, on a generated fixture."""

import copy
import hashlib
import io
import zipfile
from collections import Counter
from contextlib import contextmanager

import numpy as np
import pytest
import soundfile
import yaml

from asr_eval import settings
from asr_eval.config import SlicesConfig
from asr_eval.data.build import build, check
from asr_eval.data.download import HttpResponse, is_verified
from asr_eval.data.openslr_latam import (
    OpenSlrAdapter,
    OpenSlrFormatError,
    parse_line_index,
    speaker_of,
)


def wav(seconds=0.5, rate=48_000):
    buffer = io.BytesIO()
    soundfile.write(
        buffer, 0.1 * np.ones(int(seconds * rate)), rate, format="WAV", subtype="PCM_16"
    )
    return buffer.getvalue()


def file_id(country, gender, speaker, n):
    return f"{country}{gender}_{speaker:05d}_{n:011d}"


def make_corpus(root, country, resource, speakers, *, utts=3, rate=48_000):
    """speakers: {"female": [numbers], "male": [numbers]} -> pinned file entries."""
    folder = root / "openslr" / str(resource)
    folder.mkdir(parents=True, exist_ok=True)
    pins = []
    for gender, numbers in speakers.items():
        lines, buffer = [], io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for number in numbers:
                for n in range(utts):
                    fid = file_id(country, gender[0], number, n)
                    archive.writestr(f"{fid}.wav", wav(rate=rate))
                    lines.append(f"{fid}\tFrase número {n} de {number} ")  # trailing space kept
        files = {
            f"es_{country}_{gender}.zip": buffer.getvalue(),
            f"line_index_{gender}.tsv": ("\n".join(lines) + "\n").encode(),
        }
        for name, data in files.items():
            (folder / name).write_bytes(data)
            pins.append(
                {"path": name, "size": len(data), "digest": "md5:" + hashlib.md5(data).hexdigest()}
            )
    return {"resource": resource, "files": pins}


def make_world(root, *, ar_rate=48_000):
    ar = make_corpus(
        root, "ar", 61, {"female": [*range(1, 12), 9999], "male": list(range(1, 7))}, rate=ar_rate
    )
    pr = make_corpus(root, "pr", 74, {"female": list(range(1, 6))})
    raw = copy.deepcopy(yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text()))
    raw["sources"]["openslr"]["corpora"] = {"ar": ar, "pr": pr}
    raw["sources"]["openslr"]["exclude_speakers"] = {"arf_09999": "weather-message reader"}
    raw["rules"] = {
        "min_speakers": 10,
        "min_utterances": 20,
        "cap": 1000,
        "min_duration_s": 0.3,
        "max_duration_s": 30.0,
        "duration_tolerance_s": 0.1,
    }
    raw["slices"] = [
        {"name": f"es/slr/{c}", "source": "openslr", "country": c, "language": "es",
         "locale": f"es-{c.upper()}", "metric": "wer"}
        for c in ("ar", "pr")
    ]  # fmt: skip
    return SlicesConfig.model_validate(raw)


@pytest.fixture
def world(tmp_path):
    config = make_world(tmp_path / "raw")
    lines = []
    return config, OpenSlrAdapter(config, tmp_path / "raw", lines.append), lines


def test_speaker_keeps_the_prefix():
    assert speaker_of("arf_05679_01463815283") == "arf_05679"
    assert speaker_of("arf_05223_00000000001") != speaker_of("arm_05223_00000000001")
    with pytest.raises(OpenSlrFormatError):
        speaker_of("arf_5679_1")


def test_line_index_keeps_raw_text():
    rows = parse_line_index("arf_00001_00000000001\tHola  mundo \n\n", name="x.tsv")
    assert rows == [("arf_00001_00000000001", "Hola  mundo ")]
    with pytest.raises(OpenSlrFormatError, match="line 1: no tab"):
        parse_line_index("no tab here\n", name="x.tsv")


def test_load_splits_each_country_by_speaker(world):
    _, adapter, _ = world
    records = adapter.load()
    ar = [r for r in records if r.meta["country"] == "ar"]
    speakers = {r.speaker_id: r.split for r in ar}
    assert Counter(speakers.values()) == {"test": 10, "dev": 4, "train": 3}
    test_genders = Counter(r.meta["gender"] for r in ar if r.split == "test")
    assert sum(test_genders.values()) == 30  # 10 speakers x 3 utterances
    assert all(r.duration_s == pytest.approx(0.5) for r in records)
    assert "arf_09999" not in speakers
    assert any("dropped 3 utterances of 1 excluded" in note for note in adapter.notes)


def test_too_few_speakers_all_go_to_train(world):
    _, adapter, _ = world
    pr = [r for r in adapter.load() if r.meta["country"] == "pr"]
    assert {r.split for r in pr} == {"train"}
    assert any("5 speakers can't fill 10 test and 4 dev seats" in n for n in adapter.notes)


def test_split_table(world):
    _, adapter, _ = world
    adapter.load()
    lines = adapter.split_tables()["openslr_speakers.tsv"].splitlines()
    assert lines[0] == "speaker\tcountry\tgender\tsplit"
    assert len(lines) == 1 + 17 + 5
    assert "arf_00001\tar\tfemale\t" in "\n".join(lines)


def test_unexpected_sample_rate_is_rejected(tmp_path):
    config = make_world(tmp_path / "raw", ar_rate=44_100)
    with pytest.raises(OpenSlrFormatError, match="44100 Hz"):
        OpenSlrAdapter(config, tmp_path / "raw", print).load()


def test_line_without_audio_is_rejected(world, tmp_path):
    _, adapter, _ = world
    index = tmp_path / "raw" / "openslr" / "74" / "line_index_female.tsv"
    index.write_text(index.read_text() + "prf_00001_99999999999\tSin audio\n")
    with pytest.raises(OpenSlrFormatError, match="no audio for prf_00001_99999999999"):
        adapter.load()


def test_build_and_check(world, tmp_path):
    config, adapter, lines = world
    data_dir, manifests_dir = tmp_path / "data", tmp_path / "manifests"
    (result,) = build(
        [adapter],
        config,
        data_dir=data_dir,
        manifests_dir=manifests_dir,
        workers=4,
        log=lines.append,
    )
    statuses = {b.spec.name: b.status for b in result.slices}
    assert statuses == {"es/slr/ar": "reported", "es/slr/pr": "insufficient"}
    assert (manifests_dir / "splits" / "openslr_speakers.tsv").exists()
    test_tsv = (manifests_dir / "slices" / "es" / "slr" / "ar" / "test.tsv").read_text()
    assert test_tsv.splitlines()[1].split("\t")[1].startswith("ar")  # speaker IDs committed
    assert check(config, data_dir=data_dir, manifests_dir=manifests_dir, log=lines.append) == []


class Mirror:
    def __init__(self, root, dead_host):
        self.root, self.dead_host, self.urls = root, dead_host, []

    @contextmanager
    def get(self, url, headers):
        self.urls.append(url)
        if self.dead_host in url:
            yield HttpResponse(404, {}, io.BytesIO(b""))
            return
        resource, name = url.split("/")[-2:]
        data = (self.root / resource / name).read_bytes()
        if "Range" in headers:
            first, _, last = headers["Range"].removeprefix("bytes=").partition("-")
            data = data[int(first) : int(last) + 1 if last else None]
            yield HttpResponse(206, {}, io.BytesIO(data))
            return
        yield HttpResponse(200, {}, io.BytesIO(data))


def test_download_falls_back_to_the_next_mirror(world, tmp_path):
    config, _, lines = world
    adapter = OpenSlrAdapter(config, tmp_path / "fresh", lines.append)
    adapter.download(Mirror(tmp_path / "raw" / "openslr", dead_host="www.openslr.org"))
    for dest, remote in adapter.planned_downloads():
        assert is_verified(dest, remote)
    # The zips come in parallel ranges (rotating mirrors), the line indexes in one stream.
    assert any("trying openslr.trmal.net" in line for line in lines)
    assert any("chunks done; fetching" in line for line in lines)
