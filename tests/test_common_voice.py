"""Common Voice adapter: accent buckets, the two extraction passes, records and the build.

The fixture archive copies the real layout and member order: the README and clip durations
first, then every clip, then the TSVs. It includes clips that no split uses.
"""

import copy
import hashlib
import io
import json
import re
import subprocess
import tarfile
from contextlib import contextmanager

import numpy as np
import pytest
import soundfile
import yaml

from asr_eval import settings
from asr_eval.config import AccentMap, SlicesConfig, accent_label_digest
from asr_eval.data.audio import probe
from asr_eval.data.build import build, check
from asr_eval.data.common_voice import (
    CommonVoiceAdapter,
    CommonVoiceError,
    accent_bucket,
    archive_path,
    format_inventory,
    label_inventory,
    read_tsv,
)
from asr_eval.data.download import HttpResponse, marker_path
from asr_eval.data.manifest import read_jsonl

RELEASE = "cv-corpus-27.0-2026-09-11"
CARIBE = "Caribe: Cuba, Venezuela, Puerto Rico"
RIO = "Rioplatense: Argentina, Uruguay"
HEADER = [
    "client_id",
    "path",
    "sentence_id",
    "sentence",
    "sentence_domain",
    "up_votes",
    "down_votes",
    "age",
    "gender",
    "accents",
    "variant",
    "locale",
    "segment",
]
# An invented label, standing for one a contributor typed: the map holds only its digest.
TYPED = "hablo como mi abuela de la sierra"
BUCKETS = {
    "mexico": {"predefined": ["México"]},
    "caribe": {"predefined": [CARIBE]},
    "rioplatense": {"predefined": [RIO]},
    "other": {"typed": [accent_label_digest(TYPED)]},
}
ACCENT_MAP = AccentMap(release=RELEASE, locales={"es": {"buckets": BUCKETS}})


@pytest.fixture(scope="module")
def mp3(tmp_path_factory):
    """One MP3 clip (bytes, duration in ms), shared by every fixture row."""
    folder = tmp_path_factory.mktemp("mp3")
    wav = folder / "a.wav"
    soundfile.write(str(wav), 0.2 * np.sin(np.arange(48_000) / 9), 48_000)
    path = folder / "a.mp3"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(wav), "-ar", "48000", str(path)],
        check=True,
    )
    return path.read_bytes(), round(probe_mp3(path) * 1000)


def probe_mp3(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return float(out)


# speaker -> (split, accents, clips)
SPEAKERS = {
    "aa01": ("test", "México", 3),
    "aa02": ("test", "México", 2),
    "aa03": ("test", f"México|{CARIBE}", 2),  # two regions: multiple
    "aa04": ("test", "", 2),  # unlabeled
    "aa05": ("test", f"{TYPED}|México", 1),  # other + one region: mexico
    "aa06": ("test", RIO, 1),
    "bb01": ("dev", "México", 2),
    "bb02": ("dev", "México", 1),
    "cc01": ("train", "México", 3),
    "cc02": ("train", RIO, 2),
}


def make_rows(extra_label=None):
    rows = {"train": [], "dev": [], "test": []}
    n = 0
    for speaker, (split, accents, clips) in SPEAKERS.items():
        for _ in range(clips):
            n += 1
            sentence = '"Hola", dijo.' if n == 1 else f"Frase número {n}."
            rows[split].append(
                [
                    speaker * 16,
                    f"common_voice_es_{n:08d}.mp3",
                    f"s{n}",
                    sentence,
                    "",
                    "2",
                    "0",
                    "",
                    "",
                    accents,
                    "",
                    "es",
                    "",
                ]
            )
    if extra_label:
        rows["train"][0][9] = extra_label
    return rows


def make_archive(path, mp3_bytes, duration_ms, rows):
    unused = ["common_voice_es_99999999.mp3"]  # a clip that is in no split
    clips = [r[1] for split in rows.values() for r in split] + unused

    def tsv(lines):
        return ("\n".join("\t".join(line) for line in lines) + "\n").encode()

    members = [
        ("README.md", b"# datasheet\n"),
        (
            "clip_durations.tsv",
            tsv([["clip", "duration[ms]"]] + [[c, str(duration_ms)] for c in clips]),
        ),
        *((f"clips/{c}", mp3_bytes) for c in sorted(clips)),
        ("dev.tsv", tsv([HEADER, *rows["dev"]])),
        ("other.tsv", tsv([HEADER])),
        ("test.tsv", tsv([HEADER, *rows["test"]])),
        ("train.tsv", tsv([HEADER, *rows["train"]])),
        ("validated.tsv", tsv([HEADER])),
    ]
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(f"{RELEASE}/es/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path.read_bytes()


def make_world(root, mp3, *, rows=None):
    archive = root / "common_voice" / "cv-es.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    data = make_archive(archive, *mp3, rows or make_rows())
    raw = copy.deepcopy(yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text()))
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    raw["sources"]["common_voice"]["datasets"]["es"]["file"] = {
        "path": "cv-es.tar.gz",
        "size": len(data),
        "digest": digest,
    }
    raw["rules"] = {
        "min_speakers": 2,
        "min_utterances": 2,
        "cap": 1000,
        "min_duration_s": 0.3,
        "max_duration_s": 30.0,
        "duration_tolerance_s": 0.1,
    }
    raw["slices"] = [
        {"name": f"es/cv/{b}", "source": "common_voice", "cv_locale": "es", "bucket": b,
         "language": "es", "locale": "es", "metric": "wer", "priority": b == "mexico"}
        for b in ("mexico", "rioplatense")
    ]  # fmt: skip
    marker_path(archive).write_text(digest + "\n")  # as if downloaded and verified
    return SlicesConfig.model_validate(raw)


@pytest.fixture
def world(tmp_path, mp3):
    config = make_world(tmp_path / "raw", mp3)
    lines = []
    adapter = CommonVoiceAdapter(config, tmp_path / "raw", lines.append, accent_map=ACCENT_MAP)
    return config, adapter, lines


LABELS = ACCENT_MAP.locales["es"].label_buckets()


@pytest.mark.parametrize(
    ("accents", "bucket"),
    [
        ("México", "mexico"),
        (f"México|{CARIBE}", "multiple"),
        ("", "unlabeled"),
        ("  ", "unlabeled"),
        (TYPED, "other"),
        (f"{TYPED}|México", "mexico"),
        ("México|México", "mexico"),
        (f" México | {TYPED} ", "mexico"),
    ],
)
def test_accent_bucket(accents, bucket):
    assert accent_bucket(accents, LABELS) == bucket


def test_accent_bucket_rejects_unmapped_labels():
    with pytest.raises(KeyError):
        accent_bucket("Klingon", LABELS)


def test_a_typed_label_is_matched_by_its_digest_and_never_stored():
    """The map knows a typed label only as a digest: the exact text finds its bucket, and
    the text itself is nowhere in the map."""
    assert LABELS[TYPED] == "other" and TYPED in LABELS
    assert TYPED not in list(LABELS) and accent_label_digest(TYPED) in list(LABELS)
    assert TYPED.upper() not in LABELS  # as the data spells it: no folding
    assert LABELS.is_predefined("México") and not LABELS.is_predefined(TYPED)
    assert TYPED not in repr(ACCENT_MAP)


def test_tsv_pass_takes_only_the_tsvs(world):
    _, adapter, lines = world
    adapter.extract_tsvs("es")
    folder = adapter.locale_dir("es")
    assert {p.name for p in folder.glob("*.tsv")} == {
        "train.tsv",
        "dev.tsv",
        "test.tsv",
        "clip_durations.tsv",
    }
    assert not (folder / "clips").exists()
    # A marker makes a rerun skip the pass.
    lines.clear()
    adapter.extract_tsvs("es")
    assert lines == []


def test_raw_audio_extracts_only_the_clips_asked_for(world):
    _, adapter, _ = world
    adapter.extract_tsvs("es")
    records = adapter.load()
    wanted = [r for r in records if r.split == "test"][:3]
    got = list(adapter.raw_audio(wanted))
    assert [r.id for r, _ in got] == [r.id for r in wanted]
    assert all(raw.path is not None and raw.path.is_file() for _, raw in got)
    on_disk = {p.name for p in (adapter.locale_dir("es") / "clips").iterdir()}
    assert on_disk == {str(r.meta["clip"]) for r in wanted}
    # Asking again extracts nothing more.
    assert adapter.extract_clips("es", on_disk) == 0


def test_a_leftover_temp_clip_is_replaced(world):
    _, adapter, _ = world
    adapter.extract_tsvs("es")
    clip = adapter.clip_path("es", "common_voice_es_00000001.mp3")
    clip.parent.mkdir(parents=True)
    clip.with_name(clip.name + ".tmp").write_bytes(b"half a clip from a crash")
    assert adapter.extract_clips("es", [clip.name]) == 1
    assert clip.read_bytes()[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3")  # an MP3, complete
    assert not clip.with_name(clip.name + ".tmp").exists()


def test_clips_missing_from_the_archive_are_an_error(world):
    _, adapter, _ = world
    adapter.extract_tsvs("es")
    with pytest.raises(CommonVoiceError, match="1 clips aren't in the archive"):
        adapter.extract_clips("es", ["common_voice_es_00000001.mp3", "nope.mp3"])


def test_clip_extraction_checks_disk_space(world):
    from asr_eval.diskspace import GB, DiskSpaceError, SpaceGuard

    _, adapter, _ = world
    adapter.extract_tsvs("es")
    adapter.guard = SpaceGuard(free=lambda path: (20 * GB, "/mnt/c"))
    with pytest.raises(DiskSpaceError, match="es: 1 clips"):
        adapter.extract_clips("es", ["common_voice_es_00000001.mp3"])


def test_extraction_needs_a_verified_archive(world):
    config, adapter, _ = world
    marker_path(archive_path(adapter.raw_dir, config.sources.common_voice.datasets["es"])).unlink()
    with pytest.raises(CommonVoiceError, match="isn't downloaded and verified"):
        adapter.extract_tsvs("es")


def test_tsv_fields_are_never_unquoted(world):
    _, adapter, _ = world
    adapter.extract_tsvs("es")
    rows = read_tsv(adapter.locale_dir("es") / "test.tsv")
    assert rows[0]["sentence"] == '"Hola", dijo.'


def test_load_builds_records_with_buckets(world, mp3):
    _, adapter, _ = world
    adapter.extract_tsvs("es")
    records = adapter.load()
    assert len(records) == sum(n for *_, n in SPEAKERS.values())
    first = next(r for r in records if r.id == "common_voice/es/common_voice_es_00000001")
    assert first.speaker_id == "aa01" * 16
    assert first.duration_s == mp3[1] / 1000
    assert first.meta["bucket"] == "mexico"
    buckets = {r.speaker_id[:4]: r.meta["bucket"] for r in records}
    assert buckets == {
        "aa01": "mexico",
        "aa02": "mexico",
        "aa03": "multiple",
        "aa04": "unlabeled",
        "aa05": "mexico",
        "aa06": "rioplatense",
        "bb01": "mexico",
        "bb02": "mexico",
        "cc01": "mexico",
        "cc02": "rioplatense",
    }
    assert any("test clips by accent bucket: mexico 6 (3 speakers)" in n for n in adapter.notes)


def test_unmapped_labels_stop_the_load_with_counts(tmp_path, mp3):
    config = make_world(tmp_path / "raw", mp3, rows=make_rows(extra_label="Klingon"))
    adapter = CommonVoiceAdapter(config, tmp_path / "raw", print, accent_map=ACCENT_MAP)
    adapter.extract_tsvs("es")
    digest = accent_label_digest("Klingon")
    with pytest.raises(
        CommonVoiceError, match=rf"'Klingon' \(sha256 {digest}\): train 1 clips/1 speakers"
    ) as stopped:
        adapter.load()
    assert "by its sha256, never by its text" in str(stopped.value)


def test_accent_map_must_match_the_release(world):
    config, adapter, _ = world
    adapter.extract_tsvs("es")
    other = AccentMap(release="cv-corpus-26.0", locales={"es": {"buckets": BUCKETS}})
    with pytest.raises(CommonVoiceError, match=re.escape("cv_accents.yaml is for cv-corpus-26.0")):
        CommonVoiceAdapter(config, adapter.raw_dir, print, accent_map=other).load()


def test_a_bucketed_locale_needs_its_own_accent_map(world):
    config, adapter, _ = world
    adapter.extract_tsvs("es")
    elsewhere = AccentMap(release=RELEASE, locales={"pt": {"buckets": {"other": {}}}})
    with pytest.raises(CommonVoiceError, match="no accent buckets for es"):
        CommonVoiceAdapter(config, adapter.raw_dir, print, accent_map=elsewhere).load()


def test_label_inventory_lists_clips_and_speakers(world):
    _, adapter, _ = world
    adapter.extract_tsvs("es")
    inventory = label_inventory(adapter.rows("es"))
    assert inventory["México"]["test"] == (8, 4)  # aa01 3 + aa02 2 + aa03 2 + aa05 1
    assert inventory["México"]["train"] == (3, 1)
    lines = list(format_inventory(inventory, LABELS))
    assert lines[0].endswith("\tlabel\tsha256")
    assert lines[1] == f"mexico\t8\t4\t3\t2\t3\t1\tMéxico\t{accent_label_digest('México')}"


def test_build_and_check(world, tmp_path):
    config, adapter, lines = world
    adapter.extract_tsvs("es")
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
    assert statuses == {"es/cv/mexico": "reported", "es/cv/rioplatense": "insufficient"}
    tsv = (manifests_dir / "slices" / "es" / "cv" / "mexico" / "test.tsv").read_text()
    assert "aa01" not in tsv  # client_ids stay out of git
    full = read_jsonl(data_dir / "manifests" / "es" / "cv" / "mexico" / "test.jsonl")
    assert {u.speaker_id[:4] for u in full} == {"aa01", "aa02", "aa05"}
    assert probe(data_dir / full[0].audio_path).sample_rate == 16_000
    # Only what the manifests need left the archive: mexico's 6 test and 3 dev clips. No
    # train clips, none from the insufficient slice, none unused.
    extracted = {p.name for p in (adapter.locale_dir("es") / "clips").iterdir()}
    dev = read_jsonl(data_dir / "manifests" / "es" / "cv" / "mexico" / "dev.jsonl")
    assert extracted == {str(u.meta["clip"]) for u in [*full, *dev]}
    assert len(extracted) == 9
    assert check(config, data_dir=data_dir, manifests_dir=manifests_dir, log=lines.append) == []


class ArchiveMdc:
    """MDC's API plus storage, serving one archive."""

    def __init__(self, data, filename):
        self.data, self.filename = data, filename

    def post(self, url, headers):
        body = {
            "downloadUrl": "https://storage.example/a?sig=x",
            "sizeBytes": str(len(self.data)),
            "checksum": hashlib.sha256(self.data).hexdigest(),
            "filename": self.filename,
            "expiresAt": "",
        }
        return 200, {}, json.dumps(body).encode()

    @contextmanager
    def get(self, url, headers):
        yield HttpResponse(200, {}, io.BytesIO(self.data))


def test_download_then_extract(tmp_path, mp3):
    config = make_world(tmp_path / "staging", mp3)
    data = (tmp_path / "staging" / "common_voice" / "cv-es.tar.gz").read_bytes()
    adapter = CommonVoiceAdapter(
        config, tmp_path / "raw", print, accent_map=ACCENT_MAP, locales=["es"], api_key="k"
    )
    adapter.download(ArchiveMdc(data, "cv-es.tar.gz"))
    assert (adapter.locale_dir("es") / "test.tsv").exists()
    assert not (adapter.locale_dir("es") / "clips").exists()  # clips come at build time
    assert len(adapter.load()) == sum(n for *_, n in SPEAKERS.values())


def test_a_build_of_some_locales_keeps_the_other_slices(world, tmp_path):
    config, adapter, lines = world
    adapter.extract_tsvs("es")
    raw = config.model_dump()
    raw["slices"].append(
        {
            "name": "ja/cv",
            "source": "common_voice",
            "cv_locale": "ja",
            "language": "ja",
            "locale": "ja",
            "metric": "cer",
        }
    )
    config = SlicesConfig.model_validate(raw)
    data_dir, manifests_dir = tmp_path / "data", tmp_path / "manifests"
    manifests_dir.mkdir()
    (manifests_dir / "build_report.json").write_text(
        json.dumps(
            {"sources": {}, "slices": {"ja/cv": {"status": "reported", "source": "common_voice"}}}
        )
    )
    es_only = CommonVoiceAdapter(
        config, adapter.raw_dir, lines.append, accent_map=ACCENT_MAP, locales=["es"]
    )
    (result,) = build(
        [es_only],
        config,
        data_dir=data_dir,
        manifests_dir=manifests_dir,
        workers=2,
        log=lines.append,
    )
    assert [b.spec.name for b in result.slices] == ["es/cv/mexico", "es/cv/rioplatense"]
    report = json.loads((manifests_dir / "build_report.json").read_text())
    assert report["slices"]["ja/cv"] == {"status": "reported", "source": "common_voice"}
