"""SLURP adapter on a tiny fixture written at test time: test.jsonl, metadata.json and an
archive of FLAC files, plus the requests its recordings join to."""

import hashlib
import io
import json
import tarfile
from contextlib import contextmanager

import numpy as np
import pytest
import soundfile
from requests_fixture import git_sha1, many_requests, repo_config, set_requests, write_requests_to

from asr_eval.config import SlicesConfig
from asr_eval.data.build import build, check
from asr_eval.data.download import HttpResponse, is_verified
from asr_eval.data.manifest import read_jsonl
from asr_eval.data.massive_agents import MassiveAgents
from asr_eval.data.slurp import SlurpAdapter, SlurpFormatError, github_url, speaker_kind

RULES = {
    "min_speakers": 1,
    "min_utterances": 1,
    "cap": 1000,
    "min_duration_s": 0.3,
    "max_duration_s": 30.0,
    "duration_tolerance_s": 0.1,
}
REQUESTS = many_requests(10)  # en-US requests 1..10
# (SLURP ID, sentence, [(file, speaker code)]). Every recording is marked correct, except
# the two in NOT_CORRECT: one in test.jsonl, one only in metadata.json.
SENTENCES = [
    (
        1,
        "request 1",
        [
            ("audio-101-headset.flac", "FE-001"),
            ("audio-101.flac", "FE-001"),
            ("audio-102-headset.flac", "MO-002"),
        ],
    ),
    (2, "request two", [("audio-201-headset.flac", "FO-004")]),  # respelled in the request
    (
        3,
        "request 3",
        [
            ("audio--301-headset.flac", "UNK-003"),
            ("audio-302.flac", "ME-005"),
            ("audio-303-headset.flac", "FE-001"),
            ("audio-304-headset.flac", "ME-005"),
        ],
    ),
    (77, "no such request", [("audio-771-headset.flac", "ME-005")]),
]
NOT_CORRECT = {"test.jsonl": "audio-303-headset.flac", "metadata.json": "audio-304-headset.flac"}


def flac(seconds):
    buffer = io.BytesIO()
    samples = (0.2 * np.sin(np.arange(int(seconds * 16_000)) / 7)).astype(np.float32)
    soundfile.write(buffer, samples, 16_000, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


def status(file, where):
    return "wrong_text" if NOT_CORRECT[where] == file else "correct"


def make_files():
    test = "".join(
        json.dumps(
            {
                "slurp_id": i,
                "sentence": s,
                "recordings": [{"file": f, "status": status(f, "test.jsonl")} for f, _ in recs],
            }
        )
        + "\n"
        for i, s, recs in SENTENCES
    ).encode()
    metadata = json.dumps(
        {
            str(i): {
                "recordings": {
                    f: {"usrid": u, "status": status(f, "metadata.json")} for f, u in recs
                }
            }
            for i, _, recs in SENTENCES
        }
    ).encode()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for _, _, recs in SENTENCES:
            for name, _ in recs:
                data = flac(1.0)
                info = tarfile.TarInfo(f"slurp_real/{name}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return {"test.jsonl": test, "metadata.json": metadata, "slurp_real.tar.gz": archive.getvalue()}


def fixture_config(files, raw_dir):
    raw = repo_config()
    write_requests_to(raw_dir, set_requests(raw, {"en-US": REQUESTS}, dev_one_in=2))
    archive = files["slurp_real.tar.gz"]
    raw["sources"]["slurp"].update(
        files=[
            {
                "path": f"dataset/slurp/{n}",
                "size": len(files[n]),
                "digest": f"git-sha1:{git_sha1(files[n])}",
            }
            for n in ("test.jsonl", "metadata.json")
        ],
        audio={
            "path": "slurp_real.tar.gz",
            "size": len(archive),
            "digest": f"md5:{hashlib.md5(archive).hexdigest()}",
        },
        audio_connections=2,
    )
    raw["rules"] = RULES
    raw["slices"] = [
        {
            "name": f"en/slurp/{kind}",
            "source": "slurp",
            "speakers": kind,
            "language": "en",
            "locale": "en",
            "metric": "wer",
        }
        for kind in ("native", "nonnative")
    ]
    return SlicesConfig.model_validate(raw)


class Server:
    """GitHub for the two text files, and Zenodo for the archive, which it serves in ranges."""

    def __init__(self, config, files):
        source = config.sources.slurp
        self.by_url = {
            github_url(source.repo, source.revision, f"dataset/slurp/{name}"): files[name]
            for name in ("test.jsonl", "metadata.json")
        }
        self.by_url[f"{source.audio_base}/slurp_real.tar.gz"] = files["slurp_real.tar.gz"]
        self.ranges = 0

    @contextmanager
    def get(self, url, headers):
        data = self.by_url[url]
        if "Range" in headers:
            start, end = headers["Range"].removeprefix("bytes=").split("-")
            self.ranges += 1
            yield HttpResponse(206, {}, io.BytesIO(data[int(start) : int(end) + 1]))
        else:
            yield HttpResponse(200, {}, io.BytesIO(data))


@pytest.fixture
def world(tmp_path):
    files = make_files()
    config = fixture_config(files, tmp_path / "raw")
    lines = []
    adapter = SlurpAdapter(config, tmp_path / "raw", lines.append)
    adapter.download(Server(config, files))
    return config, adapter, files, lines


def test_speaker_codes_give_first_language_and_gender():
    assert speaker_kind("FE-488") == ("native", "female")
    assert speaker_kind("MO-030") == ("nonnative", "male")
    assert speaker_kind("UNK-323") == ("unknown", "unknown")
    with pytest.raises(SlurpFormatError, match="unexpected SLURP speaker code"):
        speaker_kind("XX-1")


def test_download_verifies_everything_and_extracts_only_headset_recordings(world):
    _, adapter, _, lines = world
    for dest, remote in adapter.planned_downloads():
        assert is_verified(dest, remote)
    extracted = sorted(p.name for p in adapter.audio_dir.iterdir())
    assert extracted == [
        "audio--301-headset.flac",
        "audio-101-headset.flac",
        "audio-102-headset.flac",
        "audio-201-headset.flac",
        "audio-304-headset.flac",
        "audio-771-headset.flac",
    ]
    assert any("6 recordings extracted" in line for line in lines)
    assert adapter.extract_audio() == 0  # a second run has nothing left to do


def test_the_archive_is_fetched_in_ranges(tmp_path):
    files = make_files()
    config = fixture_config(files, tmp_path / "raw")
    server = Server(config, files)
    SlurpAdapter(config, tmp_path / "raw", print).download(server)
    assert server.ranges >= 1


def test_load_reads_headset_recordings_with_speaker_kind_split_and_join(world):
    _, adapter, _, _ = world
    records = {r.meta["file_name"]: r for r in adapter.load()}
    assert sorted(records) == [
        "audio--301-headset.flac",
        "audio-101-headset.flac",
        "audio-102-headset.flac",
        "audio-201-headset.flac",
        "audio-771-headset.flac",
    ]
    first = records["audio-101-headset.flac"]
    assert first.id == "slurp/audio-101-headset"
    assert first.speaker_id == "FE-001"
    assert first.ref_text == "request 1"
    assert first.duration_s == pytest.approx(1.0)
    assert (first.meta["speaker_kind"], first.meta["gender"]) == ("native", "female")
    assert first.meta["microphone"] == "headset" and first.meta["massive_id"] == "1"
    assert first.meta["has_request"] and first.meta["text_matches_request"]
    assert records["audio-201-headset.flac"].meta["text_matches_request"] is False
    assert records["audio-771-headset.flac"].meta["has_request"] is False
    dev = MassiveAgents(adapter.config, adapter.raw_dir, print).dev_ids()
    for record in records.values():
        expected = "dev" if record.meta["massive_id"] in dev else "test"
        assert record.split == expected
    assert {r.split for r in records.values()} <= {"dev", "test"}  # evaluation only


def test_slices_are_native_and_nonnative_and_unknown_speakers_are_in_neither(world):
    config, adapter, _, _ = world
    records = adapter.load()
    native, nonnative = (adapter.select(spec, records) for spec in config.slices)
    assert sorted(r.meta["file_name"] for r in native) == ["audio-101-headset.flac"]
    assert sorted(r.meta["file_name"] for r in nonnative) == [
        "audio-102-headset.flac",
        "audio-201-headset.flac",
    ]


def test_notes_say_what_joins_and_who_speaks(world):
    _, adapter, _, _ = world
    adapter.load()
    assert adapter.notes == [
        "only recordings marked 'correct' in test.jsonl and in metadata.json are used; 2 headset"
        " recordings of the test split are marked otherwise",
        "5 headset recordings in SLURP's test split; 4 are recordings of en-US tool-call"
        " requests, covering 3 of 10 requests; the rest are in no slice",
        "native speakers: 1 recordings by 1 speakers (1 female)",
        "nonnative speakers: 2 recordings by 2 speakers (1 female, 1 male)",
        "unknown speakers: 1 recordings by 1 speakers (1 unknown) (in no slice: the speaker code"
        " doesn't give a first language)",
        "1 of the 4 joined recordings have a reference text that differs from the request's"
        " text in MASSIVE (respellings such as 'p. m.' and 'color')",
    ]


def test_build_and_check_keep_speaker_codes_out_of_git(world, tmp_path):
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
    assert any("speaker disjointness is not asserted" in c for c in result.checks)
    committed = "".join(p.read_text() for p in (manifests_dir / "slices" / "en").rglob("*.tsv"))
    assert "slurp/audio-10" in committed
    assert "FE-001" not in committed and "MO-002" not in committed
    manifests = list((data_dir / "manifests" / "en" / "slurp").rglob("*.jsonl"))
    utterances = [utt for path in manifests for utt in read_jsonl(path)]
    assert {utt.speaker_id for utt in utterances} == {"FE-001", "MO-002", "FO-004"}
    assert check(config, data_dir=data_dir, manifests_dir=manifests_dir, log=lines.append) == []


def test_load_before_extraction_says_what_to_run(tmp_path):
    files = make_files()
    config = fixture_config(files, tmp_path / "raw")
    adapter = SlurpAdapter(config, tmp_path / "raw", print)
    for name in ("test.jsonl", "metadata.json"):
        dest = tmp_path / "raw" / "slurp" / "dataset" / "slurp" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(files[name])
    with pytest.raises(SlurpFormatError, match="run asr-eval data download slurp"):
        adapter.load()
    with pytest.raises(SlurpFormatError, match=r"isn't downloaded and verified yet"):
        adapter.extract_audio()


def test_only_recordings_marked_correct_in_both_files_count(world):
    _, adapter, _, _ = world
    names = {r.meta["file_name"] for r in adapter.load()}
    assert "audio-303-headset.flac" not in names  # not correct in test.jsonl
    assert "audio-304-headset.flac" not in names  # not correct in metadata.json
    assert adapter.not_correct == 1 and len(names) == 5
