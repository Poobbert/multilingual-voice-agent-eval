"""Speech-MASSIVE adapter on a tiny parquet fixture written at test time, and the gated
Hugging Face download path it uses."""

import hashlib
import io
from contextlib import contextmanager

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile
from requests_fixture import many_requests, repo_config, set_requests, write_requests_to

from asr_eval.config import SlicesConfig
from asr_eval.data.build import BuildError, build, check, check_disjoint
from asr_eval.data.download import (
    DataAccessError,
    HttpResponse,
    UrllibHttp,
    hf_url,
    is_verified,
)
from asr_eval.data.manifest import read_jsonl
from asr_eval.data.speech_massive import (
    SpeechMassiveAdapter,
    SpeechMassiveFormatError,
    market_of,
    utterance_id,
)

RULES = {
    "min_speakers": 2,
    "min_utterances": 3,
    "cap": 1000,
    "min_duration_s": 0.3,
    "max_duration_s": 30.0,
    "duration_tolerance_s": 0.1,
}
REPO = "FBK-MT/Speech-MASSIVE-test"


def wav(seconds):
    buffer = io.BytesIO()
    samples = (0.2 * np.sin(np.arange(int(seconds * 16_000)) / 7)).astype(np.float32)
    soundfile.write(buffer, samples, 16_000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def row(massive_id, text, speaker, seconds, *, locale="es-ES", partition="test", **flags):
    born = flags.get("born", "Mexico")
    return {
        "id": massive_id,
        "locale": locale,
        "partition": partition,
        "utt": text,
        "scenario_str": "alarm",
        "intent_str": "alarm_set",
        "is_validated": flags.get("validated", True),
        "is_transcript_reported": flags.get("reported", False),
        "speaker_id": speaker,
        "speaker_sex": "Female",
        "speaker_age": "31",
        "speaker_country_of_birth": born,
        "speaker_country_of_residence": "Spain",
        "speaker_first_language": "Spanish",
        "audio": {"bytes": wav(seconds), "path": f"test/{massive_id}.wav"},
    }


# The market has requests 1..10; requests 1, 2, 3, 5 and 9 have a recording, and so does
# MASSIVE ID 77, which is no tool-call request.
REQUESTS = many_requests(10)
ROWS = [
    row("1", "request 1", "spk_a", 1.0),
    row("2", "request 2", "spk_a", 0.5),
    row("3", "pedido tres", "spk_b", 1.5, validated=False),  # text differs from the request
    row("5", "request 5", "spk_b", 1.2),
    row("9", "request 9", "spk_c", 2.0, reported=True, born="Spain"),
    row("77", "sin petición", "spk_d", 1.0),
]


def parquet_bytes(rows):
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    return buffer.getvalue()


def fixture_config(files, *, slices=True, raw_dir=None):
    raw = repo_config()
    request_files = set_requests(raw, {"es-ES": REQUESTS}, dev_one_in=2)
    if raw_dir is not None:
        write_requests_to(raw_dir, request_files)
    raw["sources"]["speech_massive"]["files"] = [
        {"path": p, "size": len(d), "digest": f"sha256:{hashlib.sha256(d).hexdigest()}"}
        for p, d in files.items()
    ]
    raw["rules"] = RULES
    base = {"source": "speech_massive", "market": "es-ES", "language": "es", "locale": "es-ES",
            "metric": "wer"}  # fmt: skip
    raw["slices"] = (
        [
            {**base, "name": "es-es/smassive"},
            {**base, "name": "es-es/smassive/born-mexico", "born": "Mexico"},
            {
                **base,
                "name": "es-es/smassive/unvalidated",
                "recordings": "unvalidated",
                "role": "supplement",
            },
        ]
        if slices
        else []
    )
    return SlicesConfig.model_validate(raw)


@pytest.fixture
def world(tmp_path):
    files = {"es-ES/test-00000-of-00001.parquet": parquet_bytes(ROWS)}
    for path, data in files.items():
        dest = tmp_path / "raw" / "speech_massive" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    config = fixture_config(files, raw_dir=tmp_path / "raw")
    lines = []
    return config, SpeechMassiveAdapter(config, tmp_path / "raw", lines.append), files, lines


def test_market_of_reads_the_folder_and_rejects_other_splits():
    assert market_of("ko-KR/test-00001-of-00002.parquet") == "ko-KR"
    with pytest.raises(SpeechMassiveFormatError, match="not a Speech-MASSIVE test file"):
        market_of("ko-KR/validation-00000-of-00002.parquet")


def test_load_joins_recordings_to_requests_and_takes_dev_from_the_dev_subset(world):
    _, adapter, _, _ = world
    records = adapter.load()
    assert [r.id for r in records] == [
        utterance_id("es-ES", i) for i in ("1", "2", "3", "5", "9", "77")
    ]
    by_id = {r.meta["massive_id"]: r for r in records}
    first = by_id["1"]
    assert first.speaker_id == "spk_a"
    assert first.ref_text == "request 1"
    assert first.duration_s == pytest.approx(1.0)  # read from the WAV header
    assert first.audio_path == "audio16k/speech-massive/es-ES/1.flac"
    assert first.meta["market"] == "es-ES"
    assert first.meta["speaker_country_of_birth"] == "Mexico"
    assert [r.meta["has_request"] for r in records] == [True, True, True, True, True, False]
    assert by_id["3"].meta["text_matches_request"] is False
    assert by_id["1"].meta["text_matches_request"] is True
    # A recording is dev exactly when its request is in the dev subset.
    from asr_eval.data.massive_agents import MassiveAgents

    dev = MassiveAgents(adapter.config, adapter.raw_dir, print).dev_ids()
    assert len(dev) == 5  # one in two of the ten requests
    assert {i for i, r in by_id.items() if r.split == "dev"} == dev & set(by_id)
    assert by_id["77"].split == "test"  # no request: test, and in no slice
    assert {r.split for r in records} <= {"dev", "test"}  # evaluation only: never train


def test_load_notes_give_the_coverage(world):
    _, adapter, _, _ = world
    adapter.load()
    assert adapter.notes == [
        "es-ES: 6 test recordings by 4 speakers; 5 are of a tool-call request, covering 5 of 10"
        " requests, by 3 speakers; the rest are in no slice. 1 of the joined recordings have a"
        " text that differs from the request's"
    ]


def test_report_tables_count_both_flags_and_where_speakers_were_born(world):
    _, adapter, _, _ = world
    records = adapter.load()
    flags, birth, language, residence = adapter.report_tables()
    assert flags["title"] == "Speech-MASSIVE: flagged recordings by market"
    by_split = {row[1]: row[2:] for row in flags["rows"]}
    joined = [r for r in records if r.meta["has_request"]]
    for split in ("dev", "test"):
        part = [r for r in joined if r.split == split]
        validated = [r for r in part if r.meta["is_validated"]]
        assert by_split[split] == [
            len(part),
            len(part) - len(validated),
            sum(1 for r in part if r.meta["is_transcript_reported"]),
            0,
            len(validated),
            sum(1 for r in validated if not r.meta["is_transcript_reported"]),
        ]
    assert sum(row[3] for row in flags["rows"]) == 1  # request 3: audio not validated
    assert sum(row[4] for row in flags["rows"]) == 1  # request 9: transcript reported
    # Speakers of the reported slice: spk_a and spk_b (Mexico), spk_c (Spain). Groups of
    # fewer than three speakers are pooled, so no row describes one or two people.
    assert birth["title"] == "Speech-MASSIVE: speakers by country of birth"
    assert [row[:3] for row in birth["rows"]] == [["es-ES", "other (2)", 3]]
    assert birth["rows"][0][3] == 4  # recordings 1, 2, 5 and 9
    assert [row[:3] for row in language["rows"]] == [["es-ES", "Spanish", 3]]
    assert residence["title"].endswith("country of residence")


def test_origin_counts_keeps_large_groups_and_pools_small_ones(world):
    import dataclasses

    from asr_eval.data.speech_massive import origin_counts

    _, adapter, _, _ = world
    template = adapter.load()[0]
    records = [
        dataclasses.replace(
            template,
            id=f"x/{n}",
            speaker_id=f"spk_{n % 5}",
            split="test" if n % 2 else "dev",
            meta={**template.meta, "speaker_country_of_birth": "Mexico" if n % 5 < 3 else "Chile"},
        )
        for n in range(20)
    ]
    rows = origin_counts(records, "speaker_country_of_birth")
    assert rows == [["Mexico", 3, 12, 3, 6], ["other (1)", 2, 8, 2, 4]]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (row("4", "bonjour", "spk_x", 1.0, locale="fr-FR"), "a fr-FR row in es-ES's file"),
        (row("4", "hola", "spk_x", 1.0, partition="train"), "a train row in the test repo"),
    ],
)
def test_load_rejects_rows_from_another_market_or_split(tmp_path, bad, message):
    files = {"es-ES/test-00000-of-00001.parquet": parquet_bytes([*ROWS, bad])}
    dest = tmp_path / "speech_massive" / "es-ES" / "test-00000-of-00001.parquet"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(files["es-ES/test-00000-of-00001.parquet"])
    adapter = SpeechMassiveAdapter(fixture_config(files, raw_dir=tmp_path), tmp_path, print)
    with pytest.raises(SpeechMassiveFormatError, match=message):
        adapter.load()


def test_slices_follow_the_two_flags_and_the_birthplace(world):
    config, adapter, _, _ = world
    records = adapter.load()
    pooled, born_mexico, unvalidated = (
        sorted(r.meta["massive_id"] for r in adapter.select(spec, records))
        for spec in config.slices
    )
    # Request 3's audio is not validated: out of the reported slices, into the supplement.
    # Request 9's transcript was reported: it stays in. ID 77 is no request: nowhere.
    assert pooled == ["1", "2", "5", "9"]
    assert unvalidated == ["3"]
    assert born_mexico == ["1", "2", "5"]  # request 9's speaker was born in Spain


def test_a_supplement_is_the_slice_of_unvalidated_recordings_and_nothing_else(world):
    config, _, _, _ = world
    raw = config.model_dump()
    raw["slices"][0]["role"] = "supplement"
    with pytest.raises(ValueError, match="unvalidated recordings has role 'supplement'"):
        SlicesConfig.model_validate(raw)
    raw = config.model_dump()
    raw["slices"][2]["role"] = "reported"
    with pytest.raises(ValueError, match="unvalidated recordings has role 'supplement'"):
        SlicesConfig.model_validate(raw)


def test_raw_audio_returns_only_the_requested_recordings(world):
    _, adapter, _, _ = world
    records = adapter.load()
    wanted = [r for r in records if r.meta["massive_id"] in ("3", "9")]
    got = list(adapter.raw_audio(wanted))
    assert sorted(r.meta["massive_id"] for r, _ in got) == ["3", "9"]
    assert all(raw.data[:4] == b"RIFF" for _, raw in got)


def test_build_logs_the_shared_speakers_and_keeps_ids_out_of_git(world, tmp_path):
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
    built, _, supplement = result.slices
    n_dev, n_test = len(built.splits["dev"].records), len(built.splits["test"].records)
    assert n_dev + n_test == 4 and not built.splits["train"].records
    # The supplement has no thresholds; its one recording is cached like any other.
    assert supplement.status == "supplement"
    in_supplement = [r for split in ("dev", "test") for r in supplement.splits[split].records]
    assert [r.meta["massive_id"] for r in in_supplement] == ["3"]
    assert (data_dir / in_supplement[0].audio_path).is_file()
    assert next(t["title"] for t in result.tables).startswith("Speech-MASSIVE: flagged")
    # Dev and test share speakers here, which any other source's build would refuse.
    (note,) = [c for c in result.checks if "speaker disjointness is not asserted" in c]
    assert "evaluation-only and never training data" in note
    slice_dir = manifests_dir / "slices" / "es-es" / "smassive"
    committed = (slice_dir / "test.tsv").read_text() + (slice_dir / "dev.tsv").read_text()
    assert "spk_" not in committed  # participant IDs stay local
    assert "speech-massive/es-ES/77" not in committed  # a recording with no request
    full = read_jsonl(data_dir / "manifests" / "es-es" / "smassive" / "test.jsonl")
    assert {utt.speaker_id for utt in full} <= {"spk_a", "spk_b", "spk_c"}
    check_lines = []
    assert (
        check(config, data_dir=data_dir, manifests_dir=manifests_dir, log=check_lines.append) == []
    )
    assert any("speaker disjointness skipped: dev is carved out" in line for line in check_lines)


def test_a_train_record_from_this_source_is_refused(world):
    import dataclasses

    _, adapter, _, _ = world
    records = adapter.load()
    records[0] = dataclasses.replace(records[0], split="train")
    with pytest.raises(BuildError, match="speech_massive is evaluation-only, but 1 of its records"):
        check_disjoint(records, type(adapter))


def test_config_wants_pins_and_requests_for_a_slice_market(world):
    config, _, _, _ = world
    raw = config.model_dump()
    raw["slices"][0]["market"] = "ko-KR"
    with pytest.raises(ValueError, match=r"pin Speech-MASSIVE's ko-KR/test-\*.parquet files first"):
        SlicesConfig.model_validate(raw)
    raw = config.model_dump()
    set_requests(raw, {"en-US": REQUESTS})  # requests for another market only
    with pytest.raises(ValueError, match="es-ES has no tool-call requests"):
        SlicesConfig.model_validate(raw)


# --- The gated download ---------------------------------------------------------------


class GatedHub:
    """Answers like a gated Hugging Face repo: 200 with the right token, else `refusal`."""

    def __init__(self, config, files, *, token="hf_good", refusal=401):
        source = config.sources.speech_massive
        self.by_url = {hf_url(source.repo_id, source.revision, p): d for p, d in files.items()}
        self.token = token
        self.refusal = refusal
        self.seen = []

    @contextmanager
    def get(self, url, headers):
        self.seen.append(dict(headers))
        if headers.get("Authorization") != f"Bearer {self.token}":
            yield HttpResponse(self.refusal, {}, io.BytesIO(b""))
            return
        yield HttpResponse(200, {}, io.BytesIO(self.by_url[url]))


def test_download_sends_the_token_and_verifies(world, tmp_path, monkeypatch):
    config, _, files, _ = world
    monkeypatch.setenv("HF_TOKEN", "hf_good")
    lines = []
    adapter = SpeechMassiveAdapter(config, tmp_path / "fresh", lines.append)
    hub = GatedHub(config, files)
    adapter.download(hub)
    for dest, remote in adapter.planned_downloads():
        assert is_verified(dest, remote)
    assert hub.seen == [{"Authorization": "Bearer hf_good"}]
    assert "hf_good" not in "\n".join(lines)  # the token is never logged


def test_download_without_a_token_says_how_to_get_access(world, tmp_path, monkeypatch):
    config, _, files, _ = world
    monkeypatch.delenv("HF_TOKEN", raising=False)
    adapter = SpeechMassiveAdapter(config, tmp_path / "fresh", print)
    hub = GatedHub(config, files)
    with pytest.raises(DataAccessError, match="HF_TOKEN isn't set") as error:
        adapter.download(hub)
    assert f"https://huggingface.co/datasets/{REPO}" in str(error.value)
    assert hub.seen == []  # nothing was requested


@pytest.mark.parametrize("refusal", [401, 403])
def test_download_refused_says_to_accept_the_access_conditions(
    world, tmp_path, monkeypatch, refusal
):
    config, _, files, _ = world
    monkeypatch.setenv("HF_TOKEN", "hf_not_accepted")
    lines = []
    adapter = SpeechMassiveAdapter(config, tmp_path / "fresh", lines.append)
    with pytest.raises(DataAccessError, match="accept its access conditions") as error:
        adapter.download(GatedHub(config, files, refusal=refusal))
    assert f"HTTP {refusal}" in str(error.value)
    assert "hf_not_accepted" not in str(error.value) + "\n".join(lines)


def test_download_with_no_pins_needs_no_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    config = fixture_config({}, slices=False, raw_dir=tmp_path)
    adapter = SpeechMassiveAdapter(config, tmp_path, print)
    adapter.download(GatedHub(adapter.config, {}))  # nothing to fetch, so nothing to refuse
    assert adapter.load() == []


def test_authorization_header_does_not_follow_redirects():
    request = UrllibHttp.get_request(
        "https://huggingface.co/datasets/x/resolve/abc/file",
        {"Authorization": "Bearer hf_secret", "Range": "bytes=10-"},
    )
    # urllib copies `headers` onto the request it makes after a redirect, and leaves
    # `unredirected_hdrs` behind: the token must be in the second, the Range in the first.
    assert request.unredirected_hdrs == {"Authorization": "Bearer hf_secret"}
    assert "Authorization" not in request.headers
    assert request.headers["Range"] == "bytes=10-"
    assert request.headers["User-agent"].startswith("asr-eval/")


def test_only_an_evaluation_only_source_may_share_speakers(world):
    _, adapter, _, _ = world

    class Unsafe(type(adapter)):
        evaluation_only = False

    with pytest.raises(BuildError, match="only an evaluation-only source may share speakers"):
        check_disjoint(adapter.load(), Unsafe)


def test_a_redirect_does_not_carry_the_authorization_header():
    """What urllib itself builds for the hop after a 302: the token is not on it."""
    import urllib.request

    request = UrllibHttp.get_request(
        "https://huggingface.co/datasets/x/resolve/abc/file", {"Authorization": "Bearer hf_secret"}
    )
    hop = urllib.request.HTTPRedirectHandler().redirect_request(
        request, None, 302, "Found", {}, "https://cdn.example.net/file?signature=abc"
    )
    assert hop is not None and hop.full_url.startswith("https://cdn.example.net/")
    carried = {**hop.headers, **hop.unredirected_hdrs}
    assert "Authorization" not in carried
    assert not any("hf_secret" in str(value) for value in carried.values())


def test_the_sources_that_must_never_train_are_marked_so():
    from asr_eval.data.build import adapter_class

    flags = {
        name: (adapter_class(name).evaluation_only, adapter_class(name).shared_speakers)
        for name in ("fleurs", "speech_massive", "slurp", "ascend", "openslr", "common_voice")
    }
    assert flags == {
        "fleurs": (True, False),  # no speaker IDs: nothing to share
        "speech_massive": (True, True),
        "slurp": (True, True),
        "ascend": (False, False),
        "openslr": (False, False),
        "common_voice": (False, False),
    }


def test_a_birthplace_list_is_withheld_and_the_others_carry_their_license(world, tmp_path):
    config, adapter, _, lines = world
    # Thresholds low enough for the fixture's three Mexico-born recordings to be reported.
    rules = config.rules.model_copy(update={"min_speakers": 1, "min_utterances": 1})
    config = config.model_copy(update={"rules": rules})
    adapter = SpeechMassiveAdapter(config, adapter.raw_dir, lines.append)
    pooled, born_mexico, _ = config.slices
    assert born_mexico.withheld and not pooled.withheld
    data_dir, manifests_dir = tmp_path / "data", tmp_path / "manifests"
    build(
        [adapter],
        config,
        data_dir=data_dir,
        manifests_dir=manifests_dir,
        workers=2,
        log=lines.append,
    )
    slices_dir = manifests_dir / "slices" / "es-es" / "smassive"
    # The pooled list is committed, and says under what license and whose work it is.
    first_line = (slices_dir / "test.tsv").read_text().splitlines()[0]
    assert first_line.startswith(
        "# Recording IDs and durations from speech_massive. License: CC BY-NC-SA"
    )
    assert "Attribution: Lee, Calapodescu" in first_line
    # The birthplace list is not written under manifests/ at all ...
    assert not (slices_dir / "born-mexico").exists()
    # ... but it is built locally, and the report keeps its counts and checksum.
    assert (data_dir / "manifests" / "es-es" / "smassive" / "born-mexico" / "test.jsonl").is_file()
    import json

    report = json.loads((manifests_dir / "build_report.json").read_text())
    entry = report["slices"]["es-es/smassive/born-mexico"]
    assert entry["withheld"] is True
    assert all(len(s["sha256"]) == 64 and "manifest" not in s for s in entry["splits"].values())
    assert sum(s["utterances"] for s in entry["splits"].values()) == 3
    assert check(config, data_dir=data_dir, manifests_dir=manifests_dir, log=lines.append) == []
    # A withheld list that turns up under manifests/ is a problem `data check` reports.
    stray = slices_dir / "born-mexico" / "test.tsv"
    stray.parent.mkdir(parents=True)
    stray.write_text("id\tspeaker_id\tduration_s\n")
    problems = check(config, data_dir=data_dir, manifests_dir=manifests_dir, log=lines.append)
    assert any("is a withheld list and must not be in manifests/" in p for p in problems)


def test_assistant_slices_are_not_capped(world):
    from asr_eval.data.build import select_split

    config, adapter, _, _ = world
    records = adapter.select(config.slices[0], adapter.load())
    rules = config.rules.model_copy(update={"cap": 1})
    kept = sum(
        len(
            select_split(
                records, split, spec=config.slices[0], rules=rules, seed=1, adapter=type(adapter)
            ).records
        )
        for split in ("dev", "test")
    )
    assert kept == 4  # every validated recording of a request, whatever the cap says
    assert type(adapter).capped is False
