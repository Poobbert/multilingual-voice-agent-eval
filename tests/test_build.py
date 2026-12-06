"""The build and the check, end to end on a small fake world with generated audio.

FakeOpenSlr has speakers (one slice reported, one insufficient). FakeFleurs has none, so
its disjointness check is skipped and logged; BigFleurs is large enough to show that its
cap stratifies by sentence. The integrity tests break one rule each and expect the build
or the check to catch it.
"""

import io
import json
import shutil
from collections import Counter

import numpy as np
import pytest
import soundfile
import yaml

from asr_eval import settings
from asr_eval.config import SlicesConfig
from asr_eval.data.audio import RawAudio
from asr_eval.data.build import BuildError, build, check, full_manifest_path, id_list_path
from asr_eval.data.manifest import Record, audio_path_for, read_jsonl, write_jsonl
from asr_eval.data.source import SourceAdapter

RULES = {
    "min_speakers": 3,
    "min_utterances": 10,
    "cap": 20,
    "min_duration_s": 0.3,
    "max_duration_s": 30.0,
    "duration_tolerance_s": 0.1,
}


def slice_spec(name, source, language, locale, **selector):
    return {"name": name, "source": source, "language": language, "locale": locale,
            "metric": "wer", **selector}  # fmt: skip


SLICES = [
    slice_spec("es/slr/ar", "openslr", "es", "es-AR", country="ar"),
    slice_spec("es/slr/pr", "openslr", "es", "es-PR", country="pr"),
    slice_spec("en/fleurs", "fleurs", "en", "en-US", subset="en_us"),
]


def make_config(slices=SLICES):
    raw = yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text())
    raw["rules"], raw["slices"] = RULES, slices
    return SlicesConfig.model_validate(raw)


_WAVS: dict[float, bytes] = {}


def wav_bytes(seconds):
    if seconds not in _WAVS:
        buffer = io.BytesIO()
        samples = 0.2 * np.sin(np.arange(int(seconds * 48_000)) / 10)
        soundfile.write(buffer, samples, 48_000, format="WAV", subtype="PCM_16")
        _WAVS[seconds] = buffer.getvalue()
    return _WAVS[seconds]


def rec(source, native, split, speaker, *, duration=1.0, text="hola", **meta):
    utt_id = f"{source}/{native}"
    return Record(utt_id, source, split, speaker, duration, text, audio_path_for(utt_id), meta)


class FakeSource(SourceAdapter):
    def planned_downloads(self):
        return []

    def download(self, http):
        pass

    def raw_audio(self, records):
        for record in records:
            data = b"junk" if record.meta.get("junk") else wav_bytes(record.duration_s)
            yield record, RawAudio(data=data)


class FakeOpenSlr(FakeSource):
    source = "openslr"
    extra: tuple = ()

    def load(self):
        records = []

        def add(country, split, speakers, n):
            for spk in speakers:
                for i in range(n):
                    records.append(rec("openslr", f"{spk}_{i:03d}", split, spk, country=country))

        add("ar", "test", ["arf_1", "arf_2", "arm_3", "arm_4"], 8)
        add("ar", "dev", ["arf_5", "arf_6", "arm_7"], 4)
        add("ar", "train", ["arf_8", "arm_9"], 5)
        add("pr", "test", ["prf_1", "prf_2"], 8)
        add("pr", "train", ["prf_3"], 5)
        # Three test utterances break the slice rules, and one dev file won't decode.
        bad = {
            "arf_1_000": {"text": " "},
            "arf_1_001": {"duration": 0.1},
            "arf_1_002": {"duration": 31.0},
            "arf_5_000": {"junk": True},
        }
        out = []
        for r in records:
            native = r.id.split("/")[1]
            if native in bad:
                r = rec("openslr", native, r.split, r.speaker_id, country="ar", **bad[native])
            out.append(r)
        self.notes.append("fake OpenSLR")
        return out + list(self.extra)

    def select(self, spec, records):
        return [r for r in records if r.meta["country"] == spec.country]


class FakeFleurs(FakeSource):
    source = "fleurs"
    has_speakers = False
    sentence_key = "sentence_id"

    def load(self):
        records = []
        for split, n_sentences in (("test", 5), ("dev", 4)):
            for s in range(n_sentences):
                for take in range(3):
                    native = f"en_us/{split}{s}{take}"
                    records.append(rec("fleurs", native, split, None, sentence_id=f"{split}-{s}"))
        return records

    def select(self, spec, records):
        return list(records)


ADAPTERS = {"openslr": FakeOpenSlr, "fleurs": FakeFleurs}


def run_build(tmp_path, config=None, adapters=(FakeOpenSlr, FakeFleurs), **kwargs):
    config = config or make_config()
    lines = []
    instances = [cls(config, tmp_path / "raw", lines.append) for cls in adapters]
    results = build(
        instances,
        config,
        data_dir=tmp_path / "data",
        manifests_dir=tmp_path / "manifests",
        workers=4,
        log=lines.append,
        **kwargs,
    )
    return results, lines


def report(tmp_path):
    return json.loads((tmp_path / "manifests" / "build_report.json").read_text())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """One build, shared by the tests that only read it."""
    path = tmp_path_factory.mktemp("world")
    run_build(path)
    return path


@pytest.fixture
def built(world, tmp_path):
    """A private copy of the build, for tests that change it."""
    shutil.copytree(world, tmp_path, dirs_exist_ok=True)
    return tmp_path


def test_report_counts_exclusions_cap_and_bad_audio(world):
    slices = report(world)["slices"]
    ar = slices["es/slr/ar"]
    assert ar["status"] == "reported"
    test, dev, train = (ar["splits"][s] for s in ("test", "dev", "train"))
    assert test["pool"] == 32
    assert test["excluded"] == {"empty_reference": 1, "too_short": 1, "too_long": 1}
    assert (test["capped_from"], test["utterances"], test["speakers"]) == (29, 20, 4)
    assert (dev["pool"], dev["utterances"], dev["bad_audio"]) == (12, 11, 1)
    assert (train["utterances"], train["speakers"]) == (10, 2)
    assert "manifest" not in train


def test_insufficient_slice_keeps_counts_and_train_but_no_eval_manifests(world):
    pr = report(world)["slices"]["es/slr/pr"]
    assert pr["status"] == "insufficient"
    assert "2 speakers" in pr["reason"]
    assert "manifest" not in pr["splits"]["test"]
    assert not id_list_path(world / "manifests", "es/slr/pr", "test").exists()
    assert not full_manifest_path(world / "data", "es/slr/pr", "test").exists()
    assert len(read_jsonl(full_manifest_path(world / "data", "es/slr/pr", "train"))) == 5


def test_source_without_speakers(world):
    data = report(world)
    fleurs = data["slices"]["en/fleurs"]
    assert fleurs["status"] == "reported"  # 15 utterances >= 10; speakers aren't counted
    test = fleurs["splits"]["test"]
    assert (test["utterances"], test["speakers"], test["sentences"]) == (15, None, 5)
    assert any("can't be checked" in note for note in data["sources"]["fleurs"]["checks"])
    lines = id_list_path(world / "manifests", "en/fleurs", "test").read_text().splitlines()
    assert lines[1].split("\t")[1] == ""  # blank speaker column


def test_committed_id_list_matches_the_full_manifest(world):
    lines = id_list_path(world / "manifests", "es/slr/ar", "test").read_text().splitlines()
    assert lines[0] == "id\tspeaker_id\tduration_s"
    assert len(lines) == 21
    utts = read_jsonl(full_manifest_path(world / "data", "es/slr/ar", "test"))
    assert sorted(u.id for u in utts) == [line.split("\t")[0] for line in lines[1:]]
    assert all(u.slice == "es/slr/ar" and u.language == "es" for u in utts)


def test_rebuild_is_byte_identical(built):
    paths = [
        built / "manifests" / "build_report.json",
        id_list_path(built / "manifests", "es/slr/ar", "test"),
        id_list_path(built / "manifests", "en/fleurs", "dev"),
        full_manifest_path(built / "data", "es/slr/ar", "dev"),
    ]
    before = [p.read_bytes() for p in paths]
    _, lines = run_build(built)
    assert [p.read_bytes() for p in paths] == before
    assert any("to decode" in line and " 0 to decode" in line for line in lines)


def test_check_passes_on_a_good_build(world):
    lines = []
    problems = check(
        make_config(),
        data_dir=world / "data",
        manifests_dir=world / "manifests",
        log=lines.append,
        adapters=ADAPTERS,
    )
    assert problems == []
    assert any("speaker disjointness skipped" in line for line in lines)


def run_check(tmp_path):
    return check(
        make_config(),
        data_dir=tmp_path / "data",
        manifests_dir=tmp_path / "manifests",
        log=lambda line: None,
        adapters=ADAPTERS,
    )


def test_check_catches_an_edited_id_list(built):
    path = id_list_path(built / "manifests", "es/slr/ar", "test")
    path.write_text(path.read_text() + "openslr/extra\tarf_1\t1.000\n")
    assert any("doesn't match the full manifest" in p for p in run_check(built))


def test_check_catches_broken_audio(built):
    (utt,) = read_jsonl(full_manifest_path(built / "data", "es/slr/ar", "test"))[:1]
    (built / "data" / utt.audio_path).write_bytes(b"junk")
    assert any("audio unreadable" in p for p in run_check(built))


def test_check_catches_a_speaker_in_two_splits(built):
    path = full_manifest_path(built / "data", "es/slr/ar", "dev")
    utts = read_jsonl(path)
    utts[0] = utts[0].model_copy(update={"speaker_id": "arf_1"})  # a test speaker
    write_jsonl(path, utts)
    assert any("not disjoint" in p and "arf_1" in p for p in run_check(built))


def test_overlapping_speakers_stop_the_build(tmp_path):
    class Overlapping(FakeOpenSlr):
        extra = (rec("openslr", "arf_1_train", "train", "arf_1", country="ar"),)

    with pytest.raises(BuildError, match="not disjoint"):
        run_build(tmp_path, adapters=(Overlapping,))


def test_duplicate_ids_stop_the_build(tmp_path):
    class Duplicated(FakeOpenSlr):
        extra = (rec("openslr", "arf_2_000", "test", "arf_2", country="ar"),)

    with pytest.raises(BuildError, match="duplicate utterance IDs"):
        run_build(tmp_path, adapters=(Duplicated,))


def test_a_failed_priority_slice_stops_the_build(tmp_path):
    slices = [dict(SLICES[0]), {**SLICES[1], "priority": True}]
    with pytest.raises(BuildError, match="priority"):
        run_build(tmp_path, config=make_config(slices), adapters=(FakeOpenSlr,))


def test_speakers_can_be_kept_out_of_git(tmp_path):
    class Private(FakeOpenSlr):
        speakers_in_git = False

    run_build(tmp_path, config=make_config(SLICES[:1]), adapters=(Private,))
    text = id_list_path(tmp_path / "manifests", "es/slr/ar", "test").read_text()
    assert "arf_" not in text.replace("openslr/arf_", "")


def test_dry_runs_write_nothing(tmp_path):
    run_build(tmp_path, audio=False)
    assert not (tmp_path / "manifests").exists()
    assert not (tmp_path / "data").exists()
    _, lines = run_build(tmp_path, limit=3)
    assert not (tmp_path / "manifests").exists()
    # At most 3 per source; the deliberately broken OpenSLR file may be among them.
    assert 5 <= len(list((tmp_path / "data").rglob("*.flac"))) <= 6
    assert sum("timing run" in line for line in lines) == 2


def test_building_one_source_keeps_the_others_in_the_report(built):
    run_build(built, adapters=(FakeFleurs,))
    assert {"es/slr/ar", "es/slr/pr", "en/fleurs"} <= set(report(built)["slices"])


def test_a_build_keeps_the_request_counts_another_command_wrote(built):
    path = built / "manifests" / "build_report.json"
    path.write_text(json.dumps({**report(built), "requests": {"in_every_market": 3}}))
    run_build(built, adapters=(FakeFleurs,))
    assert report(built)["requests"] == {"in_every_market": 3}


def test_comparability_slices_keep_the_published_split_whole(tmp_path):
    slices = [{**SLICES[0], "role": "comparability"}]
    results, _ = run_build(
        tmp_path, config=make_config(slices), adapters=(FakeOpenSlr,), audio=False
    )
    (ar,) = results[0].slices
    test = ar.splits["test"]
    assert ar.status == "comparability"
    assert test.capped_from is None  # over the cap of 20, but not capped
    # Only the empty reference (unscorable) goes; the 0.1 s and 31 s clips stay.
    assert test.excluded == {"empty_reference": 1, "too_short": 0, "too_long": 0}
    assert len(test.records) == 31


def test_build_checks_space_before_caching_audio(tmp_path):
    from asr_eval.diskspace import GB, DiskSpaceError, SpaceGuard

    guard = SpaceGuard(free=lambda path: (20 * GB, "/mnt/c"))
    with pytest.raises(DiskSpaceError, match="caching"):
        run_build(tmp_path, guard=guard)
    assert not (tmp_path / "manifests").exists()
    assert not list(tmp_path.rglob("*.flac"))


def test_speakers_are_disjoint_within_each_scope():
    from asr_eval.data.build import check_disjoint, cross_scope_speakers, speaker_scopes
    from asr_eval.data.splits import OverlapError

    class Scoped(FakeOpenSlr):
        scope_key = "country"  # like Common Voice locales: separately split datasets

    records = [
        rec("openslr", "a1", "train", "spk_x", country="ar"),
        rec("openslr", "p1", "test", "spk_x", country="pr"),  # same speaker, other scope
        rec("openslr", "a2", "test", "spk_y", country="ar"),
    ]
    notes = check_disjoint(records, Scoped)
    assert any("within each country" in note for note in notes)
    assert any("1 speakers are in one country's train split" in note for note in notes)
    assert cross_scope_speakers(speaker_scopes(records, Scoped)) == {"spk_x"}
    with pytest.raises(OverlapError, match="openslr ar speakers"):
        check_disjoint([*records, rec("openslr", "a3", "train", "spk_y", country="ar")], Scoped)


def test_common_voice_splits_are_per_locale():
    from asr_eval.data.common_voice import CommonVoiceAdapter

    assert CommonVoiceAdapter.scope_key == "cv_locale"


def test_the_report_carries_each_sources_license_and_citation(world):
    data = report(world)
    config = make_config()
    assert data["sources"]["openslr"]["license"] == config.sources.openslr.license
    assert data["sources"]["fleurs"]["citation"] == config.sources.fleurs.citation


# --- Integrity failures (each branch of the build's and the check's rules) ---------------

import dataclasses  # noqa: E402


class Conversational(FakeOpenSlr):
    """Records with a conversation each; `shared` puts one test and one train speaker in one."""

    disjoint_keys = ("conversation",)
    shared = False

    def load(self):
        records = []
        for r in super().load():
            joint = self.shared and r.speaker_id in ("arf_1", "arf_8")  # test and train
            conversation = "c_joint" if joint else f"c_{r.speaker_id}"
            records.append(dataclasses.replace(r, meta={**r.meta, "conversation": conversation}))
        return records


def test_a_conversation_in_two_splits_stops_the_build(tmp_path):
    class Leaky(Conversational):
        shared = True

    with pytest.raises(BuildError, match="conversations are not disjoint"):
        run_build(tmp_path, config=make_config(SLICES[:2]), adapters=(Leaky,))


def test_a_missing_speaker_id_stops_the_build(tmp_path):
    class Anonymous(FakeOpenSlr):
        extra = (rec("openslr", "anon_000", "test", None, country="ar"),)

    with pytest.raises(BuildError, match="no speaker ID"):
        run_build(tmp_path, adapters=(Anonymous,))


def edit_manifest(path, change):
    utts = read_jsonl(path)
    write_jsonl(path, change(utts))


def test_check_catches_a_conversation_in_two_splits(tmp_path):
    config = make_config(SLICES[:2])
    run_build(tmp_path, config=config, adapters=(Conversational,))
    dev = full_manifest_path(tmp_path / "data", "es/slr/ar", "dev")
    edit_manifest(dev, lambda utts: [
        utts[0].model_copy(update={"meta": {**utts[0].meta, "conversation": "c_arf_1"}}),
        *utts[1:],
    ])  # fmt: skip
    problems = check(
        config,
        data_dir=tmp_path / "data",
        manifests_dir=tmp_path / "manifests",
        log=lambda line: None,
        adapters={"openslr": Conversational},
    )
    assert any("conversations are not disjoint" in p and "c_arf_1" in p for p in problems)


def test_check_catches_an_out_of_bounds_duration(built):
    path = full_manifest_path(built / "data", "es/slr/ar", "train")  # no audio to trip first
    edit_manifest(path, lambda utts: [utts[0].model_copy(update={"duration_s": 31.0}), *utts[1:]])
    assert any("outside the duration bounds" in p for p in run_check(built))


def test_check_catches_a_hash_that_differs_from_the_report(built):
    path = built / "manifests" / "build_report.json"
    data = json.loads(path.read_text())
    data["slices"]["es/slr/ar"]["splits"]["test"]["sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    assert any(
        "es/slr/ar/test: manifest hash differs from the report" in p for p in run_check(built)
    )


def test_check_catches_a_missing_full_manifest(built):
    full_manifest_path(built / "data", "es/slr/ar", "dev").unlink()
    assert any("es/slr/ar/dev: full manifest missing" in p for p in run_check(built))


def test_check_catches_duplicate_ids(built):
    path = full_manifest_path(built / "data", "es/slr/ar", "train")
    edit_manifest(path, lambda utts: [*utts, utts[0]])
    assert any("es/slr/ar/train: duplicate IDs" in p for p in run_check(built))


def test_check_catches_a_missing_speaker_id(built):
    path = full_manifest_path(built / "data", "es/slr/ar", "train")
    edit_manifest(path, lambda utts: [utts[0].model_copy(update={"speaker_id": None}), *utts[1:]])
    assert any("has no speaker ID" in p for p in run_check(built))


def test_check_catches_a_speaker_id_where_the_source_has_none(built):
    path = full_manifest_path(built / "data", "en/fleurs", "dev")
    edit_manifest(path, lambda utts: [utts[0].model_copy(update={"speaker_id": "s1"}), *utts[1:]])
    assert any("has a speaker ID, but the source has none" in p for p in run_check(built))


def test_the_fleurs_cap_stratifies_by_sentence(tmp_path):
    class BigFleurs(FakeFleurs):
        def load(self):  # 10 sentences x 3 recordings = 30 test utterances, over the cap of 20
            return [
                rec("fleurs", f"en_us/t{s}{take}", "test", None, sentence_id=f"s{s}")
                for s in range(10)
                for take in range(3)
            ]

    results, _ = run_build(
        tmp_path, config=make_config([SLICES[2]]), adapters=(BigFleurs,), audio=False
    )
    test = results[0].slices[0].splits["test"]
    assert (test.capped_from, len(test.records)) == (30, 20)
    # Quotas are exactly 2 per sentence (20 * 3 / 30), so every sentence keeps 2 recordings.
    assert Counter(r.meta["sentence_id"] for r in test.records) == {f"s{s}": 2 for s in range(10)}


def test_check_lets_comparability_slices_keep_short_clips(tmp_path):
    # The build keeps a comparability slice whole, so the check mustn't flag its durations.
    slices = [{**SLICES[0], "role": "comparability"}]
    config = make_config(slices)
    run_build(tmp_path, config=config, adapters=(FakeOpenSlr,))
    problems = check(
        config,
        data_dir=tmp_path / "data",
        manifests_dir=tmp_path / "manifests",
        log=lambda line: None,
        adapters={"openslr": FakeOpenSlr},
    )
    assert not any("outside the duration bounds" in p for p in problems)


# --- One reader of the build report; the ID list, its license line and its hash --------------


def test_one_split_of_the_report_is_read_in_one_place_and_nothing_reads_as_nothing(world):
    # The runner and scoring reach a split's entry through `report_split`, never by walking
    # the report themselves.
    import inspect

    from asr_eval import runner, scoring
    from asr_eval.data.build import report_split

    data = report(world)
    entry = report_split(data, "es/slr/ar", "test")
    assert entry == data["slices"]["es/slr/ar"]["splits"]["test"]
    assert len(entry["sha256"]) == 64
    for nothing in (
        report_split(data, "es/slr/zz", "test"),  # a slice that was never built
        report_split(data, "en/fleurs", "train"),  # a split it does not have
        report_split({}, "es/slr/ar", "test"),  # no report at all
        report_split({"slices": {"es/slr/ar": {}}}, "es/slr/ar", "test"),
        report_split({"slices": {"es/slr/ar": {"splits": None}}}, "es/slr/ar", "test"),
    ):
        assert nothing == {}
    for module in (runner, scoring):
        assert '"splits"' not in inspect.getsource(module), module.__name__


class Marked(FakeOpenSlr):
    """A source whose committed lists carry its license line, as Speech-MASSIVE's do."""

    mark_lists = True


def reworded(config, source="openslr"):
    raw = config.model_dump()
    raw["sources"][source]["license"] = "CC BY-SA 4.0, said another way"
    raw["sources"][source]["citation"] = "The same paper, cited with its page numbers."
    return SlicesConfig.model_validate(raw)


def test_a_reworded_license_changes_the_committed_list_and_not_the_manifest_hash(tmp_path):
    # The license line is not part of the text that is hashed: otherwise a wording edit in
    # configs/slices.yaml would change the identity of every run on the source's slices.
    import hashlib

    config = make_config()
    run_build(tmp_path / "a", config, adapters=(Marked, FakeFleurs))
    run_build(tmp_path / "b", reworded(config), adapters=(Marked, FakeFleurs))
    first, second = report(tmp_path / "a"), report(tmp_path / "b")
    hashes = [
        {
            (name, split): entry.get("sha256")
            for name, built in data["slices"].items()
            for split, entry in built["splits"].items()
        }
        for data in (first, second)
    ]
    assert hashes[0] == hashes[1]
    assert hashes[0][("es/slr/ar", "test")] is not None
    old = id_list_path(tmp_path / "a" / "manifests", "es/slr/ar", "test").read_text()
    new = id_list_path(tmp_path / "b" / "manifests", "es/slr/ar", "test").read_text()
    assert old.startswith("# Recording IDs and durations from openslr. License: ")
    assert new.startswith(
        "# Recording IDs and durations from openslr. License: CC BY-SA 4.0, said another way."
        " Attribution: The same paper, cited with its page numbers.\n"
    )
    assert old != new  # the list carries the line the config gives
    assert old.split("\n", 1)[1] == new.split("\n", 1)[1]  # and the same recordings
    # The hash is of everything below the license line, and of nothing else.
    below = old.split("\n", 1)[1]
    assert below.startswith("id\tspeaker_id\tduration_s\n")
    assert hashes[0][("es/slr/ar", "test")] == hashlib.sha256(below.encode()).hexdigest()
    # A list with no license line is hashed whole, as it always was: its hash did not move.
    plain = id_list_path(tmp_path / "a" / "manifests", "en/fleurs", "test").read_text()
    assert hashes[0][("en/fleurs", "test")] == hashlib.sha256(plain.encode()).hexdigest()


def test_check_tells_a_stale_license_line_from_a_changed_list(tmp_path):
    config = make_config()
    run_build(tmp_path, config, adapters=(Marked, FakeFleurs))
    marked = {"openslr": Marked, "fleurs": FakeFleurs}

    def problems(with_config):
        return check(with_config, data_dir=tmp_path / "data", manifests_dir=tmp_path / "manifests",
                     log=lambda line: None, adapters=marked)  # fmt: skip

    assert problems(config) == []
    stale = problems(reworded(config))
    assert len(stale) == 2  # the dev and the test list of the one slice that is reported
    assert all("the license line of" in problem for problem in stale)
    assert not any("hash differs" in problem or "full manifest" in problem for problem in stale)
    path = id_list_path(tmp_path / "manifests", "es/slr/ar", "test")
    path.write_text(path.read_text() + "openslr/extra\tarf_1\t1.000\n")
    assert any("doesn't match the full manifest" in problem for problem in problems(config))


def test_the_id_list_and_its_hash_are_made_in_one_place():
    # The build, the check and the runner make the list through one call. If each had its
    # own and one changed alone, no run would match its build report.
    root = settings.PROJECT_ROOT / "src" / "asr_eval"
    calls = {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8").count("format_id_list(")
        for path in sorted(root.rglob("*.py"))
    }
    assert {name: n for name, n in calls.items() if n} == {
        "data/manifest.py": 1,  # where it is defined
        "data/build.py": 1,  # `id_list`, which the build, the check and every run call
    }
