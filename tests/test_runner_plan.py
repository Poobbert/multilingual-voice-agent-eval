"""What a run transcribes and in which batches, decided before any model loads."""

import random
from pathlib import Path

import numpy as np
import pytest
import soundfile
from run_fixture import SLICES, Clip, make_world

from asr_eval.data.build import full_manifest_path, id_list_path
from asr_eval.data.manifest import read_jsonl, write_jsonl
from asr_eval.runner import (
    PlanError,
    Recording,
    SliceWork,
    gather,
    limited,
    plan_batches,
    recordings_of,
    select_slices,
)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("world"), SLICES)


def gathered(world, patterns=("*",), limit=None):
    return gather(
        world.config,
        patterns,
        "dev",
        limit=limit,
        report=world.report,
        data_dir=world.data_dir,
        manifests_dir=world.manifests_dir,
    )


# --- Slices -----------------------------------------------------------------------------


def chosen(world, *patterns, split="dev", log=None):
    picked = select_slices(
        world.config, patterns, split, world.data_dir, report=world.report, log=log or print
    )
    return [spec.name for spec in picked]


def test_patterns_pick_slices_by_name(world):
    assert chosen(world, "*") == sorted(SLICES)
    assert chosen(world, "es-es/*") == ["es-es/smassive", "es-es/smassive/born-mexico"]
    assert chosen(world, "ja/cv", "en/*") == ["en/fleurs", "ja/cv"]
    assert chosen(world, "en/*", "en/fleurs") == ["en/fleurs"]  # named twice, taken once


def test_a_pattern_that_names_nothing_is_a_typo(world):
    with pytest.raises(PlanError, match="no slice matches 'ja/fleur'"):
        chosen(world, "ja/fleur")


def test_no_split_at_all_stops_the_run(world):
    # The world was built for dev only.
    with pytest.raises(PlanError, match="has a test manifest"):
        chosen(world, "*", split="test")
    with pytest.raises(PlanError, match="never train"):
        chosen(world, "*", split="train")


def test_a_slice_a_glob_picks_up_that_has_no_such_split_is_left_out_and_the_log_says_so(tmp_path):
    # zh-en/ascend-official exists only in test: here the report holds no dev split for it.
    world = make_world(tmp_path, SLICES)
    report = world.report
    del report["slices"]["zh-en/ascend-official"]["splits"]["dev"]
    full_manifest_path(world.data_dir, "zh-en/ascend-official", "dev").unlink()
    lines = []
    picked = select_slices(
        world.config, ["zh-en/*"], "dev", world.data_dir, report=report, log=lines.append
    )
    assert [spec.name for spec in picked] == ["zh-en/ascend/en"]
    assert lines == ["left out: zh-en/ascend-official has no dev split"]
    # Named outright, the same slice is an error: the run would not hold what was asked.
    with pytest.raises(PlanError, match="zh-en/ascend-official has no dev split"):
        select_slices(
            world.config, ["zh-en/ascend-official", "ja/cv"], "dev", world.data_dir,
            report=report, log=lines.append,
        )  # fmt: skip


def test_a_slice_that_was_built_and_whose_manifest_is_gone_stops_the_run(tmp_path):
    # Leaving it out would make a run of the suite one slice short, with nothing to show it.
    world = make_world(tmp_path, SLICES)
    full_manifest_path(world.data_dir, "ja/cv", "dev").unlink()
    for patterns in (["*"], ["ja/*"], ["ja/cv", "en/fleurs"]):
        with pytest.raises(PlanError, match="ja/cv was built for dev, but its manifest is not"):
            chosen(world, *patterns)
    assert chosen(world, "en/*") == ["en/fleurs"]  # a run that doesn't touch it is fine


def test_gather_reads_each_slice_with_the_hash_in_the_build_report(world):
    works = {work.spec.name: work for work in gathered(world)}
    assert [utt.id for utt in works["es/slr/ar"].utterances] == [
        "openslr/arf_1_01",
        "openslr/arf_1_02",
        "openslr/arm_2_01",
    ]
    for name, work in works.items():
        assert work.manifest_sha256 == world.report["slices"][name]["splits"]["dev"]["sha256"]


def test_a_reworded_license_changes_no_manifest_hash_and_stops_no_run(tmp_path):
    # The license line is outside the manifest hash: the run's side of it. Speech-MASSIVE's
    # lists carry that line. If it were hashed, this would raise "the local manifest doesn't
    # match the build report", and after a rebuild every run on these slices would have a
    # new identity.
    import dataclasses

    from asr_eval.config import SlicesConfig

    world = make_world(tmp_path, SLICES)
    before = {work.spec.name: work.manifest_sha256 for work in gathered(world)}
    raw = world.config.model_dump()
    raw["sources"]["speech_massive"]["license"] = "CC BY-NC-SA 4.0, in other words"
    raw["sources"]["speech_massive"]["citation"] = "The same paper, cited another way."
    reworded = dataclasses.replace(world, config=SlicesConfig.model_validate(raw))
    committed = id_list_path(world.manifests_dir, "es-es/smassive", "dev").read_text()
    assert committed.startswith("# Recording IDs and durations from speech_massive. License: ")
    assert "in other words" not in committed  # the committed list still has the old line
    after = {work.spec.name: work.manifest_sha256 for work in gathered(reworded)}
    assert after == before
    assert before["es-es/smassive"] != before["es-es/smassive/born-mexico"]


def test_a_withheld_slice_is_checked_by_its_hash_alone(world):
    assert not id_list_path(world.manifests_dir, "es-es/smassive/born-mexico", "dev").exists()
    (work,) = gathered(world, ["es-es/smassive/born-mexico"])
    assert len(work.utterances) == 2


def test_a_changed_local_manifest_stops_the_run(tmp_path):
    world = make_world(tmp_path, {"es/slr/ar": SLICES["es/slr/ar"]})
    path = full_manifest_path(world.data_dir, "es/slr/ar", "dev")
    write_jsonl(path, read_jsonl(path)[:-1])  # one recording gone since the build
    with pytest.raises(PlanError, match="doesn't match the build report"):
        gathered(world)


def test_a_changed_committed_list_stops_the_run_and_says_how_it_differs(tmp_path):
    world = make_world(tmp_path, {"es/slr/ar": SLICES["es/slr/ar"]})
    path = id_list_path(world.manifests_dir, "es/slr/ar", "dev")
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]))
    with pytest.raises(PlanError, match=r"1 recordings only in the local manifest, 0 only in"):
        gathered(world)
    path.unlink()
    with pytest.raises(PlanError, match="no committed ID list"):
        gathered(world)


def test_a_withheld_list_in_the_committed_folder_stops_the_run(tmp_path):
    names = ["es-es/smassive", "es-es/smassive/born-mexico"]
    world = make_world(tmp_path, {name: SLICES[name] for name in names})
    leaked = id_list_path(world.manifests_dir, "es-es/smassive/born-mexico", "dev")
    leaked.parent.mkdir(parents=True, exist_ok=True)
    leaked.write_text("id\tspeaker_id\tduration_s\n")
    with pytest.raises(PlanError, match="a withheld list is in"):
        gathered(world)


def test_a_manifest_holding_another_slices_lines_stops_the_run(tmp_path):
    world = make_world(tmp_path, {"es/slr/ar": SLICES["es/slr/ar"], "ja/cv": SLICES["ja/cv"]})
    spanish = full_manifest_path(world.data_dir, "es/slr/ar", "dev")
    write_jsonl(spanish, [*read_jsonl(spanish), world.utterances("ja/cv")[0]])
    with pytest.raises(PlanError, match="es/slr/ar dev: 1 lines belong to another slice or split"):
        gathered(world, ["es/slr/ar"])


# --- Limit ------------------------------------------------------------------------------


def test_limit_takes_the_same_utterances_whatever_the_order(world):
    utterances = world.utterances("es-es/smassive")
    two = limited(utterances, 2, seed=1234, slice_name="es-es/smassive")
    assert len(two) == 2
    shuffled = utterances[:]
    random.Random(7).shuffle(shuffled)
    assert limited(shuffled, 2, seed=1234, slice_name="es-es/smassive") == two
    assert len(limited(utterances, 99, seed=1234, slice_name="es-es/smassive")) == 3
    # Another seed or slice name draws independently: over five draws, not always the same two.
    draws = {
        tuple(u.id for u in limited(utterances, 2, seed=seed, slice_name="es-es/smassive"))
        for seed in range(5)
    }
    assert len(draws) > 1


def test_limit_is_per_slice(world):
    works = gathered(world, limit=1)
    assert [len(work.utterances) for work in works] == [1] * len(SLICES)


# --- Recordings -------------------------------------------------------------------------


def test_a_recording_in_two_slices_is_listed_once(world):
    recordings = recordings_of(gathered(world), world.data_dir, max_audio_s=None)
    ids = [recording.id for recording in recordings]
    assert len(ids) == len(set(ids)) == 14  # 17 manifest lines, 3 of them shared
    assert ids == sorted(ids)
    by_id = {recording.id: recording for recording in recordings}
    assert by_id["fleurs/en_us/a1"].n_samples == 14_400  # 0.9 s, from the file's header
    assert by_id["fleurs/en_us/a1"].duration_s == 0.9


def test_every_ascend_recording_is_forced_to_chinese(world):
    recordings = recordings_of(gathered(world, ["zh-en/*"]), world.data_dir, max_audio_s=None)
    assert {recording.language for recording in recordings} == {"zh"}
    others = recordings_of(gathered(world, ["en/*", "ja/*"]), world.data_dir, max_audio_s=None)
    assert {recording.language for recording in others} == {"en", "ja"}


def test_slices_that_disagree_on_a_shared_recording_stop_the_run(world):
    # The config refuses this for slices of one source and locale; the runner checks the
    # recordings themselves, whatever the config let through.
    official, english = gathered(world, ["zh-en/*"])
    assert english.spec.name == "zh-en/ascend/en"
    spec = english.spec.model_copy(update={"decode_language": "en"})
    clashing = [official, SliceWork(spec, english.utterances, english.manifest_sha256)]
    with pytest.raises(PlanError, match="zh-en/ascend-official and zh-en/ascend/en: 1 recordings"):
        recordings_of(clashing, world.data_dir, max_audio_s=None)


def test_a_clip_too_long_for_the_model_stops_the_run_before_it_loads(world):
    works = gathered(world, ["en/fleurs"])
    with pytest.raises(PlanError, match=r"fleurs/en_us/a1: 0.90 s, over the model's 0.85 s"):
        recordings_of(works, world.data_dir, max_audio_s=0.85)
    assert len(recordings_of(works, world.data_dir, max_audio_s=0.9)) == 4  # the bound is kept


def test_a_file_whose_length_is_not_what_its_manifest_says_stops_the_run(tmp_path):
    # Another clip under the same name: the manifest hash would not show it.
    clips = (Clip("openslr/x_1", "uno", "x", 0.9), Clip("openslr/x_2", "dos", "x", 0.5))
    world = make_world(tmp_path, {"es/slr/ar": clips})
    path = world.data_dir / "audio16k/openslr/x_1.flac"
    path.unlink()
    soundfile.write(str(path), np.zeros(48_000, dtype=np.float32), 16_000, format="FLAC")
    with pytest.raises(PlanError, match=r"x_1: the file lasts 3.00 s and its manifest says 0.90 s"):
        recordings_of(gathered(world), world.data_dir, max_audio_s=None)
    # Within the tolerance (0.1 s by default) it passes: metadata and decoder round differently.
    path.unlink()
    soundfile.write(str(path), np.zeros(15_200, dtype=np.float32), 16_000, format="FLAC")
    assert len(recordings_of(gathered(world), world.data_dir, max_audio_s=None)) == 2


def test_a_missing_or_odd_file_stops_the_run(tmp_path):
    clips = (Clip("openslr/x_1", "uno", "x", 0.2), Clip("openslr/x_2", "dos", "x", 0.2))
    world = make_world(tmp_path, {"es/slr/ar": clips})
    (world.data_dir / "audio16k/openslr/x_1.flac").unlink()
    (world.data_dir / "audio16k/openslr/x_2.flac").write_bytes(b"not audio")
    with pytest.raises(PlanError) as error:
        recordings_of(gathered(world), world.data_dir, max_audio_s=None)
    message = str(error.value)
    assert message.startswith("2 recordings can't be transcribed")
    assert "openslr/x_1: no file at" in message
    assert "openslr/x_2: unreadable" in message


# --- Batches ----------------------------------------------------------------------------


def clip(name, language, seconds):
    return Recording(name, Path(f"{name}.flac"), round(seconds * 16_000), language)


PLAN_INPUT = [
    clip("a", "es", 5.0),
    clip("b", "es", 5.0),
    clip("c", "es", 3.0),
    clip("d", "es", 9.0),
    clip("e", "es", 1.0),
    clip("f", "ja", 2.0),
    clip("g", "ja", 8.0),
]


def shape(batches):
    return [[recording.id for recording in batch.recordings] for batch in batches]


def test_the_batch_plan_on_a_worked_example():
    # es by length: d 9, a 5, b 5, c 3, e 1 -> [d a] [b c] [e]. ja: g 8, f 2 -> [g f].
    # Longest batch first: [d a] (9 s), [g f] (8 s), [b c] (5 s), [e] (1 s).
    batches = plan_batches(PLAN_INPUT, 2)
    assert shape(batches) == [["d", "a"], ["g", "f"], ["b", "c"], ["e"]]
    assert [batch.language for batch in batches] == ["es", "ja", "es", "es"]
    assert [batch.index for batch in batches] == [0, 1, 2, 3]


def test_the_batch_plan_ignores_the_order_it_is_given():
    expected = plan_batches(PLAN_INPUT, 2)
    for seed in range(5):
        shuffled = PLAN_INPUT[:]
        random.Random(seed).shuffle(shuffled)
        assert plan_batches(shuffled, 2) == expected


def test_batch_size_one_and_a_batch_larger_than_the_work():
    assert shape(plan_batches(PLAN_INPUT, 1)) == [["d"], ["g"], ["a"], ["b"], ["c"], ["f"], ["e"]]
    assert shape(plan_batches(PLAN_INPUT, 99)) == [["d", "a", "b", "c", "e"], ["g", "f"]]
    assert plan_batches([], 4) == []
    with pytest.raises(ValueError, match="at least 1"):
        plan_batches(PLAN_INPUT, 0)
