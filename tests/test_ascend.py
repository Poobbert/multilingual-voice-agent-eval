"""ASCEND adapter: conversations, units, the re-split and the official comparability set.

The fixture mirrors ASCEND's structure in miniature:
- conversations are slot pairs (slots 2k-1 and 2k);
- speaker 1 takes part twice (conversations 1 and 11), which links {1, 2, 21} into one unit;
- the official test split is speaker 3, whose partner (speaker 4) is in official train.
"""

import copy
import hashlib
import io
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile
import yaml

from asr_eval import settings
from asr_eval.config import SlicesConfig
from asr_eval.data.ascend import AscendAdapter, AscendFormatError, conversation_of, units_of
from asr_eval.data.build import build, check
from asr_eval.data.manifest import Utterance
from asr_eval.data.splits import assert_disjoint
from asr_eval.metrics.bootstrap import Clustering, cluster_of

# conversation -> (slot, speaker) pairs
CONVERSATIONS = {
    1: [(1, 1), (2, 2)],
    2: [(3, 3), (4, 4)],
    3: [(5, 5), (6, 6)],
    4: [(7, 7), (8, 8)],
    5: [(9, 9), (10, 10)],
    11: [(21, 21), (22, 1)],
}
OFFICIAL = {3: "test", 5: "validation"}  # speaker -> official split; others are train
TEXT = {"zh": "他们明天来", "en": "they came back late", "mixed": "他们明天来campus"}


def wav(seconds):
    buffer = io.BytesIO()
    soundfile.write(buffer, 0.1 * np.ones(int(seconds * 16_000)), 16_000, format="WAV")
    return buffer.getvalue()


def make_rows(odd_conversation=False):
    rows = {"train": [], "validation": [], "test": []}
    line = 0
    for slots in CONVERSATIONS.values():
        for slot, speaker in slots:
            for tag in ("zh", "en", "mixed"):
                line += 1
                seconds = 0.2 if (speaker, tag) == (7, "en") else 1.0  # one too short
                pattern = "ses1_spk{slot}_1_L{line}" if slot == 9 else "ses1_spk{slot}_L{line}"
                name = pattern.format(slot=slot, line=line) + f"_{line:.4f}_{seconds:.4f}.wav"
                split = OFFICIAL.get(speaker, "train")
                rows[split].append(
                    {
                        "id": f"{len(rows[split]):05d}",
                        "path": "/tmp/whatever",
                        "audio": {"bytes": wav(seconds), "path": name},
                        "transcription": TEXT[tag],
                        "duration": seconds,
                        "language": tag,
                        "original_speaker_id": speaker,
                        "session_id": 1,
                        "topic": "education",
                    }
                )
    if odd_conversation:  # a third speaker in conversation 1
        extra = dict(rows["train"][0], original_speaker_id=99)
        extra["audio"] = {"bytes": wav(1.0), "path": "ses1_spk2_L999_0.0_1.0.wav"}
        rows["train"].append(extra)
    return rows


def write_parquets(root, rows):
    pins = []
    for split, items in rows.items():
        table = pa.Table.from_pylist(items)
        table = table.set_column(
            table.schema.get_field_index("duration"),
            "duration",
            pa.array([r["duration"] for r in items], pa.float32()),
        )
        path = f"main/{split}-00000-of-00001.parquet"
        dest = root / "ascend" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dest)
        data = dest.read_bytes()
        pins.append(
            {
                "path": path,
                "size": len(data),
                "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            }
        )
    return pins


def make_config(pins):
    raw = copy.deepcopy(yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text()))
    raw["sources"]["ascend"].update(files=pins, test_pairs=1, dev_pairs=1)
    raw["rules"] = {
        "min_speakers": 2,
        "min_utterances": 2,
        "cap": 1000,
        "min_duration_s": 0.3,
        "max_duration_s": 30.0,
        "duration_tolerance_s": 0.1,
    }
    raw["slices"] = [s for s in raw["slices"] if s["source"] == "ascend"]
    return SlicesConfig.model_validate(raw)


@pytest.fixture
def world(tmp_path):
    pins = write_parquets(tmp_path / "raw", make_rows())
    config = make_config(pins)
    lines = []
    return config, AscendAdapter(config, tmp_path / "raw", lines.append), lines


@pytest.mark.parametrize(
    ("name", "conversation"),
    [
        ("ses1_spk17_L3818_9.3200_0.6400.wav", 9),
        ("ses1_spk15_1_L3242_1.0000_2.0000.wav", 8),
        ("ses2_spk21_L10_0.1_0.2.wav", 11),
        ("ses2_spk22_L11_0.1_0.2.wav", 11),
        ("ses1_spk1_L1_0.0_1.0.wav", 1),
    ],
)
def test_conversation_is_the_slot_pair(name, conversation):
    assert conversation_of(name) == conversation


def test_unexpected_file_name_is_rejected():
    with pytest.raises(AscendFormatError):
        conversation_of("utterance_17.wav")


def test_units_are_connected_components():
    units = units_of({1: {"a", "b"}, 2: {"c", "d"}, 11: {"e", "a"}})
    assert units == [frozenset({"a", "b", "e"}), frozenset({"c", "d"})]


def test_load_re_splits_by_unit(world):
    _, adapter, _ = world
    records = adapter.load()
    split_of = {r.speaker_id: r.split for r in records}
    # The official-test speaker's whole conversation goes to test.
    assert split_of["speaker_03"] == split_of["speaker_04"] == "test"
    # Speaker 1's two conversations stay together, with both partners.
    assert split_of["speaker_01"] == split_of["speaker_02"] == split_of["speaker_21"] == "train"
    assert Counter(split_of.values()) == {"test": 4, "dev": 2, "train": 5}
    for key in ("conversation", "unit"):
        by_split = {}
        for r in records:
            by_split.setdefault(r.split, set()).add(r.meta[key])
        assert_disjoint(key, by_split)
    assert any("conversations straddle two official splits" in n for n in adapter.notes)
    assert any("speaker_01 took part in two conversations" in n for n in adapter.notes)


def test_split_table(world):
    _, adapter, _ = world
    adapter.load()
    lines = adapter.split_tables()["ascend_speakers.tsv"].splitlines()
    assert lines[0] == "speaker\tunit\tconversations\tsplit\tofficial_split"
    assert "speaker_01\tspeaker_01+speaker_02+speaker_21\t1,11\ttrain\ttrain" in lines
    assert "speaker_03\tspeaker_03+speaker_04\t2\ttest\ttest" in lines


def test_a_conversation_with_three_speakers_is_rejected(tmp_path):
    pins = write_parquets(tmp_path / "raw", make_rows(odd_conversation=True))
    with pytest.raises(AscendFormatError, match="exactly two speakers"):
        AscendAdapter(make_config(pins), tmp_path / "raw", print).load()


def test_select_by_tag_and_official_scheme(world):
    config, adapter, _ = world
    records = adapter.load()
    specs = {spec.name: spec for spec in config.slices}
    mixed = adapter.select(specs["zh-en/ascend/mixed"], records)
    assert {r.meta["tag"] for r in mixed} == {"mixed"}
    official = adapter.select(specs["zh-en/ascend-official"], records)
    assert {r.speaker_id for r in official} == {"speaker_03"}
    assert {r.meta["tag"] for r in official} == {"zh", "en", "mixed"}


def test_raw_audio_reads_the_right_bytes(world):
    _, adapter, _ = world
    records = adapter.load()
    wanted = [r for r in records if r.speaker_id in ("speaker_03", "speaker_09")]
    got = dict((r.id, raw.data) for r, raw in adapter.raw_audio(wanted))
    assert set(got) == {r.id for r in wanted}
    assert all(data[:4] == b"RIFF" for data in got.values())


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
    assert statuses == {
        "zh-en/ascend/zh": "reported",
        "zh-en/ascend/en": "reported",
        "zh-en/ascend/mixed": "reported",
        "zh-en/ascend-official": "comparability",
    }
    assert any("conversations are disjoint" in c for c in result.checks)
    assert (manifests_dir / "splits" / "ascend_speakers.tsv").exists()
    assert check(config, data_dir=data_dir, manifests_dir=manifests_dir, log=lines.append) == []


def test_every_record_names_the_unit_that_the_bootstrap_resamples(world):
    """`cluster_of` reads `meta["unit"]` for ASCEND. This ties that key to the adapter: every
    record has it, the two sides of a conversation share it, and in dev and test a unit is
    exactly one two-person conversation, which is why the docs call the cluster a conversation."""
    _, adapter, _ = world
    records = adapter.load()
    by_unit = {}
    for record in records:
        utt = Utterance.from_record(record, slice="zh-en/ascend/zh", language="zh", locale="zh-en")
        key, clustering = cluster_of(utt)
        assert key == record.meta["unit"]
        assert clustering == Clustering("conversation")
        if record.split in ("dev", "test"):
            by_unit.setdefault(key, set()).add((record.speaker_id, record.meta["conversation"]))
    assert by_unit
    for members in by_unit.values():
        assert len({speaker for speaker, _ in members}) == 2
        assert len({conversation for _, conversation in members}) == 1
