"""A tiny world for the runner's tests: a few real slices of the repo's config, holding
invented utterances, with manifests, committed ID lists, a build report and silent audio.

Every text here is made up. Nothing is copied from a dataset.
"""

import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
import yaml

from asr_eval import settings
from asr_eval.config import SlicesConfig
from asr_eval.data.build import adapter_class, full_manifest_path, id_list, id_list_path
from asr_eval.data.manifest import (
    Utterance,
    audio_path_for,
    dump_json,
    write_jsonl,
    write_text_atomic,
)

_RAW = yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Clip:
    """One invented utterance: its ID, speaker, length and text, and any manifest meta."""

    id: str
    text: str
    speaker: str | None = "s1"
    seconds: float = 0.5
    meta: Mapping[str, str | bool] | None = None


@dataclass(frozen=True)
class World:
    config: SlicesConfig
    data_dir: Path
    manifests_dir: Path
    results_dir: Path

    @property
    def report(self) -> dict[str, object]:
        return json.loads((self.manifests_dir / "build_report.json").read_text(encoding="utf-8"))

    def utterances(self, slice_name: str, split: str = "dev") -> list[Utterance]:
        from asr_eval.data.manifest import read_jsonl

        return read_jsonl(full_manifest_path(self.data_dir, slice_name, split))  # type: ignore[arg-type]


def _write_audio(path: Path, seconds: float) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    samples = np.zeros(round(seconds * 16_000), dtype=np.float32)
    soundfile.write(buffer, samples, 16_000, format="FLAC", subtype="PCM_16")
    path.write_bytes(buffer.getvalue())


def make_world(root: Path, slices: Mapping[str, Sequence[Clip]], *, split: str = "dev") -> World:
    """Build the world under `root`. `slices` maps a real slice name to its clips.

    The slice specs come from the repo's own `configs/slices.yaml`, so each fake slice has
    its real source, language, metric and forced language.
    """
    raw = dict(_RAW)
    raw["slices"] = [spec for spec in _RAW["slices"] if spec["name"] in slices]
    missing = set(slices) - {spec["name"] for spec in raw["slices"]}
    assert not missing, f"not in configs/slices.yaml: {missing}"
    config = SlicesConfig.model_validate(raw)
    data_dir, manifests_dir = root / "data", root / "manifests"
    entries: dict[str, object] = {}
    for spec in config.slices:
        utterances = []
        for clip in slices[spec.name]:
            _write_audio(data_dir / audio_path_for(clip.id), clip.seconds)
            utterances.append(
                Utterance(
                    id=clip.id,
                    source=spec.source,
                    split=split,  # type: ignore[arg-type]
                    language=spec.language,
                    locale=spec.locale,
                    slice=spec.name,
                    speaker_id=clip.speaker,
                    duration_s=clip.seconds,
                    ref_text=clip.text,
                    audio_path=audio_path_for(clip.id),
                    meta=dict(clip.meta or {}),
                )
            )
        write_jsonl(full_manifest_path(data_dir, spec.name, split), utterances)  # type: ignore[arg-type]
        listed = id_list(utterances, adapter_class(spec.source), config)
        if not spec.withheld:
            write_text_atomic(id_list_path(manifests_dir, spec.name, split), listed.text)  # type: ignore[arg-type]
        entries[spec.name] = {
            "source": spec.source,
            "role": spec.role,
            "language": spec.language,
            "metric": spec.metric,
            "status": spec.role if spec.role != "reported" else "reported",
            "withheld": spec.withheld,
            "splits": {split: {"sha256": listed.sha256, "utterances": len(utterances)}},
        }
    write_text_atomic(manifests_dir / "build_report.json", dump_json({"slices": entries}))
    return World(config, data_dir, manifests_dir, root / "results")


# Invented utterances, reused across the runner's tests. The English four give a hand-checked
# WER (tests/test_scoring.py); the Spanish, Japanese and mixed ones each show one rule.
EN = (
    Clip(
        "fleurs/en_us/a1", "the purple heron naps under a ladder", None, 0.9, {"sentence_id": "1"}
    ),
    Clip("fleurs/en_us/a2", "walruses seldom borrow my umbrella", None, 0.8, {"sentence_id": "2"}),
    Clip("fleurs/en_us/a3", "paint the gate lilac", None, 0.5, {"sentence_id": "3"}),
    Clip("fleurs/en_us/a4", "the kiln needs five more bricks", None, 0.7, {"sentence_id": "3"}),
)
ES = (
    Clip("openslr/arf_1_01", "el búho azul pinta la cometa", "arf_1", 0.6),
    Clip("openslr/arf_1_02", "tres ranas cantan en el tejado", "arf_1", 0.7),
    Clip("openslr/arm_2_01", "mi abuela colecciona relojes rotos", "arm_2", 0.4),
)
JA = (
    # neko ga mado de odorimasu: "the cat dances at the window"
    Clip("common_voice/ja/c1", "猫が窓で踊ります", "client-aaaa", 0.6),
    # aoi kasa o kaimashita: "I bought a blue umbrella"
    Clip("common_voice/ja/c2", "青い傘を買いました", "client-bbbb", 0.5),
)
# One ASCEND recording sits in both slices, as 220 real ones do.
SHARED = Clip(
    "ascend/ses9_spk1_L1_0.1_0.5",
    "lanterns drift past the quiet harbour",
    "spk1",
    0.5,
    {"unit": "c9"},
)
ASCEND_EN = (SHARED,)
ASCEND_OFFICIAL = (
    SHARED,
    Clip("ascend/ses9_spk2_L2_0.6_0.9", "我的企鹅喜欢 jazz music", "spk2", 0.3, {"unit": "c9"}),
)
SMASSIVE = (
    Clip(
        "speech-massive/es-ES/11", "apaga la lámpara del pasillo", "p-01", 0.4, {"massive_id": "11"}
    ),
    Clip(
        "speech-massive/es-ES/12",
        "pon un temporizador de nueve minutos",
        "p-02",
        0.5,
        {"massive_id": "12"},
    ),
    Clip("speech-massive/es-ES/13", "qué tiempo hará el jueves", "p-03", 0.3, {"massive_id": "13"}),
)
BORN_MEXICO = (SMASSIVE[0], SMASSIVE[2])

SLICES: dict[str, Sequence[Clip]] = {
    "en/fleurs": EN,
    "es/slr/ar": ES,
    "ja/cv": JA,
    "zh-en/ascend/en": ASCEND_EN,
    "zh-en/ascend-official": ASCEND_OFFICIAL,
    "es-es/smassive": SMASSIVE,
    "es-es/smassive/born-mexico": BORN_MEXICO,
}


def mock_run(world, heard=None, *, name="mock", patterns=("*",), split="dev", limit=None):
    """Run the mock over the world's slices and return the run's folder and record.

    `heard` maps a recording ID to what the mock writes for it; anything not listed is
    heard exactly as its reference. Two runs in one world need two names.
    """
    from datetime import date

    from asr_eval.config import DecodingConfig, MockModelSpec
    from asr_eval.models.mock import MockModel
    from asr_eval.runner import (
        GitState,
        gather,
        identity_for,
        open_run,
        plan_batches,
        recordings_of,
        transcribe,
    )

    works = gather(world.config, list(patterns), split, limit=limit, report=world.report,
                   data_dir=world.data_dir, manifests_dir=world.manifests_dir)  # fmt: skip
    texts = {utt.id: utt.ref_text for work in works for utt in work.utterances}
    texts.update({utt_id: text for utt_id, text in (heard or {}).items() if utt_id in texts})
    identity = identity_for(
        name, MockModelSpec(backend="mock", batch_size=4), works, split=split, lang="forced",
        decoding=DecodingConfig(num_beams=1, max_new_tokens=440), variant=None, versions={},
        seed=world.config.seed, limit=limit,
    )  # fmt: skip
    run_dir, record = open_run(world.results_dir, identity, today=date(2026, 11, 16), log=print)
    batches = plan_batches(recordings_of(works, world.data_dir, max_audio_s=None), 4)
    record = transcribe(run_dir, record, MockModel(name, texts), batches,
                        git=GitState("f" * 40, False), gpu_before=None, log=print)  # fmt: skip
    return run_dir, record
