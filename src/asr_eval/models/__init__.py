"""ASR systems behind one interface: Whisper, Qwen3-ASR, the mock, imports."""

import hashlib
import json
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path

from asr_eval import settings
from asr_eval.config import (
    DecodingConfig,
    MockModelSpec,
    ModelsConfig,
    ModelSpec,
    Qwen3AsrModel,
    WhisperModel,
)
from asr_eval.models.base import AsrModel


def backend_versions(spec: ModelSpec, config: ModelsConfig) -> dict[str, str]:
    """The versions of the packages that decode for this model, without importing them.

    They are part of a run's identity: the same model on another transformers is another run.
    """
    if spec.backend == "whisper_hf":
        return {name: metadata.version(name) for name in ("torch", "transformers")}
    if spec.backend == "qwen3_asr":
        return dict(config.qwen3_asr.worker.expect)
    return {}


def backend_config(spec: ModelSpec, config: ModelsConfig) -> dict[str, str]:
    """Digests of what else decides a backend's transcripts, for a run's identity.

    Qwen3-ASR: the names it is given for languages (another name is another prompt), and
    the lock of its side environment (every package in it, not just the three the worker
    reports). Whisper: nothing beyond its versions and pinned files.
    """
    if spec.backend != "qwen3_asr":
        return {}
    names = json.dumps(config.qwen3_asr.language_names, sort_keys=True, ensure_ascii=True)
    lock = settings.ENVS_DIR / config.qwen3_asr.worker.env / "uv.lock"
    return {
        "language_names_sha256": hashlib.sha256(names.encode()).hexdigest(),
        "env_lock_sha256": (
            hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else "no lock file"
        ),
    }


def build_model(
    name: str,
    spec: ModelSpec,
    config: ModelsConfig,
    decoding: DecodingConfig,
    *,
    texts: Mapping[str, str],
    models_dir: Path,
) -> AsrModel:
    """The adapter for a configured model. Nothing is loaded yet.

    `texts` maps each recording to its reference: only the mock uses it, to have something
    to say. A pinned model's files have to be on disk and verified already; a missing one
    stops here, with the command that fetches it. Heavy imports stay inside each branch,
    so a mock run never imports torch.
    """
    if isinstance(spec, MockModelSpec):
        from asr_eval.models.mock import MockModel

        return MockModel(name, texts)
    if isinstance(spec, WhisperModel):
        from asr_eval.models.store import require_model
        from asr_eval.models.whisper_hf import WhisperHf

        return WhisperHf(name, spec, decoding, require_model(models_dir, name, spec))
    if isinstance(spec, Qwen3AsrModel):
        from asr_eval.models.qwen3_asr import Qwen3Asr, WorkerError, worker_command
        from asr_eval.models.store import require_model

        if decoding.num_beams != 1:
            raise WorkerError(
                f"{name}: qwen-asr exposes no decoding options, so it can only decode greedily."
                f" A run stored as {decoding.num_beams} beams would not be one."
            )
        worker = config.qwen3_asr.worker
        env_dir = settings.ENVS_DIR / worker.env
        folder = require_model(models_dir, name, spec)
        return Qwen3Asr(
            name,
            worker_command(env_dir, folder, spec, decoding),
            expect=worker.expect,
            language_names=config.qwen3_asr.language_names,
            lock_file=env_dir / "uv.lock",
        )
    raise NotImplementedError(f"no adapter yet for the {spec.backend} backend ({name})")
