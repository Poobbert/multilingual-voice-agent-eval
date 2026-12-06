"""What every ASR system looks like to the runner.

A model gets a batch of recordings and the language to force, or None to detect it, and
returns one hypothesis per recording, in order. The text is raw: nothing is normalized
before it is stored.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from asr_eval.data.audio import SAMPLE_RATE

# Bump when adapter or batching code changes in a way that could change a transcript. It
# is part of a run's fingerprint, so an old run is never resumed by new decoding code.
DECODE_VERSION = "1"


@dataclass(frozen=True, slots=True)
class Audio:
    """One recording handed to a model."""

    id: str
    path: Path
    n_samples: int  # at 16 kHz, from the file's header

    @property
    def duration_s(self) -> float:
        return self.n_samples / SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class Hypothesis:
    text: str  # raw, as the model wrote it
    detected_language: str | None  # None when the language was forced
    # Model time of the batch this was decoded in, from samples in memory to text, measured
    # in the process that holds the model. Reading the file is outside it.
    batch_s: float
    n_tokens: int | None = None
    truncated: bool = False  # the decoder stopped at max_new_tokens


@dataclass(frozen=True, slots=True)
class Vram:
    """Peak GPU memory of the process that holds the model, as torch counts it."""

    allocated_mib: int
    reserved_mib: int


@dataclass(frozen=True)
class LoadInfo:
    """A model as it loaded, which is what a run records, not what the config asked for."""

    backend: str
    device: str
    dtype: str | None
    attention: str | None
    load_s: float
    versions: dict[str, str] = field(default_factory=dict)


class AsrModel(Protocol):
    name: str
    max_audio_s: float | None  # a longer clip is refused before the run starts; None: no limit

    def load(self) -> LoadInfo: ...

    def transcribe(self, batch: Sequence[Audio], language: str | None) -> list[Hypothesis]: ...

    def vram(self) -> Vram | None: ...

    def close(self) -> None: ...
