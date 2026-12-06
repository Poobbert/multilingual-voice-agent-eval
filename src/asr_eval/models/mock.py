"""A deterministic stand-in for a recognizer, so the runner is tested on CPU.

It answers from a table of texts, by recording ID, and never reads the audio. It imports no
torch, so a run with it starts in a fraction of a second.
"""

import hashlib
from collections.abc import Mapping, Sequence

from asr_eval.models.base import Audio, Hypothesis, LoadInfo, Vram

UNDETERMINED = "und"  # what auto mode reports for a recording the table doesn't name


class MockFailure(RuntimeError):
    """The crash a test asked for."""


def batch_mark(batch: Sequence[Audio]) -> str:
    """Eight hex digits that depend on which recordings share a batch, and on their order."""
    return hashlib.sha256("\n".join(audio.id for audio in batch).encode()).hexdigest()[:8]


class MockModel:
    max_audio_s: float | None = None

    def __init__(
        self,
        name: str,
        texts: Mapping[str, str],
        *,
        detected: Mapping[str, str] | None = None,
        fail_at_batch: int | None = None,
        mark_batches: bool = False,
    ) -> None:
        """`texts` maps a recording ID to what the mock "hears".

        `fail_at_batch=k` raises on the k-th batch, counted from 1. `mark_batches` appends
        `batch_mark` to every text, so two runs agree only if they cut the same batches.
        """
        self.name = name
        self.texts = texts
        self.detected = detected or {}
        self.fail_at_batch = fail_at_batch
        self.mark_batches = mark_batches
        self.calls: list[tuple[tuple[str, ...], str | None]] = []

    def load(self) -> LoadInfo:
        return LoadInfo(backend="mock", device="cpu", dtype=None, attention=None, load_s=0.0)

    def transcribe(self, batch: Sequence[Audio], language: str | None) -> list[Hypothesis]:
        if self.fail_at_batch is not None and len(self.calls) + 1 == self.fail_at_batch:
            raise MockFailure(f"mock: asked to fail at batch {self.fail_at_batch}")
        self.calls.append((tuple(audio.id for audio in batch), language))
        mark = f" #{batch_mark(batch)}" if self.mark_batches else ""
        return [
            Hypothesis(
                text=self.texts[audio.id] + mark,
                detected_language=(
                    self.detected.get(audio.id, UNDETERMINED) if language is None else None
                ),
                batch_s=0.0,
            )
            for audio in batch
        ]

    def vram(self) -> Vram | None:
        return None

    def close(self) -> None:
        return None
