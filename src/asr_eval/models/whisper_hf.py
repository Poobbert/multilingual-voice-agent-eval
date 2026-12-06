"""Whisper on Hugging Face transformers: batched, fp16, SDPA attention.

What runs is pinned here, argument by argument, so that "greedy, temperature 0, no
timestamps, no fallback" is what `generate` is told and not what a default happens to be:

- one pass per clip (every clip is 30 s or shorter; a longer one is refused, never cut).
  `generate` starts a second pass over a clip when the model writes two timestamp tokens in
  a row, whatever was asked, and the tokenizer would then hide it. So a hypothesis that
  holds a timestamp token, or more tokens than the limit, stops the run;
- no sampling and a single temperature, so the temperature ladder never starts;
- none of the three thresholds (compression ratio, log-probability, no-speech) that would
  re-decode or drop a segment: a hallucination is measured, not hidden. `generate`
  takes a threshold left unset from the checkpoint's own generation config, so a
  checkpoint that sets one is refused when it loads;
- the language is always passed in. In an auto run it is detected first, recorded, and then
  passed, so a language stored in a checkpoint's generation config can never apply quietly.

The text is stored as the tokenizer decodes it, leading space and all.
"""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from asr_eval.config import DecodingConfig, WhisperModel
from asr_eval.data.audio import SAMPLE_RATE, read_samples
from asr_eval.models.base import Audio, Hypothesis, LoadInfo, Vram

if TYPE_CHECKING:
    import torch

MAX_AUDIO_S = 30.0  # Whisper's window
N_SAMPLES = int(MAX_AUDIO_S * SAMPLE_RATE)
N_FRAMES = 3000  # the window in mel frames
PREFIX_TOKENS = 4  # start of transcript, language, task, no timestamps
# `generate` reads each of these from the checkpoint's generation config when the call
# leaves it unset, so "not passed" is not "off".
FALLBACK_THRESHOLDS = ("compression_ratio_threshold", "logprob_threshold", "no_speech_threshold")
MIB = 1024 * 1024


class WhisperError(RuntimeError):
    """The model or a clip is not what this adapter decodes."""


def generate_kwargs(decoding: DecodingConfig) -> dict[str, object]:
    """Everything `generate` is told besides the audio and the language."""
    return {
        "task": "transcribe",
        "return_timestamps": False,
        "num_beams": decoding.num_beams,
        "max_new_tokens": decoding.max_new_tokens,
        # No sampling, one temperature: the fallback ladder needs a tuple of them.
        "do_sample": False,
        "temperature": 0.0,
        # The three heuristics that re-decode or drop a segment are off.
        "compression_ratio_threshold": None,
        "logprob_threshold": None,
        "no_speech_threshold": None,
        "condition_on_prev_tokens": False,
        # Stated, so a value in a checkpoint's generation config can't change them.
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "length_penalty": 1.0,
    }


def language_codes(lang_to_id: dict[str, int]) -> dict[int, str]:
    """Token ID to language code, from a generation config's `lang_to_id` (`<|ja|>`: 50266)."""
    return {token_id: token.strip("<|>") for token, token_id in lang_to_id.items()}


class WhisperHf:
    max_audio_s: float | None = MAX_AUDIO_S

    def __init__(
        self,
        name: str,
        spec: WhisperModel,
        decoding: DecodingConfig,
        folder: Path,
        *,
        device: str = "cuda",
    ) -> None:
        self.name = name
        self.spec = spec
        self.decoding = decoding
        self.folder = folder
        self.device = device
        self.kwargs = generate_kwargs(decoding)
        self._model: Any = None
        self._features: Any = None
        self._tokenizer: Any = None
        self._codes: dict[int, str] = {}
        self._not_text: tuple[int, ...] = ()  # end of text and padding: not counted
        self._timestamps_from: int = -1  # token IDs from here on are timestamps

    # --- Loading ------------------------------------------------------------------------

    def load(self) -> LoadInfo:
        import torch
        import transformers
        from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration
        from transformers import WhisperTokenizerFast as Tokenizer

        # "Both max_new_tokens and max_length are set" on every call, among others: the
        # log is for progress. Anything that matters raises.
        transformers.logging.set_verbosity_error()
        started = time.monotonic()
        on_gpu = self.device.startswith("cuda")
        if on_gpu:
            # Whisper's two convolutions: the same algorithm every time, whatever is fastest.
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.cuda.reset_peak_memory_stats()
        model = WhisperForConditionalGeneration.from_pretrained(
            self.folder,
            dtype=getattr(torch, self.spec.dtype),
            attn_implementation=self.spec.attention,
            local_files_only=True,
        )
        self.attach(
            model.to(self.device).eval(),
            WhisperFeatureExtractor.from_pretrained(self.folder, local_files_only=True),
            Tokenizer.from_pretrained(self.folder, local_files_only=True),
        )
        if on_gpu:
            torch.cuda.synchronize()
        return LoadInfo(
            backend="whisper_hf",
            device=torch.cuda.get_device_name(0) if on_gpu else self.device,
            dtype=str(self._model.dtype).removeprefix("torch."),
            attention=str(getattr(self._model.config, "_attn_implementation", None)),
            load_s=time.monotonic() - started,
            versions={
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda": str(torch.version.cuda),
                "cudnn": str(torch.backends.cudnn.version()) if on_gpu else "none",
            },
        )

    def attach(self, model: Any, features: Any, tokenizer: Any) -> None:  # noqa: ANN401
        """Take a loaded model, feature extractor and tokenizer, and check they fit.

        `load` calls it; tests call it with a small model built in memory.
        """
        config = model.generation_config
        if features.sampling_rate != SAMPLE_RATE or features.n_samples != N_SAMPLES:
            raise WhisperError(
                f"{self.name}: the feature extractor wants {features.sampling_rate} Hz and"
                f" {features.n_samples} samples, not {SAMPLE_RATE} Hz and {N_SAMPLES}"
            )
        if getattr(features, "dither", 0.0):
            raise WhisperError(
                f"{self.name}: dither {features.dither} would add noise to the audio"
            )
        room = model.config.max_target_positions - PREFIX_TOKENS
        if self.decoding.max_new_tokens > room:
            raise WhisperError(
                f"{self.name}: max_new_tokens {self.decoding.max_new_tokens} is more than the"
                f" decoder's {room} positions after its prefix"
            )
        if not getattr(config, "lang_to_id", None):
            raise WhisperError(f"{self.name}: not a multilingual Whisper (no language tokens)")
        if getattr(config, "no_timestamps_token_id", None) is None:
            raise WhisperError(f"{self.name}: its generation config names no no-timestamps token")
        switched_on = {
            key: getattr(config, key)
            for key in FALLBACK_THRESHOLDS
            if getattr(config, key, None) is not None
        }
        if switched_on:
            raise WhisperError(
                f"{self.name}: its generation config sets {switched_on}, and `generate` would"
                " use them: a segment could be decoded again or dropped. This harness decodes"
                " with none of them."
            )
        self._model, self._features, self._tokenizer = model, features, tokenizer
        self._codes = language_codes(config.lang_to_id)
        self._not_text = tuple({int(config.eos_token_id), int(config.pad_token_id)})
        self._timestamps_from = int(config.no_timestamps_token_id) + 1

    # --- Decoding -----------------------------------------------------------------------

    def _sync(self) -> None:
        if self.device.startswith("cuda"):
            import torch

            torch.cuda.synchronize()

    def transcribe(self, batch: Sequence[Audio], language: str | None) -> list[Hypothesis]:
        import torch

        samples = [read_samples(audio.path) for audio in batch]
        for audio, clip in zip(batch, samples, strict=True):
            if len(clip) > N_SAMPLES:
                raise WhisperError(
                    f"{audio.id}: {len(clip) / SAMPLE_RATE:.2f} s is over Whisper's"
                    f" {MAX_AUDIO_S:g} s window; it is refused, never cut"
                )
        self._sync()
        started = time.monotonic()
        with torch.inference_mode():
            tokens, detected = self._decode(samples, language)
        is_text = torch.ones_like(tokens, dtype=torch.bool)
        for token_id in self._not_text:
            is_text &= tokens != token_id
        counts = is_text.sum(dim=1).tolist()
        stamped = (tokens >= self._timestamps_from).any(dim=1).tolist()
        for audio, count, has_timestamp in zip(batch, counts, stamped, strict=True):
            if has_timestamp or count > self.decoding.max_new_tokens:
                raise WhisperError(
                    f"{audio.id}: the hypothesis holds"
                    f" {'a timestamp token' if has_timestamp else f'{count} tokens'}, which one"
                    f" pass of at most {self.decoding.max_new_tokens} tokens with no timestamps"
                    " can't give: `generate` decoded this clip in more than one pass"
                )
        texts = self._tokenizer.batch_decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        self._sync()
        batch_s = time.monotonic() - started
        return [
            Hypothesis(
                text=text,
                detected_language=None if detected is None else detected[i],
                batch_s=batch_s,
                n_tokens=int(counts[i]),
                # The end token is not counted, so a row as long as the limit never
                # reached it.
                truncated=counts[i] >= self.decoding.max_new_tokens,
            )
            for i, text in enumerate(texts)
        ]

    def _decode(
        self, samples: Sequence[Any], language: str | None
    ) -> tuple["torch.Tensor", list[str] | None]:
        model = self._model
        inputs = self._features(
            list(samples),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            return_attention_mask=True,
            device=self.device,
        )
        features = inputs.input_features.to(self.device, dtype=model.dtype)
        mask = inputs.attention_mask.to(self.device)
        if features.shape[-1] != N_FRAMES:
            raise WhisperError(f"{features.shape[-1]} mel frames, not the {N_FRAMES} of one window")
        if language is not None:
            tokens = model.generate(features, attention_mask=mask, language=language, **self.kwargs)
            return tokens, None
        # Auto: one pass through the encoder, the language read off it and recorded, then
        # decoding with that language stated for each clip.
        encoded = model.get_encoder()(features)
        detected = [self._codes[int(i)] for i in model.detect_language(encoder_outputs=encoded)]
        tokens = model.generate(
            encoder_outputs=encoded, attention_mask=mask, language=detected, **self.kwargs
        )
        return tokens, detected

    # --- Memory and shutdown ------------------------------------------------------------

    def vram(self) -> Vram | None:
        if not self.device.startswith("cuda"):
            return None
        import torch

        return Vram(
            allocated_mib=torch.cuda.max_memory_allocated() // MIB,
            reserved_mib=torch.cuda.max_memory_reserved() // MIB,
        )

    def close(self) -> None:
        """Put the model down and hand its memory back, so that what `nvidia-smi` shows
        after a run is other processes' memory and not this one's cache."""
        self._model = None
        if self.device.startswith("cuda"):
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
