"""The Whisper adapter, on CPU with a small random model built in memory: nothing is
downloaded. `make smoke` covers what only a GPU and real weights can: fp16, SDPA attention
and the real tokenizer.
"""

import io

import numpy as np
import pytest
import soundfile
import torch
from transformers import (
    GenerationConfig,
    LogitsProcessor,
    LogitsProcessorList,
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
)
from transformers.models.whisper.tokenization_whisper import LANGUAGES

from asr_eval.config import DecodingConfig, WhisperModel, load_slices_config
from asr_eval.models.base import Audio
from asr_eval.models.whisper_hf import (
    WhisperError,
    WhisperHf,
    generate_kwargs,
    language_codes,
)

END = 50257  # Whisper's end-of-text token, which is also its padding
FIRST_LANGUAGE = 50259
SPEC = WhisperModel(
    backend="whisper_hf",
    repo_id="acme/tiny-asr",
    revision="a" * 40,
    license="Apache-2.0",
    dtype="float32",
    batch_size=2,
    files=[{"path": "config.json", "size": 1, "digest": "git-sha1:" + "0" * 40}],
)


def decoding(max_new_tokens=6, num_beams=1):
    return DecodingConfig(num_beams=num_beams, max_new_tokens=max_new_tokens)


class WordsForTokens:
    """A tokenizer stand-in: each token ID becomes a word, after a leading space."""

    def __init__(self):
        self.calls = []

    def batch_decode(self, tokens, **options):
        self.calls.append(options)
        return ["".join(f" t{i}" for i in row if i != END) for row in tokens.tolist()]


def small_whisper():
    """A multilingual Whisper with random weights and 16-dimensional layers."""
    config = WhisperConfig(
        vocab_size=51865, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, num_mel_bins=80, max_source_positions=1500, max_target_positions=448,
        pad_token_id=END, bos_token_id=END, eos_token_id=END, decoder_start_token_id=50258,
    )  # fmt: skip
    torch.manual_seed(0)
    model = WhisperForConditionalGeneration(config).eval()
    model.generation_config = GenerationConfig(
        bos_token_id=END, eos_token_id=END, pad_token_id=END, decoder_start_token_id=50258,
        max_length=448, is_multilingual=True,
        lang_to_id={f"<|{code}|>": FIRST_LANGUAGE + i for i, code in enumerate(LANGUAGES)},
        task_to_id={"transcribe": 50359, "translate": 50358}, no_timestamps_token_id=50363,
        prev_sot_token_id=50361, max_initial_timestamp_index=50, return_timestamps=False,
        suppress_tokens=[], begin_suppress_tokens=[220, END],
    )  # fmt: skip
    return model


@pytest.fixture(scope="module")
def whisper():
    return small_whisper()


def adapter(model, *, features=None, **options):
    made = WhisperHf("tiny-asr", SPEC, decoding(**options), folder=None, device="cpu")
    made.attach(model, features or WhisperFeatureExtractor(), WordsForTokens())
    return made


def clip(tmp_path, name, samples):
    path = tmp_path / f"{name}.flac"
    buffer = io.BytesIO()
    soundfile.write(buffer, samples, 16_000, format="FLAC", subtype="PCM_16")
    path.write_bytes(buffer.getvalue())
    return Audio(id=f"x/{name}", path=path, n_samples=len(samples))


@pytest.fixture
def two_clips(tmp_path):
    tone = (0.1 * np.sin(np.arange(16_000) / 9)).astype(np.float32)
    return [clip(tmp_path, "a", np.zeros(8_000, dtype=np.float32)), clip(tmp_path, "b", tone)]


def record_generate(model, monkeypatch):
    calls = []
    real = model.generate

    def generate(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(model, "generate", generate)
    return calls


# --- What generate is told ---------------------------------------------------------------


def test_the_pinned_arguments_are_greedy_with_every_fallback_off():
    assert generate_kwargs(DecodingConfig(num_beams=1, max_new_tokens=440)) == {
        "task": "transcribe",
        "return_timestamps": False,
        "num_beams": 1,
        "max_new_tokens": 440,
        "do_sample": False,
        "temperature": 0.0,
        "compression_ratio_threshold": None,
        "logprob_threshold": None,
        "no_speech_threshold": None,
        "condition_on_prev_tokens": False,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "length_penalty": 1.0,
    }


def test_the_beam_variant_changes_the_beam_and_nothing_else():
    greedy = generate_kwargs(DecodingConfig(num_beams=1, max_new_tokens=440))
    beam = generate_kwargs(DecodingConfig(num_beams=5, max_new_tokens=440))
    assert {key for key in greedy if greedy[key] != beam[key]} == {"num_beams"}
    assert beam["num_beams"] == 5


def test_a_forced_run_passes_exactly_the_pinned_arguments_and_the_language(
    whisper, two_clips, monkeypatch
):
    calls = record_generate(whisper, monkeypatch)
    model = adapter(whisper)
    hyps = model.transcribe(two_clips, "ja")
    ((args, kwargs),) = calls  # one call for the batch
    assert tuple(args[0].shape) == (2, 80, 3000)  # each clip padded to one 30 s window
    assert tuple(kwargs.pop("attention_mask").shape) == (2, 3000)
    assert kwargs.pop("language") == "ja"
    assert kwargs == generate_kwargs(decoding())
    assert [hyp.detected_language for hyp in hyps] == [None, None]


def test_the_installed_generate_accepts_every_pinned_argument(whisper, two_clips):
    # The real `generate` of the installed transformers, on random weights. A renamed or
    # dropped argument fails here, on CPU, before any GPU run.
    hyps = adapter(whisper).transcribe(two_clips, "es")
    assert len(hyps) == 2
    assert all(hyp.text.startswith(" t") for hyp in hyps)  # stored as decoded, space and all
    assert len({hyp.batch_s for hyp in hyps}) == 1  # one time for the batch
    assert hyps[0].batch_s > 0
    beam = adapter(whisper, num_beams=5).transcribe(two_clips, "es")
    assert len(beam) == 2


def test_the_tokenizer_is_told_to_skip_special_tokens_and_clean_up_nothing(whisper, two_clips):
    model = adapter(whisper)
    model.transcribe(two_clips, "es")
    assert model._tokenizer.calls == [
        {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
    ]


# --- Auto mode ---------------------------------------------------------------------------


def test_an_auto_run_detects_records_and_then_states_the_language(whisper, two_clips, monkeypatch):
    calls = record_generate(whisper, monkeypatch)
    hyps = adapter(whisper).transcribe(two_clips, None)
    detected = [hyp.detected_language for hyp in hyps]
    assert all(code in LANGUAGES for code in detected)
    ((args, kwargs),) = calls
    assert args == ()
    assert kwargs["language"] == detected  # a list, one per clip: never None
    assert "encoder_outputs" in kwargs  # the encoder ran once, for detection and decoding


def test_detecting_first_gives_the_tokens_that_whisper_own_auto_mode_gives(whisper, two_clips):
    model = adapter(whisper)
    ours = [hyp.text for hyp in model.transcribe(two_clips, None)]
    samples = [soundfile.read(str(audio.path), dtype="float32")[0] for audio in two_clips]
    inputs = WhisperFeatureExtractor()(
        samples, sampling_rate=16_000, return_tensors="pt", padding="max_length",
        return_attention_mask=True,
    )  # fmt: skip
    with torch.inference_mode():
        theirs = whisper.generate(
            inputs.input_features, attention_mask=inputs.attention_mask, language=None,
            **generate_kwargs(decoding()),
        )  # fmt: skip
    assert ours == WordsForTokens().batch_decode(theirs)


def test_language_tokens_map_back_to_codes():
    assert language_codes({"<|en|>": 50259, "<|ja|>": 50266}) == {50259: "en", 50266: "ja"}


def test_whisper_knows_every_decode_language_of_the_repo_slices():
    forced = {spec.forced_language for spec in load_slices_config().slices}
    assert forced <= set(LANGUAGES)
    assert {"tr", "vi"} <= set(LANGUAGES)  # the two planned markets


# --- Token counts and the limit ----------------------------------------------------------


def test_a_hypothesis_as_long_as_the_limit_is_flagged(whisper, two_clips, monkeypatch):
    def canned(rows):
        monkeypatch.setattr(whisper, "generate", lambda *args, **kwargs: torch.tensor(rows))
        return adapter(whisper, max_new_tokens=4).transcribe(two_clips, "es")

    # The end token is not part of the output: shorter rows are padded with it.
    stopped = canned([[5, 6, END, END], [7, 8, 9, END]])
    assert [(hyp.n_tokens, hyp.truncated) for hyp in stopped] == [(2, False), (3, False)]
    assert [hyp.text for hyp in stopped] == [" t5 t6", " t7 t8 t9"]
    cut = canned([[5, 6, 7, 8], [5, END, END, END]])
    assert [(hyp.n_tokens, hyp.truncated) for hyp in cut] == [(4, True), (1, False)]
    silent = canned([[END, END, END, END], [5, END, END, END]])
    assert (silent[0].text, silent[0].n_tokens, silent[0].truncated) == ("", 0, False)


def test_random_weights_run_to_the_limit_and_say_so(whisper, two_clips):
    hyps = adapter(whisper, max_new_tokens=6).transcribe(two_clips, "es")
    assert [(hyp.n_tokens, hyp.truncated) for hyp in hyps] == [(6, True), (6, True)]


def test_token_counts_do_not_assume_that_padding_is_the_end_token(two_clips, monkeypatch):
    # In OpenAI's checkpoints they are the same token. A fine-tuned one may differ.
    model = small_whisper()
    model.generation_config.pad_token_id = 50256
    monkeypatch.setattr(
        model, "generate", lambda *a, **k: torch.tensor([[5, 6, END, 50256], [7, 8, 9, END]])
    )
    hyps = adapter(model, max_new_tokens=4).transcribe(two_clips, "es")
    assert [(hyp.n_tokens, hyp.truncated) for hyp in hyps] == [(2, False), (3, False)]


class EndAt(LogitsProcessor):
    """Make row i write the end token once it has written `stops[i]` tokens. Everything
    else stays the installed `generate`: how it ends a row, pads it and hands it back."""

    def __init__(self, stops):
        self.stops = stops

    def __call__(self, input_ids, scores):
        written = input_ids.shape[-1] - 4  # after the four prefix tokens
        for row, stop in enumerate(self.stops):
            if written >= stop:
                scores[row, :] = -float("inf")
                scores[row, END] = 0.0
        return scores


def test_the_real_generate_ends_rows_by_itself_and_the_flag_follows_the_limit(
    whisper, tmp_path, monkeypatch
):
    # Six clips whose rows end after 1, 3, 5, 8, 12 and 30 tokens. With room for 40, each
    # row has its own length and none is flagged. With room for 5, the rows of 5 or more
    # are cut at 5 and flagged, and the shorter ones are untouched.
    stops = [1, 3, 5, 8, 12, 30]
    audio = [clip(tmp_path, f"n{i}", np.zeros(8_000, dtype=np.float32)) for i in range(6)]
    real = whisper.generate

    def generate(*args, **kwargs):
        return real(*args, logits_processor=LogitsProcessorList([EndAt(stops)]), **kwargs)

    monkeypatch.setattr(whisper, "generate", generate)
    free = adapter(whisper, max_new_tokens=40).transcribe(audio, "es")
    assert [hyp.n_tokens for hyp in free] == stops
    assert not any(hyp.truncated for hyp in free)
    capped = adapter(whisper, max_new_tokens=5).transcribe(audio, "es")
    assert [hyp.n_tokens for hyp in capped] == [1, 3, 5, 5, 5, 5]
    # The row that ends after exactly 5 is flagged too: its end token had no room.
    assert [hyp.truncated for hyp in capped] == [False, False, True, True, True, True]
    for whole, cut in zip(free, capped, strict=True):
        assert whole.text.startswith(cut.text)


# --- What is refused ---------------------------------------------------------------------


def test_a_hypothesis_that_one_pass_cannot_give_stops_the_run(whisper, two_clips, monkeypatch):
    # `generate` starts a second pass over a clip when the model writes two timestamp tokens
    # in a row, and the tokenizer would hide them. Tokens from 50364 on are timestamps.
    def canned(rows, **options):
        monkeypatch.setattr(whisper, "generate", lambda *args, **kwargs: torch.tensor(rows))
        return adapter(whisper, **options).transcribe(two_clips, "es")

    with pytest.raises(WhisperError, match="x/b: the hypothesis holds a timestamp token"):
        canned([[5, 6, END, END], [7, 50364, 50364, 9]], max_new_tokens=6)
    with pytest.raises(WhisperError, match="x/a: the hypothesis holds 5 tokens, which one pass"):
        canned([[5, 6, 7, 8, 9], [5, END, END, END, END]], max_new_tokens=4)
    assert (
        len(canned([[5, 6, 7, 8], [50363, END, END, END]], max_new_tokens=4)) == 2
    )  # 50363 is not one


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"no_speech_threshold": 0.6}, r"sets \{'no_speech_threshold': 0.6\}"),
        ({"logprob_threshold": -1.0}, "logprob_threshold"),
        ({"compression_ratio_threshold": 1.35}, "compression_ratio_threshold"),
        ({"no_timestamps_token_id": None}, "names no no-timestamps token"),
    ],
)
def test_a_checkpoint_whose_own_config_would_change_the_decoding_is_refused(setting, message):
    # `generate` takes a threshold the call leaves unset from the checkpoint's generation
    # config. A fine-tuned checkpoint saved with one would bring the fallback back.
    model = small_whisper()
    for key, value in setting.items():
        setattr(model.generation_config, key, value)
    with pytest.raises(WhisperError, match=message):
        adapter(model)


def test_a_clip_over_thirty_seconds_is_refused_never_cut(whisper, tmp_path):
    long = clip(tmp_path, "long", np.zeros(481_000, dtype=np.float32))
    with pytest.raises(WhisperError, match=r"x/long: 30.06 s is over Whisper's 30 s window"):
        adapter(whisper).transcribe([long], "es")
    exact = clip(tmp_path, "exact", np.zeros(480_000, dtype=np.float32))
    assert len(adapter(whisper).transcribe([exact], "es")) == 1  # 30 s itself is fine


@pytest.mark.parametrize(
    ("extractor", "options", "message"),
    [
        ({"dither": 0.001}, {}, "dither 0.001 would add noise"),
        ({"sampling_rate": 8_000}, {}, "wants 8000 Hz"),
        ({}, {"max_new_tokens": 445}, "more than the decoder's 444 positions"),
    ],
)
@pytest.mark.filterwarnings("ignore:At least one mel filter has all zero values")  # the 8 kHz one
def test_a_model_or_extractor_that_does_not_fit_is_refused_at_load(
    whisper, extractor, options, message
):
    with pytest.raises(WhisperError, match=message):
        adapter(whisper, features=WhisperFeatureExtractor(**extractor), **options)
    assert adapter(whisper, max_new_tokens=444).decoding.max_new_tokens == 444


def test_an_english_only_whisper_is_refused():
    model = small_whisper()
    model.generation_config.lang_to_id = None
    with pytest.raises(WhisperError, match="not a multilingual Whisper"):
        adapter(model)


def test_no_gpu_means_no_vram_figure(whisper):
    assert adapter(whisper).vram() is None
