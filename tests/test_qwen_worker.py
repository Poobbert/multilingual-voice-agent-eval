"""The Qwen3-ASR adapter against a stand-in worker, and the real worker's plumbing.

No GPU and no `qwen-asr` here: tests/fake_worker.py speaks the protocol. The real model is
covered by a `--limit` run on the GPU.
"""

import importlib.util
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile

from asr_eval import settings
from asr_eval.config import DecodingConfig, Qwen3AsrModel, load_models_config
from asr_eval.data.audio import read_samples
from asr_eval.models.base import Audio, Vram
from asr_eval.models.qwen3_asr import (
    ENV_ALLOW,
    Qwen3Asr,
    WorkerError,
    worker_command,
    worker_env,
)

FAKE = Path(__file__).with_name("fake_worker.py")
WORKER = settings.ENVS_DIR / "qwen-asr" / "worker.py"
NAMES = {"ja": "Japanese", "zh": "Chinese", "en": "English"}
EXPECT = {"qwen-asr": "0.0.6"}


def adapter(*flags, expect=EXPECT, **options):
    return Qwen3Asr(
        "qwen3-asr-x", [sys.executable, str(FAKE), *flags], expect=expect, language_names=NAMES,
        **options,
    )  # fmt: skip


def clips(*ids):
    return [
        Audio(id=utt_id, path=Path(f"/audio/{utt_id}.flac"), n_samples=16_000) for utt_id in ids
    ]


@pytest.fixture
def worker():
    made = []

    def start(*flags, **options):
        model = adapter(*flags, **options)
        made.append(model)
        return model

    yield start
    for model in made:
        model.close()


# --- The round trip ----------------------------------------------------------------------


def test_handshake_then_batches_in_order(worker):
    model = worker()
    info = model.load()
    assert (info.backend, info.device, info.dtype, info.attention) == (
        "qwen3_asr", "fake", "bfloat16", "sdpa",
    )  # fmt: skip
    assert info.load_s == 0.25
    assert info.versions == {"qwen-asr": "0.0.6", "cuda": "13.2"}
    first = model.transcribe(clips("x/a", "x/b"), "ja")
    assert [hyp.text for hyp in first] == ["heard x/a", "heard x/b"]
    assert {hyp.batch_s for hyp in first} == {0.5}  # the time the worker measured
    assert {hyp.detected_language for hyp in first} == {None}
    assert (first[0].n_tokens, first[0].truncated) == (None, False)  # the package gives no count
    assert model.vram() == Vram(allocated_mib=4000, reserved_mib=5000)
    model.transcribe(clips("x/c"), "ja")
    assert model.vram() == Vram(allocated_mib=4001, reserved_mib=5001)


def test_text_survives_the_pipe_whatever_script_it_is_in(worker):
    # búho, a kanji phrase (neko ga mado de: "the cat, at the window") and an emoji.
    model = worker("--suffix", " búho 猫が窓で \N{PARTY POPPER}")
    model.load()
    (hyp,) = model.transcribe(clips("x/a"), "ja")
    assert hyp.text == "heard x/a búho 猫が窓で \N{PARTY POPPER}"


def test_a_language_is_forced_by_name_and_an_unknown_one_is_refused_before_sending(worker):
    model = worker()
    model.load()
    # Asked to detect, the stand-in says "Chinese".
    (hyp,) = model.transcribe(clips("x/a"), None)
    assert hyp.detected_language == "zh"  # "Chinese", mapped back to its code
    with pytest.raises(WorkerError, match="no Qwen3-ASR name for the language 'sw'"):
        model.transcribe(clips("x/a"), "sw")
    assert len(model.transcribe(clips("x/a"), "en")) == 1  # the worker is still there


def test_a_detected_language_the_config_has_no_code_for_is_kept_as_the_model_said_it(worker):
    model = worker("--detects", "Chinese,English")
    model.load()
    (hyp,) = model.transcribe(clips("x/a"), None)
    assert hyp.detected_language == "Chinese,English"


# --- A worker that is not what was expected -------------------------------------------------


def test_a_side_environment_with_other_versions_is_refused(worker):
    model = worker("--versions", json.dumps({"qwen-asr": "0.0.7"}))
    with pytest.raises(WorkerError, match=r"holds \{'qwen-asr': '0.0.7'\}.*expects"):
        model.load()
    assert model._process is None  # and the worker was stopped


def test_a_missing_side_environment_says_how_to_create_it():
    model = Qwen3Asr("qwen3-asr-x", ["/nowhere/.venv/bin/python"], expect={}, language_names=NAMES)
    with pytest.raises(WorkerError, match="uv sync --project envs/qwen-asr --locked"):
        model.load()


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--noise"], "wrote something that is not the protocol: 'SoX could not be found"),
        (["--no-ready"], "first message was not a ready line"),
    ],
)
def test_anything_but_a_ready_line_first_is_refused(worker, flags, message):
    with pytest.raises(WorkerError, match=message):
        worker(*flags).load()


# --- A worker that fails mid-run -----------------------------------------------------------


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--die-at", "1"], "the worker exited with code 7 while decoding batch 1"),
        (["--fail-at", "1"], "the worker failed while decoding batch 1: RuntimeError: CUDA out"),
        (["--swap-at", "1"], "batch 1 came back with other recordings than it was sent"),
    ],
)
def test_a_worker_that_fails_mid_run_stops_the_run_with_the_reason(worker, flags, message):
    model = worker(*flags)
    model.load()
    assert len(model.transcribe(clips("x/a"), "ja")) == 1  # batch 0 is fine
    with pytest.raises(WorkerError, match=message):
        model.transcribe(clips("x/b"), "ja")
    with pytest.raises(WorkerError, match="the worker is not running"):
        model.transcribe(clips("x/c"), "ja")


def test_a_worker_that_hangs_is_killed_after_the_timeout(worker):
    model = worker("--hang-at", "0", batch_timeout_s=0.5)
    model.load()
    with pytest.raises(WorkerError, match=r"no answer from the worker after 0\.5 s"):
        model.transcribe(clips("x/a"), "ja")
    assert model._process is None


def test_a_worker_that_closes_its_channel_but_lives_is_not_waited_on_for_ever(worker):
    model = worker("--linger-at", "0", exit_timeout_s=0.5)
    model.load()
    process = model._process
    with pytest.raises(WorkerError, match="the worker exited with code -9 while decoding batch 0"):
        model.transcribe(clips("x/a"), "ja")
    assert process.poll() == -9  # killed, not left holding the GPU


def test_a_worker_hung_in_a_batch_dies_with_its_parent(tmp_path):
    # The worker exits when its input closes, but only once it reads it. Hung inside a
    # batch, it would outlive a killed parent and keep the GPU. The kernel is asked to kill it.
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import sys, threading, time\n"
        "from pathlib import Path\n"
        "from asr_eval.models.base import Audio\n"
        "from asr_eval.models.qwen3_asr import Qwen3Asr\n"
        f"model = Qwen3Asr('q', [sys.executable, {str(FAKE)!r}, '--hang-at', '0'],\n"
        "                 expect={'qwen-asr': '0.0.6'}, language_names={'ja': 'Japanese'})\n"
        "model.load()\n"
        "clip = Audio(id='x/a', path=Path('/audio/a.flac'), n_samples=16000)\n"
        "threading.Thread(target=model.transcribe, args=([clip], 'ja'), daemon=True).start()\n"
        "time.sleep(0.5)\n"
        "print(model._process.pid, flush=True)\n"
        "time.sleep(600)\n"
    )
    process = subprocess.Popen([sys.executable, str(parent)], stdout=subprocess.PIPE, text=True)
    try:
        worker_pid = int(process.stdout.readline())
        os.kill(worker_pid, 0)  # alive, and hung in its batch
        process.kill()
        process.wait(10)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                os.kill(worker_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            os.kill(worker_pid, 9)
            raise AssertionError("the worker outlived its killed parent")
    finally:
        process.kill()


def test_close_ends_the_worker_and_can_be_called_twice():
    model = adapter()
    model.load()
    process = model._process
    model.close()
    assert process.poll() == 0
    model.close()


# --- What the worker inherits ------------------------------------------------------------


def test_the_worker_gets_an_allowlisted_environment_with_no_api_key(monkeypatch):
    for name in ("HF_TOKEN", "MDC_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "SENTINEL")
    model = adapter()
    seen = []
    real = model._receive

    def spy(timeout_s, doing):
        message = real(timeout_s, doing)
        seen.append(message)
        return message

    monkeypatch.setattr(model, "_receive", spy)
    model.load()
    model.close()
    inherited = set(seen[0]["env"])
    assert inherited.isdisjoint({"HF_TOKEN", "MDC_API_KEY", "ANTHROPIC_API_KEY",
                                 "AWS_SECRET_ACCESS_KEY"})  # fmt: skip
    assert {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"} <= inherited
    assert inherited <= {*ENV_ALLOW, "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                         "HF_HUB_DISABLE_TELEMETRY", "GRADIO_ANALYTICS_ENABLED",
                         "TOKENIZERS_PARALLELISM", "LC_CTYPE"}  # fmt: skip


def test_worker_env_keeps_only_the_allowlist_and_forces_offline():
    env = worker_env(
        {"PATH": "/usr/bin", "HOME": "/home/x", "HF_TOKEN": "t", "PYTHONPATH": "/evil"}
    )
    assert env == {
        "PATH": "/usr/bin",
        "HOME": "/home/x",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "GRADIO_ANALYTICS_ENABLED": "False",
        "TOKENIZERS_PARALLELISM": "false",
    }


def test_the_command_runs_the_side_environment_python_isolated_and_never_uv():
    spec = Qwen3AsrModel(
        backend="qwen3_asr", repo_id="Qwen/Qwen3-ASR-0.6B", revision="a" * 40, license="Apache-2.0",
        dtype="bfloat16", batch_size=32,
        files=[{"path": "config.json", "size": 1, "digest": "git-sha1:" + "0" * 40}],
    )  # fmt: skip
    command = worker_command(
        Path("/repo/envs/qwen-asr"), Path("/models/q"), spec,
        DecodingConfig(num_beams=1, max_new_tokens=440),
    )  # fmt: skip
    assert command == [
        "/repo/envs/qwen-asr/.venv/bin/python", "-I", "-u", "/repo/envs/qwen-asr/worker.py",
        "--model-dir", "/models/q", "--dtype", "bfloat16", "--max-new-tokens", "440",
        "--batch-size", "32",
    ]  # fmt: skip


def test_the_repo_config_names_the_side_environment_and_its_versions():
    worker = load_models_config().qwen3_asr.worker
    assert (settings.ENVS_DIR / worker.env / "worker.py").is_file()
    assert (settings.ENVS_DIR / worker.env / "pyproject.toml").is_file()
    assert set(worker.expect) == {"qwen-asr", "transformers", "torch"}
    project = (settings.ENVS_DIR / worker.env / "pyproject.toml").read_text()
    assert f'"qwen-asr=={worker.expect["qwen-asr"]}"' in project
    assert f'"torch=={worker.expect["torch"]}"' in project


# --- The real worker's plumbing (no model) -------------------------------------------------


def load_worker_module():
    spec = importlib.util.spec_from_file_location("qwen_worker", WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_worker_keeps_library_noise_off_the_protocol_channel():
    # sox prints to standard output when it is imported. After open_channel, anything
    # written to standard output, by Python or by C, lands on standard error.
    code = (
        "import importlib.util, os, sys\n"
        f"spec = importlib.util.spec_from_file_location('w', {str(WORKER)!r})\n"
        "w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)\n"
        "channel = w.open_channel()\n"
        "print('SoX could not be found!')\n"
        "os.write(1, b'noise from C\\n')\n"
        "w.send(channel, {'type': 'ready', 'text': 'b\\u00faho'})\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout == '{"type": "ready", "text": "b\\u00faho"}\n'
    assert "SoX could not be found!" in done.stderr
    assert "noise from C" in done.stderr


def test_the_worker_reads_a_clip_exactly_as_the_harness_does(tmp_path):
    path = tmp_path / "a.flac"
    buffer = io.BytesIO()
    tone = (0.2 * np.sin(np.arange(4_000) / 7)).astype(np.float32)
    soundfile.write(buffer, tone, 16_000, format="FLAC", subtype="PCM_16")
    path.write_bytes(buffer.getvalue())
    worker = load_worker_module()
    assert np.array_equal(worker.read_clip(str(path)), read_samples(path))
    stereo = tmp_path / "s.flac"
    soundfile.write(str(stereo), np.zeros((100, 2), dtype=np.float32), 16_000, format="FLAC")
    with pytest.raises(ValueError, match="16000 Hz with 2 channels"):
        worker.read_clip(str(stereo))


def test_the_worker_and_the_adapter_speak_the_same_protocol_version():
    from asr_eval.models import qwen3_asr

    assert load_worker_module().PROTOCOL == qwen3_asr.PROTOCOL


# --- What the harness decides before a worker starts ---------------------------------------


def qwen_spec(tmp_path, **changes):
    data = b'{"x": 1}\n'
    spec = {
        "backend": "qwen3_asr",
        "repo_id": "Qwen/Qwen3-ASR-0.6B",
        "revision": "a" * 40,
        "license": "Apache-2.0",
        "dtype": "bfloat16",
        "batch_size": 32,
        "files": [{"path": "config.json", "size": len(data),
                   "digest": "sha256:" + __import__("hashlib").sha256(data).hexdigest()}],
    }  # fmt: skip
    made = Qwen3AsrModel(**{**spec, **changes})
    folder = tmp_path / made.repo_id / made.revision
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_bytes(data)
    (folder / "config.json.verified").write_text(made.files[0].digest + "\n")
    return made


def test_a_beam_run_of_qwen_is_refused_because_it_would_not_be_one(tmp_path):
    from asr_eval.models import build_model

    config = load_models_config()
    spec = qwen_spec(tmp_path)
    greedy = DecodingConfig(num_beams=1, max_new_tokens=440)
    model = build_model("qwen3-asr-0.6b", spec, config, greedy, texts={}, models_dir=tmp_path)
    assert isinstance(model, Qwen3Asr)
    with pytest.raises(WorkerError, match="it can only decode greedily"):
        build_model("qwen3-asr-0.6b", spec, config, config.variants["beam5"], texts={},
                    models_dir=tmp_path)  # fmt: skip


def test_the_language_names_and_the_side_lock_are_part_of_a_qwen_run_and_of_no_whisper_run():
    from asr_eval.config import ModelsConfig
    from asr_eval.models import backend_config

    config = load_models_config()
    qwen = backend_config(config.model("qwen3-asr-0.6b"), config)
    assert set(qwen) == {"language_names_sha256", "env_lock_sha256"}
    lock = (settings.ENVS_DIR / "qwen-asr" / "uv.lock").read_bytes()
    assert qwen["env_lock_sha256"] == __import__("hashlib").sha256(lock).hexdigest()
    raw = config.model_dump()
    raw["qwen3_asr"]["language_names"]["zh"] = "Cantonese"  # another name is another prompt
    renamed = ModelsConfig.model_validate(raw)
    other = backend_config(renamed.model("qwen3-asr-0.6b"), renamed)
    assert other["language_names_sha256"] != qwen["language_names_sha256"]
    assert other["env_lock_sha256"] == qwen["env_lock_sha256"]
    assert backend_config(config.model("whisper-small"), config) == {}
    assert backend_config(config.model("mock"), config) == {}


# --- The real worker, end to end, with the model and torch stubbed --------------------------

STUB_TORCH = """
bfloat16 = "torch.bfloat16"


class _Cudnn:
    benchmark = True
    deterministic = False


class backends:
    cudnn = _Cudnn


class version:
    cuda = "13.2"


class cuda:
    reset_peak_memory_stats = staticmethod(lambda: None)
    synchronize = staticmethod(lambda: None)
    get_device_name = staticmethod(lambda index: "stub GPU")
    max_memory_allocated = staticmethod(lambda: 3 * 1048576)
    max_memory_reserved = staticmethod(lambda: 5 * 1048576)
"""

STUB_QWEN = """
print("SoX could not be found!")  # what a dependency of the real package prints at import


class _Result:
    def __init__(self, text, language):
        self.text, self.language = text, language


class Qwen3ASRModel:
    @classmethod
    def from_pretrained(cls, path, **options):
        model = cls()
        model.path, model.options = path, options
        return model

    def transcribe(self, audio, language=None):
        said = (
            f"{self.options['max_new_tokens']} tokens, {self.options['dtype']},"
            f" offline {self.options['local_files_only']}, {self.options['device_map']}"
        )
        return [
            _Result(f"{len(samples)} samples at {rate} Hz, {said}", language or "Chinese")
            for samples, rate in audio
        ]
"""

LAUNCH = (
    "import runpy, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "sys.argv = sys.argv[2:]\n"
    "runpy.run_path(sys.argv[0], run_name='__main__')\n"
)


@pytest.fixture
def real_worker(tmp_path):
    """envs/qwen-asr/worker.py itself, run by this environment's Python against stand-ins
    for `torch` and `qwen_asr`. Its `serve` loop, its channel and its audio reading are real."""
    from importlib import metadata

    stubs = tmp_path / "stubs"
    for package, source in (("torch", STUB_TORCH), ("qwen_asr", STUB_QWEN)):
        (stubs / package).mkdir(parents=True)
        (stubs / package / "__init__.py").write_text(source)
    info = stubs / "qwen_asr-0.0.6.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: qwen-asr\nVersion: 0.0.6\n")
    command = [
        sys.executable, "-c", LAUNCH, str(stubs), str(WORKER), "--model-dir", "/models/q",
        "--dtype", "bfloat16", "--max-new-tokens", "440", "--batch-size", "32",
    ]  # fmt: skip
    expect = {
        "qwen-asr": "0.0.6",
        "transformers": metadata.version("transformers"),
        "torch": metadata.version("torch"),
    }
    model = Qwen3Asr("qwen3-asr-x", command, expect=expect, language_names=NAMES)
    yield model
    model.close()


def flac(tmp_path, name, n_samples):
    path = tmp_path / f"{name}.flac"
    soundfile.write(str(path), np.zeros(n_samples, dtype=np.float32), 16_000, format="FLAC")
    return Audio(id=f"x/{name}", path=path, n_samples=n_samples)


def test_the_real_worker_serves_batches_over_its_protected_channel(real_worker, tmp_path):
    info = real_worker.load()  # the stand-in package prints at import; the handshake survives it
    assert (info.backend, info.device, info.dtype) == ("qwen3_asr", "stub GPU", "bfloat16")
    assert info.versions["qwen-asr"] == "0.0.6"
    assert info.versions["cuda"] == "13.2"
    first = real_worker.transcribe([flac(tmp_path, "a", 8_000), flac(tmp_path, "b", 4_000)], "ja")
    # The clips reached the model as samples at 16 kHz, with the settings of the command line.
    said = "440 tokens, torch.bfloat16, offline True, cuda:0"
    assert [hyp.text for hyp in first] == [
        f"8000 samples at 16000 Hz, {said}",
        f"4000 samples at 16000 Hz, {said}",
    ]
    assert {hyp.detected_language for hyp in first} == {None}
    assert first[0].batch_s >= 0
    assert real_worker.vram() == Vram(allocated_mib=3, reserved_mib=5)
    (detected,) = real_worker.transcribe([flac(tmp_path, "c", 1_600)], None)
    assert detected.detected_language == "zh"  # "Chinese" from the model, as its code


def test_the_real_worker_reports_what_went_wrong_and_exits(real_worker, tmp_path):
    real_worker.load()
    gone = Audio(id="x/gone", path=tmp_path / "gone.flac", n_samples=16_000)
    with pytest.raises(WorkerError, match="the worker failed while decoding batch 0"):
        real_worker.transcribe([gone], "ja")
    assert real_worker._process is None
