"""Qwen3-ASR through the official `qwen-asr` package, in its own environment.

`qwen-asr` pins a transformers version the main environment can't share, so the model lives
in a worker process (envs/qwen-asr/worker.py) that this adapter starts and talks to over a
pipe: recordings' paths go in, texts come out. The worker gets a short allowlisted
environment with no API key in it, and runs offline.

What differs from Whisper, and is recorded rather than hidden:
- the package exposes no decoding options. It decodes greedily, and its output passes
  through its own repetition fix, which can't be turned off;
- it reports no token counts, so a hypothesis cut at the token limit can't be flagged;
- a language is forced by name, and a detected one comes back as a name.
"""

import ctypes
import hashlib
import json
import os
import queue
import signal
import subprocess
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from asr_eval.config import DecodingConfig, Qwen3AsrModel
from asr_eval.models.base import Audio, Hypothesis, LoadInfo, Vram
from asr_eval.runs import RunError

PROTOCOL = 1
# What the worker may inherit. Everything else stays behind, API keys first of all.
ENV_ALLOW = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES")
ENV_SET = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "GRADIO_ANALYTICS_ENABLED": "False",
    "TOKENIZERS_PARALLELISM": "false",
}
_END = object()
_PR_SET_PDEATHSIG = 1
try:  # loaded here, in the parent: the hook below runs between fork and exec
    _LIBC: ctypes.CDLL | None = ctypes.CDLL("libc.so.6", use_errno=True)
except OSError:  # not Linux: the worker still exits when its input closes
    _LIBC = None


def _die_with_parent() -> None:
    """In the worker, before it starts: have the kernel kill it when this process dies.

    The worker also exits when its input closes, but only once it reads it. One that hangs
    inside a batch after its parent was killed would otherwise hold the GPU for good.
    """
    if _LIBC is not None:
        _LIBC.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


class WorkerError(RunError):
    """The worker died, hung, or said something the protocol doesn't allow."""


def worker_env(environ: Mapping[str, str]) -> dict[str, str]:
    return {**{name: environ[name] for name in ENV_ALLOW if name in environ}, **ENV_SET}


def worker_command(
    env_dir: Path, folder: Path, spec: Qwen3AsrModel, decoding: DecodingConfig
) -> list[str]:
    """The side environment's own Python, isolated (-I) and unbuffered (-u), on worker.py.

    Not `uv run`: that would sync the environment at every start, under a job that may be
    running from it.
    """
    return [
        str(env_dir / ".venv" / "bin" / "python"),
        "-I",
        "-u",
        str(env_dir / "worker.py"),
        "--model-dir",
        str(folder),
        "--dtype",
        spec.dtype,
        "--max-new-tokens",
        str(decoding.max_new_tokens),
        "--batch-size",
        str(spec.batch_size),
    ]


class Qwen3Asr:
    max_audio_s: float | None = None  # the package splits long audio itself

    def __init__(
        self,
        name: str,
        command: Sequence[str],
        *,
        expect: Mapping[str, str],
        language_names: Mapping[str, str],
        lock_file: Path | None = None,
        load_timeout_s: float = 900.0,
        batch_timeout_s: float = 900.0,
        exit_timeout_s: float = 10.0,
    ) -> None:
        self.name = name
        self.command = list(command)
        self.expect = dict(expect)
        self.language_names = dict(language_names)
        self.codes = {language: code for code, language in language_names.items()}
        self.lock_file = lock_file
        self.load_timeout_s = load_timeout_s
        self.batch_timeout_s = batch_timeout_s
        self.exit_timeout_s = exit_timeout_s
        self._process: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[Any] = queue.Queue()
        self._seq = 0
        self._vram: Vram | None = None

    # --- The pipe -----------------------------------------------------------------------

    def _pump(self, stream: IO[str]) -> None:
        for line in stream:
            self._lines.put(line)
        self._lines.put(_END)

    def _receive(self, timeout_s: float, doing: str) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=timeout_s)
        except queue.Empty:
            self._kill()
            raise WorkerError(
                f"{self.name}: no answer from the worker after {timeout_s:g} s while {doing}"
            ) from None
        if line is _END:
            # Its channel is closed. Give it a moment to exit, then make it.
            code = None
            if self._process is not None:
                try:
                    code = self._process.wait(timeout=self.exit_timeout_s)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    code = self._process.wait()
            self._process = None
            raise WorkerError(
                f"{self.name}: the worker exited with code {code} while {doing};"
                " its own messages are above"
            )
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            self._kill()
            raise WorkerError(
                f"{self.name}: the worker wrote something that is not the protocol: {line[:200]!r}"
            ) from None
        if message.get("type") == "error":
            self._kill()
            raise WorkerError(
                f"{self.name}: the worker failed while {doing}: {message.get('message')}"
            )
        return message

    def _kill(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            self._process = None

    # --- The model interface --------------------------------------------------------------

    def load(self) -> LoadInfo:
        if not Path(self.command[0]).exists():
            raise WorkerError(
                f"{self.name}: no interpreter at {self.command[0]}. Create the side environment"
                " with `uv sync --project envs/qwen-asr --locked`"
            )
        self._process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=worker_env(os.environ),
            text=True,
            encoding="utf-8",
            preexec_fn=_die_with_parent,
        )
        assert self._process.stdout is not None
        threading.Thread(target=self._pump, args=(self._process.stdout,), daemon=True).start()
        ready = self._receive(self.load_timeout_s, "loading the model")
        if ready.get("type") != "ready" or ready.get("protocol") != PROTOCOL:
            self._kill()
            raise WorkerError(
                f"{self.name}: the worker's first message was not a ready line for"
                f" protocol {PROTOCOL}"
            )
        versions = dict(ready.get("versions", {}))
        if versions != self.expect:
            self._kill()
            raise WorkerError(
                f"{self.name}: the side environment holds {versions}, and configs/models.yaml"
                f" expects {self.expect}. Sync it (`uv sync --project envs/qwen-asr --locked`)"
                " or update the config: a changed environment is another system."
            )
        if self.lock_file is not None and self.lock_file.is_file():
            versions["env_lock_sha256"] = hashlib.sha256(self.lock_file.read_bytes()).hexdigest()
        if ready.get("cuda"):
            versions["cuda"] = str(ready["cuda"])
        return LoadInfo(
            backend="qwen3_asr",
            device=str(ready.get("device")),
            dtype=ready.get("dtype"),
            attention=ready.get("attention"),
            load_s=float(ready.get("load_s", 0.0)),
            versions=versions,
        )

    def transcribe(self, batch: Sequence[Audio], language: str | None) -> list[Hypothesis]:
        if self._process is None or self._process.stdin is None:
            raise WorkerError(f"{self.name}: the worker is not running")
        if language is not None and language not in self.language_names:
            raise WorkerError(
                f"{self.name}: no Qwen3-ASR name for the language {language!r} in"
                " configs/models.yaml (qwen3_asr.language_names)"
            )
        seq, self._seq = self._seq, self._seq + 1
        request = {
            "type": "batch",
            "seq": seq,
            "language": None if language is None else self.language_names[language],
            "items": [{"id": audio.id, "path": str(audio.path)} for audio in batch],
        }
        try:
            self._process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
            self._process.stdin.flush()
        except (BrokenPipeError, OSError):
            pass  # the worker is gone: the read below says how
        answer = self._receive(self.batch_timeout_s, f"decoding batch {seq}")
        items = answer.get("items", [])
        if answer.get("type") != "result" or answer.get("seq") != seq:
            self._kill()
            raise WorkerError(
                f"{self.name}: expected the result of batch {seq}, got"
                f" {answer.get('type')} {answer.get('seq')}"
            )
        if [item.get("id") for item in items] != [audio.id for audio in batch]:
            self._kill()
            raise WorkerError(
                f"{self.name}: batch {seq} came back with other recordings than it was sent"
            )
        if answer.get("vram"):
            self._vram = Vram(**answer["vram"])
        return [
            Hypothesis(
                text=str(item["text"]),
                # A name the config knows becomes its code. Anything else, such as
                # "Chinese,English" for a code-switched clip, is kept as the model said it.
                detected_language=(
                    None
                    if language is not None
                    else self.codes.get(str(item["language"]), str(item["language"]))
                ),
                batch_s=float(answer["decode_s"]),
            )
            for item in items
        ]

    def vram(self) -> Vram | None:
        return self._vram

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.write('{"type": "close"}\n')
                process.stdin.close()
            process.wait(timeout=30)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()
