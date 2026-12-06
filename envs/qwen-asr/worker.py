"""The Qwen3-ASR worker. It runs in envs/qwen-asr/.venv and is driven over a pipe by
`asr_eval.models.qwen3_asr`. It imports nothing from asr_eval.

Protocol: JSON lines. The worker writes to its original standard output and reads its
standard input.

    worker: {"type": "ready", "protocol": 1, "versions": {...}, "device": ..., "dtype": ...,
             "attention": ..., "load_s": ...}
    parent: {"type": "batch", "seq": 0, "language": "Japanese" | null,
             "items": [{"id": ..., "path": ...}, ...]}
    worker: {"type": "result", "seq": 0, "decode_s": ..., "vram": {...},
             "items": [{"id": ..., "text": ..., "language": ...}, ...]}
    parent: {"type": "close"}

Anything that goes wrong is one {"type": "error", "message": ...} line and a non-zero exit.
The end of standard input means the parent is gone: the worker exits and frees the GPU.

The libraries here print to standard output as they please (sox says so at import). So the
first thing the worker does is keep the real standard output for the protocol and point
file descriptor 1 at standard error.
"""

import argparse
import json
import os
import sys
import time
from importlib import metadata
from typing import IO, Any

PROTOCOL = 1
SAMPLE_RATE = 16_000
MIB = 1024 * 1024
PACKAGES = ("qwen-asr", "transformers", "torch")


def open_channel() -> IO[str]:
    """Keep the real standard output for the protocol; send every other write to stderr."""
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    sys.stdout.flush()
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return channel


def send(channel: IO[str], message: dict[str, Any]) -> None:
    channel.write(json.dumps(message, ensure_ascii=True) + "\n")
    channel.flush()


def read_clip(path: str) -> Any:  # noqa: ANN401
    """A cached clip as float32 mono at 16 kHz, as `asr_eval.data.audio.read_samples` reads it."""
    import soundfile

    samples, sample_rate = soundfile.read(path, dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE or samples.shape[1] != 1:
        raise ValueError(f"{path}: {sample_rate} Hz with {samples.shape[1]} channels")
    return samples[:, 0]


def versions() -> dict[str, str]:
    return {name: metadata.version(name) for name in PACKAGES}


def serve(channel: IO[str], args: argparse.Namespace) -> None:
    started = time.monotonic()
    import torch
    from qwen_asr import Qwen3ASRModel

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    model = Qwen3ASRModel.from_pretrained(
        args.model_dir,
        dtype=getattr(torch, args.dtype),
        device_map="cuda:0",
        max_inference_batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        local_files_only=True,
    )
    torch.cuda.synchronize()
    inner = getattr(model, "model", None)
    send(
        channel,
        {
            "type": "ready",
            "protocol": PROTOCOL,
            "versions": versions(),
            "device": torch.cuda.get_device_name(0),
            "dtype": str(getattr(inner, "dtype", args.dtype)).removeprefix("torch."),
            "attention": str(getattr(getattr(inner, "config", None), "_attn_implementation", None)),
            "cuda": str(torch.version.cuda),
            "load_s": time.monotonic() - started,
        },
    )
    for line in sys.stdin:
        message = json.loads(line)
        if message["type"] == "close":
            return
        clips = [(read_clip(item["path"]), SAMPLE_RATE) for item in message["items"]]
        torch.cuda.synchronize()
        began = time.monotonic()
        results = model.transcribe(audio=clips, language=message["language"])
        torch.cuda.synchronize()
        decode_s = time.monotonic() - began
        if len(results) != len(clips):
            raise RuntimeError(f"{len(results)} results for {len(clips)} clips")
        send(
            channel,
            {
                "type": "result",
                "seq": message["seq"],
                "decode_s": decode_s,
                "vram": {
                    "allocated_mib": torch.cuda.max_memory_allocated() // MIB,
                    "reserved_mib": torch.cuda.max_memory_reserved() // MIB,
                },
                "items": [
                    {"id": item["id"], "text": result.text, "language": result.language}
                    for item, result in zip(message["items"], results, strict=True)
                ],
            },
        )


def main() -> int:
    channel = open_channel()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    args = parser.parse_args()
    try:
        serve(channel, args)
    except Exception as exc:
        send(channel, {"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
