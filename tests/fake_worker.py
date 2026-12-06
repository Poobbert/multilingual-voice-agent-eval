"""A stand-in for envs/qwen-asr/worker.py that speaks its protocol and loads nothing.

It "hears" each recording as `heard <id>` plus whatever --suffix says, and can be told to
misbehave. Its ready line also lists the names of its environment variables, so a test can
see what a worker inherits.
"""

import argparse
import json
import os
import sys
import time


def send(message):
    sys.stdout.write(json.dumps(message, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--versions", default='{"qwen-asr": "0.0.6"}')
    parser.add_argument("--suffix", default="")
    parser.add_argument("--detects", default="Chinese")
    parser.add_argument("--die-at", type=int, default=None)  # exit before answering this batch
    parser.add_argument("--hang-at", type=int, default=None)  # never answer this batch
    parser.add_argument("--fail-at", type=int, default=None)  # answer this batch with an error
    parser.add_argument("--swap-at", type=int, default=None)  # answer with another recording
    parser.add_argument("--linger-at", type=int, default=None)  # close the channel, stay alive
    parser.add_argument("--noise", action="store_true")  # write a stray line before ready
    parser.add_argument("--no-ready", action="store_true")
    args = parser.parse_args()
    if args.noise:
        print("SoX could not be found!")
    if args.no_ready:
        send({"type": "result", "seq": 0, "items": []})
    send(
        {
            "type": "ready",
            "protocol": 1,
            "versions": json.loads(args.versions),
            "device": "fake",
            "dtype": "bfloat16",
            "attention": "sdpa",
            "cuda": "13.2",
            "load_s": 0.25,
            "env": sorted(os.environ),
        }
    )
    for line in sys.stdin:
        message = json.loads(line)
        if message["type"] == "close":
            return 0
        seq = message["seq"]
        if seq == args.die_at:
            return 7
        if seq == args.hang_at:
            time.sleep(600)
        if seq == args.linger_at:
            sys.stdout.close()
            os.close(1)
            time.sleep(600)
        if seq == args.fail_at:
            send({"type": "error", "message": "RuntimeError: CUDA out of memory"})
            return 1
        items = [
            {
                "id": "other/recording" if seq == args.swap_at else item["id"],
                "text": f"heard {item['id']}{args.suffix}",
                "language": message["language"] or args.detects,
            }
            for item in message["items"]
        ]
        send(
            {
                "type": "result",
                "seq": seq,
                "decode_s": 0.5,
                "vram": {"allocated_mib": 4000 + seq, "reserved_mib": 5000 + seq},
                "items": items,
            }
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
