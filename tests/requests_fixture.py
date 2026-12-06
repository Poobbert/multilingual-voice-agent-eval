"""A small MASSIVE-Agents fixture, shared by the tests of every source that joins to it."""

import copy
import hashlib
import json

import yaml

from asr_eval import settings

FOLDER = "requests-full"
FUNCTIONS = [
    {"name": "alarm.set", "description": "Set an alarm", "parameters": {"properties": {}}},
    {"name": "audio.volume_mute", "description": "Mute", "parameters": {"properties": {}}},
    {"name": "iot.hue_lightchange", "description": "Change a light", "parameters": {}},
]


def files_for(rows, functions=FUNCTIONS):
    """(input.jsonl, golden.jsonl) text for rows of (MASSIVE ID, text, gold call)."""
    inputs = [
        {"question": text, "function": functions, "id": massive_id, "language": "Python", "gt": gt}
        for massive_id, text, gt in rows
    ]
    input_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in inputs)
    golden_text = "".join(json.dumps(gt, ensure_ascii=False) + "\n" for _, _, gt in rows)
    return input_text, golden_text


def git_sha1(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def repo_config():
    """The repo's slices.yaml as a dict that tests may change."""
    return copy.deepcopy(yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text()))


def set_requests(raw, by_market, *, functions=None, dev_one_in=5, dev_markets=None):
    """Point `raw`'s MASSIVE-Agents source at fixture requests; return the files' bytes."""
    files = {}
    for market, rows in by_market.items():
        input_text, golden_text = files_for(rows, (functions or {}).get(market, FUNCTIONS))
        files[f"{FOLDER}/{market}/input.jsonl"] = input_text.encode()
        files[f"{FOLDER}/{market}/golden.jsonl"] = golden_text.encode()
    raw["sources"]["massive_agents"].update(
        folder=FOLDER,
        markets=list(by_market),
        dev_one_in=dev_one_in,
        dev_markets=list(dev_markets or by_market),
        files=[
            {"path": path, "size": len(data), "digest": f"git-sha1:{git_sha1(data)}"}
            for path, data in files.items()
        ],
    )
    return files


def write_requests_to(raw_dir, files):
    for path, data in files.items():
        dest = raw_dir / "massive_agents" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def many_requests(count, functions=("alarm.set", "audio.volume_mute", "iot.hue_lightchange")):
    """`count` requests with IDs 1..count, cycling through the functions."""
    return [
        (str(n), f"request {n}", {functions[n % len(functions)]: {}}) for n in range(1, count + 1)
    ]
