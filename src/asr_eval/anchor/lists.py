"""Reading lists for the speakers of the anchor set.

- Each speaker gets a first list of `per_part` requests and a reserve list of the same
  size, for speakers who offer to read more.
- First lists never share a request while there are enough requests: every speaker reads
  different sentences. When there are too few for that, lists keep their length and
  overlap instead: the dealing starts over from the top of the order.
- Requests are dealt out function by function, so each list is spread across functions.
- Reserve lists take the requests no first list used. When those run out, a reserve list
  is filled from other speakers' first lists, never from the speaker's own.
- Every choice is seeded (`asr_eval.data.splits.ranked`), so the lists can be rebuilt.

The caller passes only requests that may be read: the market's requests outside the dev
subset.
"""

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from asr_eval.data.massive_agents import Request
from asr_eval.data.splits import ranked
from asr_eval.normalize.ja_reading import romaji


class ListError(ValueError):
    """The lists can't be made as asked."""


@dataclass(frozen=True)
class ListItem:
    n: int  # the number the speaker sees, from 1, running on through the reserve list
    part: int  # 1: the first list; 2: the reserve
    request: Request


def speaker_codes(count: int) -> list[str]:
    if not 1 <= count <= 99:
        raise ListError("between 1 and 99 speakers")
    return [f"S{number:02d}" for number in range(1, count + 1)]


def spread_by_function(requests: Sequence[Request], *, seed: int, namespace: str) -> list[Request]:
    """A seeded order that takes one request from each function in turn.

    Functions with few requests run out early, so the order starts with every function and
    ends with the common ones. Dealing it out in turn spreads functions across speakers.
    """
    by_id = {request.id: request for request in requests}
    if len(by_id) != len(requests):
        raise ListError("the same request was passed twice")
    queues: dict[str, list[str]] = defaultdict(list)
    for request_id in ranked(by_id, seed=seed, namespace=namespace):
        queues[by_id[request_id].function].append(request_id)
    functions = ranked(queues, seed=seed, namespace=f"{namespace}/functions")
    order = []
    while any(queues[function] for function in functions):
        for function in functions:
            if queues[function]:
                order.append(by_id[queues[function].pop(0)])
    return order


def make_lists(
    requests: Sequence[Request], *, speakers: int, per_part: int, seed: int
) -> dict[str, list[ListItem]]:
    """Every speaker's first and reserve list."""
    codes = speaker_codes(speakers)
    needed = speakers * per_part
    if len(requests) < per_part:
        raise ListError(
            f"a list of {per_part} needs {per_part} different requests; there are {len(requests)}"
        )
    order = spread_by_function(requests, seed=seed, namespace="anchor/lists")
    first: dict[str, list[Request]] = {code: [] for code in codes}
    taken: dict[str, set[str]] = {code: set() for code in codes}
    position = 0
    for turn in range(needed):
        code = codes[turn % speakers]
        # With too few requests for unique lists, the order is dealt again from the top; a
        # speaker never gets a sentence twice.
        while order[position % len(order)].id in taken[code]:
            position += 1
        request = order[position % len(order)]
        first[code].append(request)
        taken[code].add(request.id)
        position += 1
    reserve: dict[str, list[Request]] = {code: [] for code in codes}
    for position, request in enumerate(order[needed:]):
        code = codes[position % speakers]
        if len(reserve[code]) < per_part:
            reserve[code].append(request)
    for code in codes:
        if len(reserve[code]) == per_part:
            continue
        own = {request.id for request in first[code]} | {request.id for request in reserve[code]}
        others = {
            request.id: request for other in codes if other != code for request in first[other]
        }
        pool = spread_by_function(
            list(others.values()), seed=seed, namespace=f"anchor/reserve/{code}"
        )
        for request in pool:
            if len(reserve[code]) == per_part:
                break
            if request.id not in own:
                reserve[code].append(request)
                own.add(request.id)
    lists = {}
    for code in codes:
        items = [ListItem(n, 1, request) for n, request in enumerate(first[code], start=1)]
        items += [
            ListItem(n, 2, request) for n, request in enumerate(reserve[code], start=per_part + 1)
        ]
        lists[code] = items
    return lists


def recorder_json(speaker: str, items: Sequence[ListItem]) -> str:
    """The list as `recording/recorder.py` reads it."""
    payload = {
        "speaker": speaker,
        "items": [
            {
                "n": item.n,
                "id": item.request.massive_id,
                "text": item.request.text,
                "part": item.part,
            }
            for item in items
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=1) + "\n"


def speaker_text(items: Sequence[ListItem], part: int) -> str:
    """The numbered list a speaker reads from when recording a Voice Memo: Japanese only."""
    return "".join(f"{item.n}. {item.request.text}\n" for item in items if item.part == part)


def review_tsv(items: Sequence[ListItem]) -> str:
    """The list for the operator: each sentence with a machine-made romaji reading."""
    rows = ["n\tpart\tid\tfunction\ttext\tromaji (machine-made)"]
    for item in items:
        request = item.request
        rows.append(
            f"{item.n}\t{item.part}\t{request.massive_id}\t{request.function}\t{request.text}"
            f"\t{romaji(request.text)}"
        )
    return "\n".join(rows) + "\n"


def committed_tsv(lists: Mapping[str, Sequence[ListItem]]) -> str:
    """Speaker codes and request IDs only: what goes into git."""
    rows = ["speaker\tn\tpart\trequest_id"]
    for speaker in sorted(lists):
        rows += [f"{speaker}\t{item.n}\t{item.part}\t{item.request.id}" for item in lists[speaker]]
    return "\n".join(rows) + "\n"
