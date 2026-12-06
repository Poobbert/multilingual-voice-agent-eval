"""`asr-eval data requests`: the tool-call requests of each market, with their dev subset.

It reads MASSIVE-Agents (text and gold calls, no audio) and writes:

- `data/requests/<market>.jsonl` (gitignored): every request with its text, gold call
  and split, plus `functions.json`, the function definitions every market shares;
- `manifests/requests/<market>.tsv` (committed): request ID, function and split only;
- the "requests" section of the build report, which `data summary` turns into a table.

The markets do not share one request set: each keeps its own subset of MASSIVE's test
requests. So the report also says how many requests every market has in common, and how
many of a market's requests exist in the control market too. A market is compared with
the control on those requests only, never by raw success over different request sets
(docs/METRICS.md).
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from asr_eval.config import SlicesConfig
from asr_eval.data.build import load_report, report_path
from asr_eval.data.manifest import Split, dump_json, sha256_text, write_text_atomic
from asr_eval.data.massive_agents import (
    SOURCE,
    MassiveAgents,
    MassiveAgentsFormatError,
    Request,
    function_by_id,
    shared_ids,
    shared_text,
)

CONTROL = "en-US"  # English is the control market
ID_LIST_HEADER = ("id", "function", "split")


def request_report(
    by_market: Mapping[str, Sequence[Request]],
    functions: Sequence[Mapping[str, object]],
    splits: Mapping[str, Mapping[str, Split]],
) -> dict[str, object]:
    """Counts per market and across markets (pure)."""
    ids = {market: {r.massive_id for r in requests} for market, requests in by_market.items()}
    control = ids.get(CONTROL, set())
    pairs = [
        (str(function["name"]), argument)
        for function in functions
        for argument in function.get("parameters", {}).get("properties", {})  # type: ignore[union-attr]
    ]
    markets = {}
    for market, requests in by_market.items():
        in_dev = sum(1 for r in requests if splits[market][r.massive_id] == "dev")
        markets[market] = {
            "requests": len(requests),
            "dev": in_dev,
            "test": len(requests) - in_dev,
            "functions": len({r.function for r in requests}),
            "also_in_control": len(ids[market] & control),
            "test_also_in_control": sum(
                1
                for r in requests
                if splits[market][r.massive_id] == "test" and r.massive_id in control
            ),
        }
    return {
        "control": CONTROL,
        "functions": len(functions),
        "function_arguments": len(pairs),
        "argument_names": len({argument for _, argument in pairs}),
        "distinct_requests": len(set().union(*ids.values())) if ids else 0,
        "in_every_market": len(shared_ids(by_market)),
        "markets": markets,
        "market_order": list(by_market),
    }


def format_request_list(requests: Sequence[Request], split_of: Mapping[str, Split]) -> str:
    """The committed TSV: request ID, gold function and split, sorted by MASSIVE ID."""
    rows = ["\t".join(ID_LIST_HEADER)]
    for request in sorted(requests, key=lambda r: int(r.massive_id)):
        rows.append(f"{request.id}\t{request.function}\t{split_of[request.massive_id]}")
    return "\n".join(rows) + "\n"


def full_request_lines(requests: Sequence[Request], split_of: Mapping[str, Split]) -> str:
    """The local file a tool-call run reads: one JSON object per request."""
    lines = []
    for request in sorted(requests, key=lambda r: int(r.massive_id)):
        lines.append(
            json.dumps(
                {
                    "id": request.id,
                    "market": request.market,
                    "massive_id": request.massive_id,
                    "split": split_of[request.massive_id],
                    "text": request.text,
                    "function": request.function,
                    "arguments": {name: list(values) for name, values in request.arguments.items()},
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(lines) + "\n"


def request_list_path(manifests_dir: Path, market: str) -> Path:
    return manifests_dir / "requests" / f"{market}.tsv"


def write_requests(
    reader: MassiveAgents, config: SlicesConfig, *, data_dir: Path, manifests_dir: Path
) -> dict[str, object]:
    """Write the request files and the report section; return the section."""
    report = load_report(manifests_dir)
    if not report:
        raise FileNotFoundError("no build report yet: run asr-eval data build first")
    by_market, functions = reader.requests(), reader.functions()
    function_by_id(by_market)  # one gold function per request, across every market
    splits = {market: reader.split_of(market) for market in by_market}
    overlap = {market: shared_text(by_market[market], splits[market]) for market in by_market}
    leaking = {
        m: n for m, n in overlap.items() if n and m in config.sources.massive_agents.dev_markets
    }
    if leaking:
        raise MassiveAgentsFormatError(
            f"test requests share their text with dev requests: {leaking}; the dev draw"
            " should have kept them together"
        )
    section = request_report(by_market, functions, splits)
    section["test_requests_with_dev_text"] = overlap
    section["dev_one_in"] = config.sources.massive_agents.dev_one_in
    section["dev_ids"] = len(reader.dev_ids())
    hashes = {}
    for market, requests in by_market.items():
        text = format_request_list(requests, splits[market])
        write_text_atomic(request_list_path(manifests_dir, market), text)
        hashes[market] = sha256_text(text)
        write_text_atomic(
            data_dir / "requests" / f"{market}.jsonl",
            full_request_lines(requests, splits[market]),
        )
    section["sha256"] = hashes
    write_text_atomic(data_dir / "requests" / "functions.json", dump_json(functions))
    source = config.sources.massive_agents
    sources = dict(report.get("sources", {}))  # type: ignore[arg-type]
    sources[SOURCE] = {
        "checks": [
            "input.jsonl and golden.jsonl agree row by row; MASSIVE IDs are unique in each market",
            "every gold call names one defined function, and every market has the same"
            " function definitions",
            "a request has the same gold function in every market, and is dev in every market"
            " or in none",
            "no test request has the text of a dev request in any market the dev subset was"
            " drawn from"
            + (
                "; in markets added later: "
                + ", ".join(f"{m} {n}" for m, n in overlap.items() if n)
                if any(overlap.values())
                else ""
            ),
        ],
        "notes": ["requests and gold tool calls only, no audio"],
        "provenance": reader.provenance(),
        "license": source.license,
        "citation": source.citation,
    }
    report["sources"] = dict(sorted(sources.items()))
    report["requests"] = section
    write_text_atomic(report_path(manifests_dir), dump_json(report))
    return section


def check_requests(reader: MassiveAgents, *, manifests_dir: Path) -> list[str]:
    """Problems with the committed request lists: each must be what the pinned files and
    the seeded dev draw give, and must match the hash in the build report."""
    section = load_report(manifests_dir).get("requests")
    if not section:
        return ["no request lists in the build report; run asr-eval data requests"]
    hashes: Mapping[str, str] = section.get("sha256", {})  # type: ignore[union-attr]
    problems = []
    for market, requests in reader.requests().items():
        text = format_request_list(requests, reader.split_of(market))
        path = request_list_path(manifests_dir, market)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            problems.append(f"requests/{market}: {path} doesn't match the pinned files")
        if hashes.get(market) != sha256_text(text):
            problems.append(f"requests/{market}: list hash differs from the build report")
    return problems
