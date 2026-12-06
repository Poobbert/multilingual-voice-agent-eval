"""MASSIVE-Agents (`AmazonScience/massive-agents`): assistant requests with gold tool calls.

- **Files:** per market, `<folder>/<market>/input.jsonl` and `golden.jsonl`, in the same
  row order. The Hugging Face viewer can't cast them, so they are read as raw JSON lines.
- **input.jsonl rows:** `question` (the request text), `function` (the function
  definitions, repeated in every row), `id` (the MASSIVE utterance ID, as a string),
  `language`, `test_category` and `gt` (the gold call).
- **A gold call** is `{function: {argument: [acceptable values]}}`, with one function per
  request. An empty string among the values means the argument may be left out.
- **golden.jsonl** row i is the `gt` of input row i. Both are read and compared.
- **Markets differ.** Each market keeps its own subset of MASSIVE's requests, so the same
  MASSIVE ID is the same request in every market that has it, but no two markets hold
  the same set. `shared_ids` gives the IDs every market has.
- **Dev and test.** The source has no dev split, so one is drawn: one in
  `dev_one_in` of the distinct MASSIVE IDs of `dev_markets`, spread across functions. An
  ID is dev in every market or in none, since it is the same request everywhere: tuning
  on it in one language and reporting it in another would leak. Some requests have the
  same text under different IDs; those IDs are kept together, all dev or all test, so
  that no test request has the text of a dev request.

This source has text and gold calls only, no audio: `data build` never sees it.
"""

import json
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from asr_eval.config import RemoteFile, SlicesConfig
from asr_eval.data.download import Http, Log, Mirrors, download, hf_url
from asr_eval.data.manifest import Split
from asr_eval.data.splits import ranked, seeded_allocation

SOURCE = "massive_agents"
OMITTABLE = ""  # among an argument's acceptable values: the argument may be left out


class MassiveAgentsFormatError(ValueError):
    """MASSIVE-Agents' data doesn't have the structure this reader relies on."""


@dataclass(frozen=True)
class Request:
    """One assistant request and its gold tool call."""

    id: str  # "massive-agents/<market>/<MASSIVE ID>", unique across the project
    market: str  # a MASSIVE locale, e.g. "ja-JP"
    massive_id: str  # the same request has the same ID in every market
    text: str
    function: str  # the gold function's name
    arguments: Mapping[str, tuple[str, ...]]  # argument -> acceptable values

    @property
    def required(self) -> dict[str, tuple[str, ...]]:
        """The arguments a correct call must give: the ones that may not be left out."""
        return {name: values for name, values in self.arguments.items() if OMITTABLE not in values}


def request_id(market: str, massive_id: str) -> str:
    return f"massive-agents/{market}/{massive_id}"


def _gold(gold: object, where: str) -> tuple[str, dict[str, tuple[str, ...]]]:
    if not isinstance(gold, dict) or len(gold) != 1:
        raise MassiveAgentsFormatError(f"{where}: a gold call names exactly one function")
    ((function, arguments),) = gold.items()
    if not isinstance(arguments, dict):
        raise MassiveAgentsFormatError(f"{where}: the gold arguments aren't an object")
    parsed = {}
    for name, values in arguments.items():
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise MassiveAgentsFormatError(f"{where}: argument {name!r} isn't a list of strings")
        if not values:
            raise MassiveAgentsFormatError(f"{where}: argument {name!r} accepts no value")
        parsed[name] = tuple(values)
    return function, parsed


def parse_requests(
    input_text: str, golden_text: str, market: str
) -> tuple[list[Request], list[dict[str, object]]]:
    """A market's requests and its function definitions, with every structural check.

    Raises `MassiveAgentsFormatError` when the two files disagree, an ID repeats, a
    request is empty, or the function definitions change between rows.
    """
    rows = [line for line in input_text.splitlines() if line.strip()]
    golden = [line for line in golden_text.splitlines() if line.strip()]
    if len(rows) != len(golden):
        raise MassiveAgentsFormatError(
            f"{market}: input.jsonl has {len(rows)} rows and golden.jsonl has {len(golden)}"
        )
    requests = []
    functions: list[dict[str, object]] | None = None
    functions_key = ""
    for number, (line, gold_line) in enumerate(zip(rows, golden, strict=True), start=1):
        where = f"{market} row {number}"
        row = json.loads(line)
        if row["gt"] != json.loads(gold_line):
            raise MassiveAgentsFormatError(f"{where}: golden.jsonl differs from the row's gt")
        key = json.dumps(row["function"], sort_keys=True)
        if functions is None:
            functions, functions_key = row["function"], key
        elif key != functions_key:
            raise MassiveAgentsFormatError(f"{where}: the function definitions changed")
        text = row["question"]
        if not isinstance(text, str) or not text.strip():
            raise MassiveAgentsFormatError(f"{where}: empty request text")
        function, arguments = _gold(row["gt"], where)
        massive_id = str(row["id"])
        requests.append(
            Request(
                id=request_id(market, massive_id),
                market=market,
                massive_id=massive_id,
                text=text,
                function=function,
                arguments=arguments,
            )
        )
    dupes = [i for i, n in Counter(r.massive_id for r in requests).items() if n > 1]
    if dupes:
        raise MassiveAgentsFormatError(f"{market}: repeated MASSIVE IDs, e.g. {sorted(dupes)[:3]}")
    names = {str(f["name"]) for f in functions or []}
    unknown = sorted({r.function for r in requests} - names)
    if unknown:
        raise MassiveAgentsFormatError(f"{market}: gold calls use undefined functions {unknown}")
    return requests, functions or []


def shared_ids(by_market: Mapping[str, Sequence[Request]]) -> set[str]:
    """The MASSIVE IDs every market has: the requests on which markets can be compared."""
    id_sets = [{request.massive_id for request in requests} for requests in by_market.values()]
    return set.intersection(*id_sets) if id_sets else set()


def function_by_id(by_market: Mapping[str, Sequence[Request]]) -> dict[str, str]:
    """Each distinct MASSIVE ID's gold function, which must be the same in every market."""
    functions: dict[str, str] = {}
    for market, requests in by_market.items():
        for request in requests:
            known = functions.setdefault(request.massive_id, request.function)
            if known != request.function:
                raise MassiveAgentsFormatError(
                    f"request {request.massive_id} calls {request.function} in {market} and"
                    f" {known} in another market"
                )
    return functions


def text_key(text: str) -> str:
    """A request's text with what doesn't change the request folded away: Unicode form, case,
    punctuation and symbols, and spacing. Two requests with one key are the same sentence.

    This key belongs to the dev draw and must not change once the draw is in use: a
    different key would move requests between dev and test.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    kept = "".join(" " if unicodedata.category(ch)[0] in "PSZ" else ch for ch in folded)
    return " ".join(kept.split())


def text_units(by_market: Mapping[str, Sequence[Request]]) -> list[tuple[str, ...]]:
    """MASSIVE IDs grouped so that IDs with the same text in any market are together.

    Each unit is sorted by ID, and the units are sorted by their first ID. Most units are
    one ID; a unit of several is one sentence that MASSIVE holds more than once.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for requests in by_market.values():
        same_text: dict[str, list[str]] = defaultdict(list)
        for request in requests:
            find(request.massive_id)
            same_text[text_key(request.text)].append(request.massive_id)
        for ids in same_text.values():
            for other in ids[1:]:
                parent[find(other)] = find(ids[0])
    groups: dict[str, list[str]] = defaultdict(list)
    for massive_id in parent:
        groups[find(massive_id)].append(massive_id)
    units = [tuple(sorted(ids, key=int)) for ids in groups.values()]
    return sorted(units, key=lambda unit: int(unit[0]))


def draw_dev_ids(by_market: Mapping[str, Sequence[Request]], *, one_in: int, seed: int) -> set[str]:
    """The dev subset: about one in `one_in` of the distinct MASSIVE IDs, spread across
    functions, with IDs that share a text kept together.

    Every function is given the floor or the ceiling of its share (a seeded systematic
    allocation, so a function with two requests is drawn with its fair chance rather than
    never). Within a function, units of IDs are taken in seeded order while they fit; a
    unit of several IDs that would overshoot is passed over, so a function can end a
    request or two under its share and never over it.
    """
    functions = function_by_id(by_market)
    by_function: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for unit in text_units(by_market):
        by_function[functions[unit[0]]].append(unit)
    weights = {function: sum(map(len, units)) for function, units in by_function.items()}
    seats = seeded_allocation(
        round(Fraction(sum(weights.values()), one_in)), weights, seed=seed, namespace="requests/dev"
    )
    dev: set[str] = set()
    for function, units in by_function.items():
        by_first = {unit[0]: unit for unit in units}
        left = seats[function]
        for first in ranked(by_first, seed=seed, namespace=f"requests/dev/{function}"):
            if len(by_first[first]) <= left:
                dev.update(by_first[first])
                left -= len(by_first[first])
    return dev


def shared_text(requests: Sequence[Request], split_of: Mapping[str, Split]) -> int:
    """How many test requests have the text of a dev request: the leak the draw prevents."""
    dev_keys = {text_key(r.text) for r in requests if split_of[r.massive_id] == "dev"}
    return sum(
        1 for r in requests if split_of[r.massive_id] == "test" and text_key(r.text) in dev_keys
    )


class MassiveAgents:
    """Downloads and reads the configured markets."""

    source = SOURCE

    def __init__(self, config: SlicesConfig, raw_dir: Path, log: Log) -> None:
        self.config = config
        self.raw_dir = raw_dir
        self.log = log
        self._loaded: tuple[dict[str, list[Request]], list[dict[str, object]]] | None = None
        self._dev: set[str] | None = None

    @property
    def source_dir(self) -> Path:
        return self.raw_dir / SOURCE

    def markets(self) -> list[str]:
        return list(self.config.sources.massive_agents.markets)

    def planned_downloads(self) -> list[tuple[Path, RemoteFile]]:
        source = self.config.sources.massive_agents
        wanted = {path for market in source.markets for path in source.market_files(market)}
        return [(self.source_dir / r.path, r) for r in source.files if r.path in wanted]

    def download(self, http: Http) -> None:
        source = self.config.sources.massive_agents
        for dest, remote in self.planned_downloads():
            url = hf_url(source.repo_id, source.revision, remote.path)
            download(dest, remote, Mirrors([url]), http=http, log=self.log)

    def load(self) -> tuple[dict[str, list[Request]], list[dict[str, object]]]:
        """Every market's requests, and the function definitions they all share."""
        source = self.config.sources.massive_agents
        by_market: dict[str, list[Request]] = {}
        shared: list[dict[str, object]] | None = None
        for market in source.markets:
            input_path, golden_path = (self.source_dir / p for p in source.market_files(market))
            requests, functions = parse_requests(
                input_path.read_text(encoding="utf-8"),
                golden_path.read_text(encoding="utf-8"),
                market,
            )
            if shared is None:
                shared = functions
            elif functions != shared:
                raise MassiveAgentsFormatError(
                    f"{market}: its function definitions differ from {source.markets[0]}'s"
                )
            by_market[market] = requests
        return by_market, shared or []

    def requests(self) -> dict[str, list[Request]]:
        """Every market's requests, read once."""
        if self._loaded is None:
            self._loaded = self.load()
        return self._loaded[0]

    def functions(self) -> list[dict[str, object]]:
        """The function definitions every market shares."""
        self.requests()
        assert self._loaded is not None
        return self._loaded[1]

    def dev_ids(self) -> set[str]:
        """The MASSIVE IDs of the dev subset: the same in every market."""
        if self._dev is None:
            source = self.config.sources.massive_agents
            drawn_from = {market: self.requests()[market] for market in source.dev_markets}
            self._dev = draw_dev_ids(drawn_from, one_in=source.dev_one_in, seed=self.config.seed)
        return self._dev

    def split_of(self, market: str) -> dict[str, Split]:
        """MASSIVE ID -> dev or test, for the requests this market has."""
        dev = self.dev_ids()
        return {
            request.massive_id: "dev" if request.massive_id in dev else "test"
            for request in self.requests()[market]
        }

    def text_of(self, market: str) -> dict[str, str]:
        return {request.massive_id: request.text for request in self.requests()[market]}

    def provenance(self) -> dict[str, object]:
        source = self.config.sources.massive_agents
        return {
            "repo_id": source.repo_id,
            "revision": source.revision,
            "folder": source.folder,
            "markets": list(source.markets),
            "dev_one_in": source.dev_one_in,
            "dev_markets": list(source.dev_markets),
        }
