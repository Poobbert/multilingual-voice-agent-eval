"""MASSIVE-Agents reader on small fixtures written at test time (input.jsonl + golden.jsonl)."""

import io
import json
from collections import Counter
from contextlib import contextmanager

import pytest
from pydantic import ValidationError
from requests_fixture import (
    FUNCTIONS,
    files_for,
    many_requests,
    repo_config,
    set_requests,
    write_requests_to,
)

from asr_eval import settings
from asr_eval.config import SlicesConfig
from asr_eval.data.download import HttpResponse, hf_url, is_verified
from asr_eval.data.massive_agents import (
    MassiveAgents,
    MassiveAgentsFormatError,
    draw_dev_ids,
    function_by_id,
    parse_requests,
    shared_ids,
    shared_text,
    text_key,
    text_units,
)

# (MASSIVE ID, text, gold call)
EN = [
    (
        "0",
        "set an alarm for ten past six on friday",
        {"alarm.set": {"time": ["ten past six"], "date": [""]}},
    ),
    ("3", "hush the speakers", {"audio.volume_mute": {}}),
    (
        "5",
        "turn the lamp teal",
        {"iot.hue_lightchange": {"color_type": ["teal"], "time": ["", "now"]}},
    ),
]
JA = [
    (
        "3",
        "スピーカーを黙らせて",
        {"audio.volume_mute": {}},
    ),  # supīkā o damarasete: "hush the speakers"
    (
        "5",
        "ランプを青緑にして",
        {"iot.hue_lightchange": {"color_type": ["青緑"]}},
    ),  # ranpu o aomidori ni shite
]


def fixture_config(by_market, functions=None, **dev):
    """A config whose MASSIVE-Agents source is the fixture; returns it and the files' bytes."""
    raw = repo_config()
    files = set_requests(raw, by_market, functions=functions, **dev)
    raw["slices"] = []
    return SlicesConfig.model_validate(raw), files


def on_disk(tmp_path, by_market, functions=None, **dev):
    config, files = fixture_config(by_market, functions, **dev)
    write_requests_to(tmp_path, files)
    return MassiveAgents(config, tmp_path, print)


def test_parse_reads_text_ids_and_gold_calls():
    requests, functions = parse_requests(*files_for(EN), "en-US")
    assert [r.id for r in requests] == [
        "massive-agents/en-US/0",
        "massive-agents/en-US/3",
        "massive-agents/en-US/5",
    ]
    first = requests[0]
    assert (first.market, first.massive_id, first.text) == (
        "en-US",
        "0",
        "set an alarm for ten past six on friday",
    )
    assert first.function == "alarm.set"
    assert first.arguments == {"time": ("ten past six",), "date": ("",)}
    assert functions == FUNCTIONS


def test_required_arguments_leave_out_the_omittable_ones():
    requests, _ = parse_requests(*files_for(EN), "en-US")
    # "date" accepts "", and "time" accepts "" or "now": both may be left out.
    assert requests[0].required == {"time": ("ten past six",)}
    assert requests[1].required == {}
    assert requests[2].required == {"color_type": ("teal",)}


def test_parse_keeps_non_latin_text():
    requests, _ = parse_requests(*files_for(JA), "ja-JP")
    assert requests[0].text == "スピーカーを黙らせて"
    assert requests[1].arguments == {"color_type": ("青緑",)}


def test_shared_ids_are_the_ids_every_market_has():
    en, _ = parse_requests(*files_for(EN), "en-US")
    ja, _ = parse_requests(*files_for(JA), "ja-JP")
    assert shared_ids({"en-US": en, "ja-JP": ja}) == {"3", "5"}
    assert shared_ids({"en-US": en}) == {"0", "3", "5"}
    assert shared_ids({}) == set()


def test_parse_rejects_files_of_different_lengths():
    input_text, golden_text = files_for(EN)
    shorter = "".join(golden_text.splitlines(keepends=True)[:-1])
    with pytest.raises(MassiveAgentsFormatError, match=r"3 rows and golden\.jsonl has 2"):
        parse_requests(input_text, shorter, "en-US")


def test_parse_rejects_a_golden_row_that_differs():
    input_text, golden_text = files_for(EN)
    lines = golden_text.splitlines()
    lines[1] = json.dumps({"alarm.set": {}})
    with pytest.raises(MassiveAgentsFormatError, match=r"row 2: golden\.jsonl differs"):
        parse_requests(input_text, "\n".join(lines) + "\n", "en-US")


def test_parse_rejects_a_repeated_id():
    rows = [EN[0], ("0", "again", {"audio.volume_mute": {}})]
    with pytest.raises(MassiveAgentsFormatError, match="repeated MASSIVE IDs"):
        parse_requests(*files_for(rows), "en-US")


def test_parse_rejects_an_empty_request():
    with pytest.raises(MassiveAgentsFormatError, match="row 1: empty request text"):
        parse_requests(*files_for([("9", "  ", {"audio.volume_mute": {}})]), "en-US")


@pytest.mark.parametrize(
    ("gold", "message"),
    [
        ({"alarm.set": {}, "audio.volume_mute": {}}, "exactly one function"),
        ({}, "exactly one function"),
        ({"alarm.set": ["five am"]}, "aren't an object"),
        ({"alarm.set": {"time": "five am"}}, "isn't a list of strings"),
        ({"alarm.set": {"time": [5]}}, "isn't a list of strings"),
        ({"alarm.set": {"time": []}}, "accepts no value"),
    ],
)
def test_parse_rejects_a_malformed_gold_call(gold, message):
    with pytest.raises(MassiveAgentsFormatError, match=message):
        parse_requests(*files_for([("1", "x", gold)]), "en-US")


def test_parse_rejects_function_definitions_that_change_between_rows():
    input_text, golden_text = files_for(EN)
    rows = [json.loads(line) for line in input_text.splitlines()]
    rows[2]["function"] = FUNCTIONS[:2]
    changed = "".join(json.dumps(row) + "\n" for row in rows)
    with pytest.raises(MassiveAgentsFormatError, match="row 3: the function definitions changed"):
        parse_requests(changed, golden_text, "en-US")


def test_parse_rejects_a_gold_function_that_is_not_defined():
    rows = [("1", "x", {"weather.query": {}})]
    with pytest.raises(MassiveAgentsFormatError, match=r"undefined functions \['weather.query'\]"):
        parse_requests(*files_for(rows), "en-US")


def test_load_reads_every_market(tmp_path):
    reader = on_disk(tmp_path, {"en-US": EN, "ja-JP": JA})
    by_market, functions = reader.load()
    assert {market: len(requests) for market, requests in by_market.items()} == {
        "en-US": 3,
        "ja-JP": 2,
    }
    assert functions == FUNCTIONS
    assert reader.provenance()["markets"] == ["en-US", "ja-JP"]


def test_load_rejects_markets_with_different_function_definitions(tmp_path):
    reader = on_disk(tmp_path, {"en-US": EN, "ja-JP": JA}, functions={"ja-JP": FUNCTIONS[1:]})
    with pytest.raises(MassiveAgentsFormatError, match="ja-JP: its function definitions differ"):
        reader.load()


def test_config_wants_both_files_pinned_for_every_market():
    config, _ = fixture_config({"en-US": EN})
    raw = config.model_dump()
    raw["sources"]["massive_agents"]["markets"] = ["en-US", "ja-JP"]
    with pytest.raises(ValidationError, match="pin these MASSIVE-Agents files first"):
        SlicesConfig.model_validate(raw)


@pytest.mark.parametrize("markets", [["en_us"], ["english"], ["en-US", "en-US"]])
def test_config_rejects_bad_market_lists(markets):
    config, _ = fixture_config({"en-US": EN})
    raw = config.model_dump()
    raw["sources"]["massive_agents"]["markets"] = markets
    with pytest.raises(ValidationError, match="markets"):
        SlicesConfig.model_validate(raw)


def test_repo_config_pins_every_market():
    from asr_eval.config import load_slices_config

    source = load_slices_config().sources.massive_agents
    assert {"en-US", "ja-JP", "zh-TW"} <= set(source.markets)
    reader = MassiveAgents(load_slices_config(), settings.DATA_DIR / "raw", print)
    assert len(reader.planned_downloads()) == 2 * len(source.markets)


class Server:
    """Serves the fixture files at their pinned Hugging Face URLs."""

    def __init__(self, config, files):
        source = config.sources.massive_agents
        self.by_url = {
            hf_url(source.repo_id, source.revision, path): data for path, data in files.items()
        }
        self.requests = []

    @contextmanager
    def get(self, url, headers):
        self.requests.append((url, dict(headers)))
        yield HttpResponse(200, {}, io.BytesIO(self.by_url[url]))


def test_download_fetches_and_verifies_public_files_without_a_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    config, files = fixture_config({"en-US": EN})
    lines = []
    reader = MassiveAgents(config, tmp_path, lines.append)
    server = Server(config, files)
    reader.download(server)
    for dest, remote in reader.planned_downloads():
        assert is_verified(dest, remote)
    # A public repo: the token is never sent, and never logged.
    assert all("Authorization" not in headers for _, headers in server.requests)
    assert "hf_secret" not in "\n".join(lines)
    assert len(reader.load()[0]["en-US"]) == 3


# --- The dev subset ---------------------------------------------------------------------


def parsed(market, rows):
    return parse_requests(*files_for(rows), market)[0]


def test_dev_is_one_in_n_of_the_distinct_ids_spread_across_functions():
    en = parsed("en-US", many_requests(60))  # 20 requests per function
    ja = parsed("ja-JP", many_requests(30))  # the same IDs 1..30
    dev = draw_dev_ids({"en-US": en, "ja-JP": ja}, one_in=5, seed=1234)
    assert len(dev) == 12  # a fifth of the 60 distinct IDs, not of 90 requests
    per_function = Counter(function_by_id({"en-US": en})[i] for i in dev)
    assert set(per_function.values()) == {4}  # a fifth of each function's 20
    assert dev == draw_dev_ids({"en-US": en, "ja-JP": ja}, one_in=5, seed=1234)
    assert dev != draw_dev_ids({"en-US": en, "ja-JP": ja}, one_in=5, seed=99)


def test_small_functions_get_the_floor_or_ceiling_of_their_share():
    rows = [(str(n), f"r{n}", {"alarm.set": {}}) for n in range(1, 49)]
    rows += [("90", "a", {"audio.volume_mute": {}}), ("91", "b", {"audio.volume_mute": {}})]
    dev = draw_dev_ids({"en-US": parsed("en-US", rows)}, one_in=5, seed=1234)
    assert len(dev) == 10
    small = len(dev & {"90", "91"})
    assert small in (0, 1)  # a share of 0.4: none or one, never both
    assert len(dev - {"90", "91"}) == 10 - small


def test_a_request_is_dev_in_every_market_or_in_none(tmp_path):
    reader = on_disk(tmp_path, {"en-US": many_requests(60), "ja-JP": many_requests(30)})
    dev = reader.dev_ids()
    en, ja = reader.split_of("en-US"), reader.split_of("ja-JP")
    assert {i for i, split in en.items() if split == "dev"} == dev
    assert {i for i, split in ja.items() if split == "dev"} == {i for i in dev if int(i) <= 30}
    assert set(en.values()) == {"dev", "test"}
    assert reader.text_of("ja-JP")["7"] == "request 7"


def test_a_market_added_later_does_not_move_the_draw(tmp_path):
    two = on_disk(tmp_path / "a", {"en-US": many_requests(60), "ja-JP": many_requests(30)})
    later = [*many_requests(45), ("900", "new", {"alarm.set": {}})]
    three = on_disk(
        tmp_path / "b",
        {"en-US": many_requests(60), "ja-JP": many_requests(30), "vi-VN": later},
        dev_markets=["en-US", "ja-JP"],
    )
    assert three.dev_ids() == two.dev_ids()
    vi = three.split_of("vi-VN")
    assert vi["900"] == "test"  # an ID the draw never saw is test
    assert {i for i, s in vi.items() if s == "dev"} == {i for i in two.dev_ids() if int(i) <= 45}


def test_a_request_with_two_functions_across_markets_is_an_error():
    en = parsed("en-US", [("1", "x", {"alarm.set": {}})])
    ja = parsed("ja-JP", [("1", "y", {"audio.volume_mute": {}})])
    with pytest.raises(
        MassiveAgentsFormatError, match=r"request 1 calls audio\.volume_mute in ja-JP"
    ):
        function_by_id({"en-US": en, "ja-JP": ja})


def test_config_wants_dev_markets_among_the_markets():
    config, _ = fixture_config({"en-US": EN})
    raw = config.model_dump()
    raw["sources"]["massive_agents"]["dev_markets"] = ["ja-JP"]
    with pytest.raises(ValidationError, match="dev_markets must name some of the markets"):
        SlicesConfig.model_validate(raw)
    raw["sources"]["massive_agents"]["dev_markets"] = []
    with pytest.raises(ValidationError, match="dev_markets must name some of the markets"):
        SlicesConfig.model_validate(raw)


def test_write_requests_writes_lists_local_files_and_the_report(tmp_path):
    from asr_eval.data.build import load_report, report_path
    from asr_eval.data.manifest import dump_json
    from asr_eval.data.requests import write_requests

    ja = [
        ("3", "窓を閉めて", {"alarm.set": {}}),  # mado o shimete: "close the window"
        (
            "5",
            "ランプを青緑にして",
            {"iot.hue_lightchange": {"color_type": ["青緑"]}},
        ),  # ranpu o aomidori ni shite: "turn the lamp teal"
    ]
    reader = on_disk(tmp_path / "raw", {"en-US": many_requests(60), "ja-JP": ja})
    data_dir, manifests_dir = tmp_path / "data", tmp_path / "manifests"
    with pytest.raises(FileNotFoundError, match="run asr-eval data build first"):
        write_requests(reader, reader.config, data_dir=data_dir, manifests_dir=manifests_dir)
    manifests_dir.mkdir()
    report_path(manifests_dir).write_text(dump_json({"sources": {"fleurs": {}}, "slices": {}}))
    section = write_requests(reader, reader.config, data_dir=data_dir, manifests_dir=manifests_dir)
    assert section["markets"]["en-US"] == {
        "requests": 60,
        "dev": 12,
        "test": 48,
        "functions": 3,
        "also_in_control": 60,
        "test_also_in_control": 48,
    }
    assert section["dev_ids"] == 12 and section["dev_one_in"] == 5
    committed = (manifests_dir / "requests" / "en-US.tsv").read_text().splitlines()
    assert committed[0] == "id\tfunction\tsplit"
    assert committed[1].startswith("massive-agents/en-US/1\t")
    assert len(committed) == 61 and sum(row.endswith("\tdev") for row in committed) == 12
    assert "request 1" not in "\n".join(committed)  # no text goes into git
    local = [
        json.loads(line)
        for line in (data_dir / "requests" / "ja-JP.jsonl").read_text().splitlines()
    ]
    assert [r["massive_id"] for r in local] == ["3", "5"]
    assert local[0]["text"] == "窓を閉めて" and local[1]["arguments"] == {"color_type": ["青緑"]}
    assert json.loads((data_dir / "requests" / "functions.json").read_text()) == FUNCTIONS
    report = load_report(manifests_dir)
    assert list(report["sources"]) == ["fleurs", "massive_agents"]
    assert report["sources"]["massive_agents"]["license"] == "CC BY 4.0"
    assert set(report["requests"]["sha256"]) == {"en-US", "ja-JP"}


def test_check_requests_catches_an_edited_or_stale_list(tmp_path):
    from asr_eval.data.build import report_path
    from asr_eval.data.manifest import dump_json
    from asr_eval.data.requests import check_requests, write_requests

    reader = on_disk(tmp_path / "raw", {"en-US": many_requests(20)})
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    report_path(manifests_dir).write_text(dump_json({"sources": {}, "slices": {}}))
    assert check_requests(reader, manifests_dir=manifests_dir) == [
        "no request lists in the build report; run asr-eval data requests"
    ]
    write_requests(reader, reader.config, data_dir=tmp_path / "data", manifests_dir=manifests_dir)
    assert check_requests(reader, manifests_dir=manifests_dir) == []
    path = manifests_dir / "requests" / "en-US.tsv"
    path.write_text(path.read_text().replace("\ttest", "\tdev", 1))  # move one request to dev
    (problem,) = check_requests(reader, manifests_dir=manifests_dir)
    assert "doesn't match the pinned files" in problem


def test_text_key_folds_form_case_punctuation_and_spacing():
    assert text_key("Switch  the hallway lamp OFF!") == text_key("switch the hallway lamp off")
    assert text_key("ｐｍ ５時") == text_key("pm 5時")  # full-width forms (NFKC)
    assert text_key("¿dónde queda el faro?") == text_key("Dónde queda el faro")
    assert text_key("窓を閉めて。") == text_key("窓を閉めて")  # mado o shimete: "close the window"
    assert text_key("turn it on") != text_key("turn it off")


def test_ids_that_share_a_text_in_any_market_form_one_unit():
    call = {"alarm.set": {}}
    en = parsed(
        "en-US",
        [
            ("1", "lights off", call),
            ("2", "Lights off!", call),
            ("3", "some jazz please", call),
            ("4", "news", call),
        ],
    )
    ja = parsed("ja-JP", [("3", "同じ文", call), ("4", "同じ文", call), ("9", "別の文", call)])
    # 1 and 2 share a text in English; 3 and 4 differ in English but share one in Japanese.
    assert text_units({"en-US": en, "ja-JP": ja}) == [("1", "2"), ("3", "4"), ("9",)]


def test_no_test_request_has_the_text_of_a_dev_request():
    rows = [(str(n), f"request {n % 30}", {"alarm.set": {}}) for n in range(1, 121)]
    requests = parsed("en-US", rows)  # 30 texts, each under four IDs
    dev = draw_dev_ids({"en-US": requests}, one_in=5, seed=1234)
    split_of = {r.massive_id: "dev" if r.massive_id in dev else "test" for r in requests}
    assert shared_text(requests, split_of) == 0
    assert len(dev) == 24 and len(dev) % 4 == 0  # whole units of four: a fifth of 120
    # Drawn by ID alone, the same requests would leak: this is what the units prevent.
    by_id = {r.massive_id: "dev" if int(r.massive_id) <= 24 else "test" for r in requests}
    assert shared_text(requests, by_id) > 0


def test_a_unit_that_would_overshoot_a_functions_share_is_passed_over():
    rows = [(str(n), "the same words", {"alarm.set": {}}) for n in range(1, 8)]  # one unit of 7
    rows += [(str(n), f"other {n}", {"alarm.set": {}}) for n in range(8, 11)]
    dev = draw_dev_ids({"en-US": parsed("en-US", rows)}, one_in=5, seed=1234)
    assert len(dev) == 2 and not dev & {str(n) for n in range(1, 8)}  # never over its share


def test_the_repo_draw_leaks_no_text_between_dev_and_test():
    """On the committed request lists: recompute nothing, just check what is in git."""
    import csv

    lists = sorted((settings.MANIFESTS_DIR / "requests").glob("*.tsv"))
    assert len(lists) >= 7
    split_by_id: dict[str, str] = {}
    for path in lists:
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                massive_id = row["id"].rsplit("/", 1)[-1]
                assert split_by_id.setdefault(massive_id, row["split"]) == row["split"], massive_id
    dev = sum(1 for split in split_by_id.values() if split == "dev")
    assert abs(dev / len(split_by_id) - 0.2) < 0.01
