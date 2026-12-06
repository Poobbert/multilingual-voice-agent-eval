"""The recorder's rules, tested through `App.handle` with no sockets: who gets in, what may
be written, and what is logged. `recording/recorder.py` is standard library only."""

import importlib.util
import io
import json
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("recorder", ROOT / "recording" / "recorder.py")
recorder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(recorder)

PAGE = b"<!DOCTYPE html><title>page</title>"


def wav(seconds=1.0, rate=48_000):
    data = b"\x00\x01" * int(seconds * rate)
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
    return header + fmt + b"data" + struct.pack("<I", len(data)) + data


def write_list(kit, speaker, ids, part2=()):
    kit.lists_dir.mkdir(parents=True, exist_ok=True)
    items = [{"n": n, "id": i, "text": f"文{i}", "part": 1} for n, i in enumerate(ids, 1)]
    items += [
        {"n": n, "id": i, "text": f"文{i}", "part": 2} for n, i in enumerate(part2, len(ids) + 1)
    ]
    payload = {"speaker": speaker, "items": items}
    (kit.lists_dir / f"{speaker}.json").write_text(json.dumps(payload), encoding="utf-8")


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def world(tmp_path):
    kit = recorder.Kit(tmp_path)
    write_list(kit, "S01", ["11", "12", "13"], part2=["14"])
    write_list(kit, "S02", ["21", "22"])
    assert kit.init_tokens() == ["S01", "S02"]
    clock = Clock()
    return kit, recorder.App(kit, PAGE, clock=clock), kit.tokens(), clock


def call(app, method, path, body=b"", headers=None):
    status, response_headers, payload = app.handle(method, path, headers or {}, body)
    is_json = response_headers["Content-Type"].startswith("application/json")
    return status, json.loads(payload) if is_json else payload


# --- sniffing ---------------------------------------------------------------------------


def test_sniff_audio_knows_wav_mp4_and_webm_and_nothing_else():
    assert recorder.sniff_audio(wav(0.1)) == "wav"
    assert recorder.sniff_audio(b"\x00\x00\x00\x1cftypM4A " + b"\x00" * 16) == "m4a"
    assert recorder.sniff_audio(b"\x1a\x45\xdf\xa3" + b"\x00" * 16) == "webm"
    assert recorder.sniff_audio(b"<html>") is None
    assert recorder.sniff_audio(b"RIFF\x00\x00\x00\x00AVI ") is None
    assert recorder.sniff_audio(b"") is None


def test_wav_seconds_reads_the_header():
    assert recorder.wav_seconds(wav(2.5)) == pytest.approx(2.5)
    assert recorder.wav_seconds(wav(1.0, rate=44_100)) == pytest.approx(1.0)
    assert recorder.wav_seconds(b"\x1a\x45\xdf\xa3....") is None
    assert recorder.wav_seconds(b"RIFF\x00\x00\x00\x00WAVE") is None  # no fmt or data chunk


# --- tokens -----------------------------------------------------------------------------


def test_tokens_are_long_private_and_made_once(world):
    kit, _, tokens, _ = world
    assert set(tokens) == {"S01", "S02"}
    assert all(recorder.TOKEN.match(token) and len(token) >= 32 for token in tokens.values())
    assert tokens["S01"] != tokens["S02"]
    assert kit.tokens_path.stat().st_mode & 0o077 == 0  # nobody else on the machine can read it
    assert kit.init_tokens() == []  # a second init changes nothing
    assert kit.tokens() == tokens


def test_page_is_served_only_for_a_known_token(world):
    _, app, tokens, _ = world
    assert call(app, "GET", f"/r/{tokens['S01']}") == (200, PAGE)
    assert call(app, "GET", f"/r/{tokens['S01']}?openExternalBrowser=1") == (200, PAGE)
    assert call(app, "GET", "/r/" + "x" * 32)[0] == 404
    assert call(app, "GET", "/r/short")[0] == 404
    assert call(app, "GET", "/")[0] == 404
    assert call(app, "GET", "/recordings/S01/S01_11.wav")[0] == 404  # nothing is readable back
    assert call(app, "GET", "/tokens.json")[0] == 404


def test_a_revoked_link_stops_working(world):
    kit, app, tokens, _ = world
    assert kit.revoke("S01") is True
    assert kit.revoke("S01") is False
    assert call(app, "GET", f"/r/{tokens['S01']}")[0] == 404
    assert call(app, "GET", f"/r/{tokens['S02']}")[0] == 200


def test_guessing_tokens_is_slowed_down(world):
    _, app, tokens, clock = world
    limit = recorder.MAX_BAD_TOKENS_PER_MINUTE
    statuses = [call(app, "GET", "/r/" + f"{n:032d}")[0] for n in range(limit + 5)]
    assert statuses[:limit] == [404] * limit
    assert statuses[limit:] == [429] * 5
    assert call(app, "GET", f"/r/{tokens['S01']}")[0] == 200  # real speakers still get in
    clock.now += 61
    assert call(app, "GET", "/r/" + "y" * 32)[0] == 404


# --- state, clips, skips ----------------------------------------------------------------


def test_state_lists_only_this_speakers_sentences(world):
    _, app, tokens, _ = world
    status, state = call(app, "GET", f"/api/{tokens['S01']}/state")
    assert status == 200
    assert state["speaker"] == "S01"
    assert [(i["n"], i["id"], i["part"], i["status"]) for i in state["items"]] == [
        (1, "11", 1, "todo"),
        (2, "12", 1, "todo"),
        (3, "13", 1, "todo"),
        (4, "14", 2, "todo"),
    ]
    assert state["items"][0]["text"] == "文11"


def test_a_clip_is_saved_under_a_name_made_here_and_logged(world):
    kit, app, tokens, _ = world
    meta = json.dumps({"sampleRate": 48000, "codec": "pcm_s16le", "userAgent": "iPhone Safari"})
    status, saved = call(
        app, "POST", f"/api/{tokens['S01']}/clip/12", wav(2.0), {"x-clip-meta": meta}
    )
    assert (status, saved) == (200, {"saved": "S01_12.wav", "take": 1})
    assert (kit.recordings_dir / "S01" / "S01_12.wav").read_bytes() == wav(2.0)
    (event,) = [e for e in kit.events("S01") if e["event"] == "clip"]
    assert event["id"] == "12"
    assert event["seconds"] == pytest.approx(2.0)
    assert event["container"] == "wav"
    assert event["method"] == "web"
    assert event["meta"]["sampleRate"] == 48000
    assert event["speaker"] == "S01"
    assert tokens["S01"] not in (kit.recordings_dir / "S01" / "session_log.jsonl").read_text()
    state = call(app, "GET", f"/api/{tokens['S01']}/state")[1]
    assert [i["status"] for i in state["items"]] == ["todo", "done", "todo", "todo"]


def test_a_redo_replaces_the_clip_and_keeps_the_earlier_take_aside(world):
    kit, app, tokens, _ = world
    call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav(1.0))
    _, saved = call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav(3.0))
    assert saved == {"saved": "S01_11.wav", "take": 2}
    folder = kit.recordings_dir / "S01"
    assert recorder.wav_seconds((folder / "S01_11.wav").read_bytes()) == pytest.approx(3.0)
    assert (folder / "_replaced" / "S01_11.wav.take1").read_bytes() == wav(1.0)


def test_a_clip_for_a_sentence_on_another_list_is_refused(world):
    kit, app, tokens, _ = world
    assert call(app, "POST", f"/api/{tokens['S01']}/clip/21", wav())[0] == 404  # S02's sentence
    assert call(app, "POST", f"/api/{tokens['S01']}/clip/999", wav())[0] == 404
    for bad in ("..%2F..%2Fx", "11.wav", "a", "-1", "1234567"):
        assert call(app, "POST", f"/api/{tokens['S01']}/clip/{bad}", wav())[0] == 404
    assert not (kit.recordings_dir / "S01").exists()


def test_an_upload_that_is_not_audio_is_refused(world):
    kit, app, tokens, _ = world
    assert (
        call(app, "POST", f"/api/{tokens['S01']}/clip/11", b"<script>alert(1)</script>")[0] == 415
    )
    assert call(app, "POST", f"/api/{tokens['S01']}/clip/11", b"")[0] == 415
    assert kit.clip_path("S01", "11") is None


def test_a_quiet_or_odd_sounding_clip_is_never_refused(world):
    # Nothing judges how a take sounds: silence is still a valid WAV file and is kept.
    _, app, tokens, _ = world
    silent = wav(1.0).replace(b"\x00\x01", b"\x00\x00")
    assert call(app, "POST", f"/api/{tokens['S01']}/clip/11", silent)[0] == 200


def test_other_containers_are_kept_with_their_own_extension(world):
    kit, app, tokens, _ = world
    m4a = b"\x00\x00\x00\x1cftypM4A " + b"\x00" * 64
    assert call(app, "POST", f"/api/{tokens['S02']}/clip/21", m4a)[1]["saved"] == "S02_21.m4a"
    (event,) = [e for e in kit.events("S02") if e["event"] == "clip"]
    assert event["container"] == "m4a"
    assert event["seconds"] is None  # not read here; the importer measures it


def test_skips_are_logged_with_a_reason_and_counted(world):
    kit, app, tokens, _ = world
    body = json.dumps({"reason": "unnatural"}).encode()
    assert call(app, "POST", f"/api/{tokens['S01']}/skip/13", body) == (200, {"ok": True})
    assert call(app, "POST", f"/api/{tokens['S01']}/skip/12", b"not json")[0] == 200
    skips = {e["id"]: e["reason"] for e in kit.events("S01") if e["event"] == "skip"}
    assert skips == {"13": "unnatural", "12": "other"}
    assert list(kit.status_of("S01").values()) == ["todo", "skipped", "skipped", "todo"]
    # Recording a skipped sentence later makes it done.
    call(app, "POST", f"/api/{tokens['S01']}/clip/13", wav())
    assert kit.status_of("S01")["13"] == "done"
    assert call(app, "POST", f"/api/{tokens['S01']}/skip/21", body)[0] == 404


def test_device_reports_are_logged_with_only_short_plain_values(world):
    kit, app, tokens, _ = world
    report = {
        "userAgent": "Mozilla/5.0 (iPhone)" + "x" * 500,
        "sampleRate": 48000,
        "echoCancellation": False,
        "nested": {"a": 1},
        "list": [1, 2],
    }
    assert call(app, "POST", f"/api/{tokens['S01']}/device", json.dumps(report).encode())[0] == 200
    (event,) = kit.events("S01")
    assert event["event"] == "device"
    assert event["meta"]["sampleRate"] == 48000
    assert event["meta"]["echoCancellation"] is False
    assert len(event["meta"]["userAgent"]) == 300
    assert "nested" not in event["meta"] and "list" not in event["meta"]


def test_posts_are_rate_limited_per_speaker(world):
    _, app, tokens, clock = world
    limit = recorder.MAX_POSTS_PER_MINUTE
    items = ["11", "12", "13", "14"]
    statuses = [
        call(app, "POST", f"/api/{tokens['S01']}/clip/{items[n % 4]}", wav(0.1))[0]
        for n in range(limit + 2)
    ]
    assert statuses == [200] * limit + [429, 429]
    # Skips and device reports count against the same minute.
    assert call(app, "POST", f"/api/{tokens['S01']}/skip/11", b"{}")[0] == 429
    assert call(app, "POST", f"/api/{tokens['S01']}/device", b"{}")[0] == 429
    assert call(app, "POST", f"/api/{tokens['S02']}/clip/21", wav(0.1))[0] == 200
    clock.now += 61
    assert call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav(0.1))[0] == 200


def test_takes_of_one_sentence_are_capped(world):
    _, app, tokens, clock = world
    for _ in range(recorder.MAX_TAKES_PER_ITEM):
        clock.now += 2  # slowly enough to stay under the minute limit
        assert call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav(0.1))[0] == 200
    clock.now += 2
    status, error = call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav(0.1))
    assert (status, error) == (429, {"error": "too many takes of this sentence"})
    assert call(app, "POST", f"/api/{tokens['S01']}/clip/12", wav(0.1))[0] == 200


def test_a_cut_off_or_empty_wav_is_refused_and_the_sentence_stays_to_do(world):
    kit, app, tokens, _ = world
    whole = wav(1.0)
    status, error = call(app, "POST", f"/api/{tokens['S01']}/clip/11", whole[: len(whole) // 4])
    assert (status, error) == (400, {"error": "incomplete upload"})
    status, error = call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav(0.0))
    assert (status, error) == (400, {"error": "empty recording"})
    assert kit.clip_path("S01", "11") is None
    assert kit.status_of("S01")["11"] == "todo"
    assert recorder.wav_problem(whole) is None
    assert recorder.wav_problem(whole + b"x") == "incomplete upload"  # the header disagrees


def test_a_link_cannot_fill_the_disk(world, monkeypatch):
    kit, app, tokens, _ = world
    clip = wav(1.0)
    monkeypatch.setattr(recorder, "MAX_SPEAKER_BYTES", 2 * len(clip) + 1000)
    assert call(app, "POST", f"/api/{tokens['S01']}/clip/11", clip)[0] == 200
    assert call(app, "POST", f"/api/{tokens['S01']}/clip/11", clip)[0] == 200  # the redo is kept
    status, error = call(app, "POST", f"/api/{tokens['S01']}/clip/12", clip)
    assert (status, error) == (507, {"error": "this link has stored as much as it may"})
    assert call(app, "POST", f"/api/{tokens['S02']}/clip/21", clip)[0] == 200  # another speaker
    kit.disk_free = lambda path: recorder.MIN_FREE_BYTES + 10  # the disk is nearly full
    status, error = call(app, "POST", f"/api/{tokens['S02']}/clip/22", clip)
    assert (status, error) == (507, {"error": "the recorder's disk is nearly full"})


def test_skipping_a_recorded_sentence_sets_its_clip_aside(world):
    kit, app, tokens, _ = world
    call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav(1.0))
    assert call(app, "POST", f"/api/{tokens['S01']}/skip/11", b'{"reason": "unnatural"}')[0] == 200
    assert kit.status_of("S01")["11"] == "skipped"
    assert kit.clip_path("S01", "11") is None  # state and folder agree
    assert (kit.recordings_dir / "S01" / "_replaced" / "S01_11.wav.skipped").is_file()
    skip = [e for e in kit.events("S01") if e["event"] == "skip"][-1]
    assert skip["had_clip"] is True
    call(app, "POST", f"/api/{tokens['S01']}/skip/12", b"{}")
    assert [e for e in kit.events("S01") if e["event"] == "skip"][-1]["had_clip"] is False


def test_clip_metadata_arrives_percent_encoded_so_any_device_name_survives(world):
    from urllib.parse import quote

    kit, app, tokens, _ = world
    meta = quote(json.dumps({"userAgent": "iPhone マイク", "note": "Kevin’s"}))
    assert meta.isascii()
    status, _ = call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav(1.0), {"x-clip-meta": meta})
    assert status == 200
    (event,) = [e for e in kit.events("S01") if e["event"] == "clip"]
    assert event["meta"] == {"userAgent": "iPhone マイク", "note": "Kevin’s"}


def test_deeply_nested_json_is_ignored_not_fatal(world):
    kit, app, tokens, _ = world
    assert call(app, "POST", f"/api/{tokens['S01']}/device", b"[" * 16_000)[0] == 200
    assert kit.events("S01")[-1]["meta"] == {}


def test_bad_token_bookkeeping_stays_bounded(world):
    kit, app, _, _ = world
    for n in range(500):
        call(app, "GET", "/r/" + f"{n:032d}")
    assert len(kit._bad_tokens) == recorder.MAX_BAD_TOKENS_PER_MINUTE + 1


def test_unknown_routes_and_methods_are_refused(world):
    _, app, tokens, _ = world
    assert call(app, "GET", f"/api/{tokens['S01']}/clip/11")[0] == 405
    assert call(app, "POST", f"/api/{tokens['S01']}/state")[0] == 404
    assert call(app, "POST", f"/api/{tokens['S01']}/delete/11")[0] == 404
    assert call(app, "GET", "/api/" + "z" * 32 + "/state")[0] == 404


def test_a_deleted_clip_is_asked_for_again(world):
    kit, app, tokens, _ = world
    call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav())
    kit.clip_path("S01", "11").unlink()
    assert kit.status_of("S01")["11"] == "todo"


def test_broken_lists_fail_at_init_not_in_front_of_a_speaker(tmp_path):
    kit = recorder.Kit(tmp_path)
    kit.lists_dir.mkdir()
    (kit.lists_dir / "S01.json").write_text(json.dumps({"speaker": "S02", "items": []}))
    with pytest.raises(ValueError, match="is for speaker 'S02'"):
        kit.items("S01")
    write_list(kit, "S03", ["5", "5"])
    with pytest.raises(ValueError, match="repeats a sentence ID"):
        kit.items("S03")
    assert recorder.main(["--dir", str(tmp_path / "empty"), "init"]) == 1


def test_links_carry_the_token_and_ask_line_for_the_real_browser(world, capsys):
    kit, _, tokens, _ = world
    code = recorder.main(
        ["--dir", str(kit.root), "links", "--base-url", "https://mac.example.ts.net/"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert f"S01  https://mac.example.ts.net/r/{tokens['S01']}?openExternalBrowser=1" in out
    assert f"/r/{tokens['S02']}?" in out


def test_status_counts_without_printing_tokens(world, capsys):
    kit, app, tokens, _ = world
    call(app, "POST", f"/api/{tokens['S01']}/clip/11", wav())
    call(app, "POST", f"/api/{tokens['S01']}/skip/12", b"{}")
    assert recorder.main(["--dir", str(kit.root), "status"]) == 0
    out = capsys.readouterr().out
    assert "S01      on       1        1     2  wav" in out
    assert "S02      on       0        0     2  -" in out
    assert tokens["S01"] not in out


def test_the_page_has_no_outside_requests_and_the_security_headers_forbid_them():
    page = (ROOT / "recording" / "page.html").read_text(encoding="utf-8")
    assert "http://" not in page and "https://" not in page  # nothing is loaded from elsewhere
    assert "echoCancellation: false" in page
    policy = recorder.SECURITY_HEADERS["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "connect-src 'self'" in policy
    assert recorder.SECURITY_HEADERS["Referrer-Policy"] == "no-referrer"


# --- The HTTP handler itself, driven through a fake socket (tests open no real one) --------


class FakeSocket:
    """Enough of a socket for the handler: it reads `incoming` and collects what is sent."""

    def __init__(self, incoming):
        self.incoming = incoming
        self.sent = io.BytesIO()

    def settimeout(self, seconds):
        pass

    def makefile(self, mode, buffering=-1):
        return io.BytesIO(self.incoming)

    def sendall(self, data):
        self.sent.write(data)


def http(app, method, path, body=b"", headers=None, declared=None):
    """Send one raw request through the handler; return (status, parsed body)."""
    lines = [f"{method} {path} HTTP/1.1", "Host: x"]
    if method == "POST":
        lines.append(f"Content-Length: {len(body) if declared is None else declared}")
    lines += [f"{name}: {value}" for name, value in (headers or {}).items()]
    raw = "\r\n".join(lines).encode("latin-1") + b"\r\n\r\n" + body
    sock = FakeSocket(raw)
    recorder.make_handler(app)(sock, ("127.0.0.1", 0), None)
    head, _, payload = sock.sent.getvalue().partition(b"\r\n\r\n")
    status = int(head.split()[1])
    is_json = b"application/json" in head
    return status, (json.loads(payload) if is_json and payload else payload), head


def test_handler_serves_the_page_with_security_headers_and_no_python_banner(world):
    _, app, tokens, _ = world
    status, payload, head = http(app, "GET", f"/r/{tokens['S01']}")
    assert (status, payload) == (200, PAGE)
    assert b"Content-Security-Policy: default-src 'none'" in head
    assert b"Python" not in head


def test_handler_saves_a_whole_upload(world):
    kit, app, tokens, _ = world
    status, payload, _ = http(app, "POST", f"/api/{tokens['S01']}/clip/11", wav(1.0))
    assert (status, payload) == (200, {"saved": "S01_11.wav", "take": 1})
    assert kit.clip_path("S01", "11").read_bytes() == wav(1.0)


def test_handler_refuses_an_upload_that_stops_short(world):
    kit, app, tokens, _ = world
    whole = wav(1.0)
    status, payload, _ = http(
        app, "POST", f"/api/{tokens['S01']}/clip/11", whole[:1000], declared=len(whole)
    )
    assert (status, payload) == (400, {"error": "incomplete upload"})
    assert kit.clip_path("S01", "11") is None and kit.status_of("S01")["11"] == "todo"


def test_handler_turns_away_a_bad_address_without_waiting_for_its_body(world):
    _, app, tokens, _ = world
    # 8 MB is declared and nothing is sent. Were the body read first, these would wait for
    # it (and here, find none and answer 400); the address alone decides, so they are 404.
    for path in ("/nope", "/api/" + "x" * 32 + "/clip/11", f"/api/{tokens['S01']}/clip/999"):
        status, _, _ = http(app, "POST", path, declared=8_000_000)
        assert status == 404, path


SUPERSCRIPT_TWO = "\u00b2"  # a digit to str.isdigit(), and not a number to int()


def test_the_content_length_case_holds_a_superscript_two():
    assert f"U+{ord(SUPERSCRIPT_TWO):04X}" == "U+00B2"
    assert SUPERSCRIPT_TWO.isdigit() and not SUPERSCRIPT_TWO.isascii()


@pytest.mark.parametrize("declared", [SUPERSCRIPT_TWO, "-1", "1e3", "", "12345678901"])
def test_handler_refuses_a_content_length_that_is_not_a_plain_number(world, declared):
    _, app, tokens, _ = world
    status, payload, _ = http(app, "POST", f"/api/{tokens['S01']}/device", b"{}", declared=declared)
    assert (status, payload) == (411, {"error": "length required"})


def test_handler_refuses_a_body_over_the_limit_before_reading_it(world):
    _, app, tokens, _ = world
    declared = recorder.MAX_CLIP_BYTES + 1
    status, payload, _ = http(app, "POST", f"/api/{tokens['S01']}/clip/11", declared=declared)
    assert (status, payload) == (413, {"error": "too large"})


def test_handler_answers_500_without_a_traceback_when_something_breaks(world, capsys):
    _, app, tokens, _ = world

    def broken(*args):
        raise RuntimeError(f"secret path {tokens['S01']}")

    app.resolve = broken
    status, payload, _ = http(app, "GET", f"/r/{tokens['S01']}")
    assert (status, payload) == (500, {"error": "server error"})
    printed = capsys.readouterr().out
    assert printed.strip() == "request failed: RuntimeError"  # the class, never the message


def test_the_page_never_reports_the_microphone_label_and_encodes_its_metadata():
    page = (ROOT / "recording" / "page.html").read_text(encoding="utf-8")
    assert "track.label" not in page  # a headset is often named after its owner
    assert "encodeURIComponent(JSON.stringify(take.meta))" in page
    assert '<button id="start" class="primary" disabled>' in page  # off until the list loads
