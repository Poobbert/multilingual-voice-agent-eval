#!/usr/bin/env python3
"""Recorder for read-speech sessions: a tiny server for one page, one clip per sentence.

Standard library only, Python 3.9 or newer, so it runs on a Mac as it comes:

    python3 recorder.py init                      # one private token per speaker list
    python3 recorder.py links --base-url https://<machine>.<tailnet>.ts.net
    python3 recorder.py serve                     # http://127.0.0.1:8765, until Ctrl+C
    python3 recorder.py status                    # recorded / skipped / left, per speaker
    python3 recorder.py revoke S03                # that speaker's link stops working

Layout, next to this file (or under --dir):

    lists/S03.json                 the speaker's sentences (made by `asr-eval anchor kit`)
    tokens.json                    speaker code -> token; never share or commit it
    recordings/S03/S03_<id>.wav    one file per sentence
    recordings/S03/session_log.jsonl   every upload, skip and device report

The server listens on 127.0.0.1 only. To reach it from a phone it is put behind an HTTPS
tunnel (Tailscale Funnel), which makes it reachable from the whole internet while the
tunnel is on. So it does very little:

- a speaker's token is the only way in, and is compared in constant time;
- a request is turned away on its address alone, before any of its body is read, unless
  it carries a known token and names a sentence on that speaker's own list;
- a clip is accepted only up to a size limit, only if it is a whole audio file (a cut-off
  or empty upload is refused, so the page asks again), and only while the speaker's
  folder and the disk have room;
- connections, posts per minute, and takes per sentence are capped;
- file names are made here, never taken from the request;
- nothing that was uploaded can be read back, and no other file is served;
- tokens are never written to the console or the logs.

A clip is never rejected for how it sounds. The page warns the speaker when a take is
silent or distorted, and the choice to redo it is theirs.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import secrets
import shutil
import struct
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

MAX_CLIP_BYTES = 8 * 1024 * 1024  # 60 s of 48 kHz 16-bit mono is 5.8 MB
MAX_JSON_BYTES = 16 * 1024
MAX_BAD_TOKENS_PER_MINUTE = 30  # across all callers; after that, unknown tokens get 429
MAX_POSTS_PER_MINUTE = 40  # per speaker: clips, skips and device reports together
MAX_TAKES_PER_ITEM = 20  # redos of one sentence
MAX_SPEAKER_BYTES = 500 * 1024 * 1024  # all a speaker's link may store, earlier takes included
MIN_FREE_BYTES = 2 * 1024**3  # stop taking clips when the disk has less than this left
MAX_CONNECTIONS = 32  # requests handled at once; more are turned away
MAX_BODY_SECONDS = 120  # a request's whole body must arrive within this
CONTENT_LENGTH = re.compile(r"^[0-9]{1,9}$")
SPEAKER = re.compile(r"^S[0-9]{2}$")
ITEM_ID = re.compile(r"^[0-9]{1,6}$")
TOKEN = re.compile(r"^[A-Za-z0-9_-]{20,64}$")
SKIP_REASONS = ("unnatural", "other")
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Robots-Tag": "noindex, nofollow",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline';"
        " connect-src 'self'; media-src blob:; base-uri 'none'; form-action 'none'"
    ),
}

Response = tuple[int, dict[str, str], bytes]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sniff_audio(data: bytes) -> str | None:
    """The file extension for an upload, from its first bytes; None if it isn't audio."""
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "m4a"  # MP4 container: what Safari's own recorder writes (AAC)
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    return None


def wav_seconds(data: bytes) -> float | None:
    """The length of a PCM WAV from its header, or None when it can't be read."""
    if sniff_audio(data) != "wav":
        return None
    position, byte_rate, data_bytes = 12, 0, None
    while position + 8 <= len(data):
        chunk, size = data[position : position + 4], struct.unpack_from("<I", data, position + 4)[0]
        if chunk == b"fmt " and position + 20 <= len(data):
            byte_rate = struct.unpack_from("<I", data, position + 16)[0]
        if chunk == b"data":
            data_bytes = min(size, len(data) - position - 8)
            break
        position += 8 + size + (size & 1)
    if not byte_rate or data_bytes is None:
        return None
    return data_bytes / byte_rate


def wav_problem(data: bytes) -> str | None:
    """Why a WAV upload is not a whole recording, or None. A cut-off upload has a header
    that promises more bytes than arrived; a take with no samples has an empty data chunk."""
    if len(data) < 12 or struct.unpack_from("<I", data, 4)[0] != len(data) - 8:
        return "incomplete upload"
    position = 12
    while position + 8 <= len(data):
        chunk, size = data[position : position + 4], struct.unpack_from("<I", data, position + 4)[0]
        if chunk == b"data":
            if position + 8 + size > len(data):
                return "incomplete upload"
            return "empty recording" if size == 0 else None
        position += 8 + size + (size & 1)
    return "incomplete upload"


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(str(path)).free


class Kit:
    """The lists, tokens and recordings on disk, and every rule about what may be written."""

    disk_free: Callable[[Path], int] = staticmethod(free_bytes)

    def __init__(self, root: Path) -> None:
        self.root = root
        self.lists_dir = root / "lists"
        self.tokens_path = root / "tokens.json"
        self.recordings_dir = root / "recordings"
        self._lock = threading.Lock()
        self._bad_tokens: list[float] = []
        self._uploads: dict[str, list[float]] = {}

    # --- lists and tokens ---

    def speakers(self) -> list[str]:
        if not self.lists_dir.is_dir():
            return []
        return sorted(p.stem for p in self.lists_dir.glob("S[0-9][0-9].json"))

    def items(self, speaker: str) -> list[dict]:
        data = json.loads((self.lists_dir / (speaker + ".json")).read_text(encoding="utf-8"))
        if data.get("speaker") != speaker:
            raise ValueError("{}.json is for speaker {!r}".format(speaker, data.get("speaker")))
        items = data["items"]
        for item in items:
            if not ITEM_ID.match(str(item["id"])) or not str(item["text"]).strip():
                raise ValueError(f"{speaker}.json: bad item {item!r}")
        if len({str(item["id"]) for item in items}) != len(items):
            raise ValueError(f"{speaker}.json repeats a sentence ID")
        return items

    def tokens(self) -> dict[str, str]:
        if not self.tokens_path.exists():
            return {}
        return json.loads(self.tokens_path.read_text(encoding="utf-8"))

    def write_tokens(self, tokens: dict[str, str]) -> None:
        temp = self.tokens_path.with_name(self.tokens_path.name + ".tmp")
        with os.fdopen(
            os.open(str(temp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w"
        ) as out:
            json.dump(tokens, out, indent=2, sort_keys=True)
            out.write("\n")
        os.replace(str(temp), str(self.tokens_path))

    def init_tokens(self) -> list[str]:
        """Give every list without a token a new one; return the speakers that got one."""
        tokens = self.tokens()
        new = [speaker for speaker in self.speakers() if speaker not in tokens]
        for speaker in new:
            tokens[speaker] = secrets.token_urlsafe(24)
        if new:
            self.write_tokens(tokens)
        return new

    def revoke(self, speaker: str) -> bool:
        tokens = self.tokens()
        if speaker not in tokens:
            return False
        del tokens[speaker]
        self.write_tokens(tokens)
        return True

    def speaker_for(self, token: str) -> str | None:
        """The speaker a token belongs to. Every token is compared, in constant time."""
        found = None
        for speaker, known in self.tokens().items():
            if hmac.compare_digest(known.encode(), token.encode()):
                found = speaker
        return found

    # --- rate limits ---

    def _recent(self, stamps: list[float], now: float) -> list[float]:
        return [stamp for stamp in stamps if now - stamp < 60.0]

    def bad_token(self, now: float) -> bool:
        """Count an unknown token; True when there have been too many in the last minute."""
        with self._lock:
            recent = self._recent(self._bad_tokens, now)
            if len(recent) <= MAX_BAD_TOKENS_PER_MINUTE:  # never grows past the limit plus one
                recent.append(now)
            self._bad_tokens = recent
            return len(recent) > MAX_BAD_TOKENS_PER_MINUTE

    def post_allowed(self, speaker: str, now: float) -> bool:
        """Count one post (a clip, a skip or a device report) against the speaker's minute."""
        with self._lock:
            stamps = self._recent(self._uploads.get(speaker, []), now)
            allowed = len(stamps) < MAX_POSTS_PER_MINUTE
            if allowed:
                stamps.append(now)
            self._uploads[speaker] = stamps
            return allowed

    def storage_problem(self, speaker: str, incoming: int) -> str | None:
        """Why a clip of `incoming` bytes can't be stored, or None."""
        folder = self.speaker_dir(speaker)
        stored = (
            sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
            if folder.is_dir()
            else 0
        )
        if stored + incoming > MAX_SPEAKER_BYTES:
            return "this link has stored as much as it may"
        self.root.mkdir(parents=True, exist_ok=True)
        if self.disk_free(self.root) - incoming < MIN_FREE_BYTES:
            return "the recorder's disk is nearly full"
        return None

    # --- recordings ---

    def speaker_dir(self, speaker: str) -> Path:
        return self.recordings_dir / speaker

    def log_path(self, speaker: str) -> Path:
        return self.speaker_dir(speaker) / "session_log.jsonl"

    def log(self, speaker: str, event: dict) -> None:
        record = dict(event, time=utc_now(), speaker=speaker)
        with self._lock:
            self.speaker_dir(speaker).mkdir(parents=True, exist_ok=True)
            with self.log_path(speaker).open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def events(self, speaker: str) -> list[dict]:
        path = self.log_path(speaker)
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def clip_path(self, speaker: str, item_id: str) -> Path | None:
        """The saved clip for a sentence, whatever its format, or None."""
        found = sorted(self.speaker_dir(speaker).glob(f"{speaker}_{item_id}.*"))
        return found[0] if found else None

    def status_of(self, speaker: str) -> dict[str, str]:
        """Sentence ID -> done | skipped | todo. The latest clip or skip decides."""
        status = {str(item["id"]): "todo" for item in self.items(speaker)}
        for event in self.events(speaker):
            item_id = str(event.get("id", ""))
            if item_id not in status:
                continue
            if event.get("event") == "clip":
                status[item_id] = "done"
            elif event.get("event") == "skip":
                status[item_id] = "skipped"
        for item_id, state in status.items():
            if state == "done" and self.clip_path(speaker, item_id) is None:
                status[item_id] = "todo"  # the file is gone: ask for it again
        return status

    def state(self, speaker: str) -> dict:
        status = self.status_of(speaker)
        return {
            "speaker": speaker,
            "items": [
                {
                    "n": item["n"],
                    "id": str(item["id"]),
                    "text": item["text"],
                    "part": item.get("part", 1),
                    "status": status[str(item["id"])],
                }
                for item in self.items(speaker)
            ],
        }

    def takes_of(self, speaker: str, item_id: str) -> int:
        return sum(
            1
            for e in self.events(speaker)
            if e.get("event") == "clip" and str(e.get("id")) == item_id
        )

    def _set_aside(self, speaker: str, item_id: str, suffix: str) -> bool:
        """Move a sentence's current clip into `_replaced/`; nothing is ever deleted."""
        old = self.clip_path(speaker, item_id)
        if old is None:
            return False
        aside = self.speaker_dir(speaker) / "_replaced"
        aside.mkdir(exist_ok=True)
        target = aside / f"{old.name}.{suffix}"
        number = 1
        while target.exists():
            number += 1
            target = aside / f"{old.name}.{suffix}-{number}"
        os.replace(str(old), str(target))
        return True

    def skip(self, speaker: str, item_id: str, reason: str) -> None:
        """Log a skip. A clip already recorded for the sentence is set aside, so the state
        (skipped) and the folder (no clip) agree, and the skip count stays true."""
        self.speaker_dir(speaker).mkdir(parents=True, exist_ok=True)
        with self._lock:
            had_clip = self._set_aside(speaker, item_id, "skipped")
        self.log(speaker, {"event": "skip", "id": item_id, "reason": reason, "had_clip": had_clip})

    def save_clip(self, speaker: str, item_id: str, data: bytes, meta: dict) -> dict:
        """Write one clip, keeping any earlier take aside, and log it."""
        extension = sniff_audio(data)
        if extension is None:
            raise ValueError("not an audio file")
        folder = self.speaker_dir(speaker)
        folder.mkdir(parents=True, exist_ok=True)
        with self._lock:
            takes = 1 + self.takes_of(speaker, item_id)
            self._set_aside(speaker, item_id, f"take{takes - 1}")
            dest = folder / (f"{speaker}_{item_id}.{extension}")
            temp = dest.with_name(dest.name + ".tmp")
            temp.write_bytes(data)
            os.replace(str(temp), str(dest))
        event = {
            "event": "clip",
            "id": item_id,
            "take": takes,
            "file": dest.name,
            "bytes": len(data),
            "container": extension,
            "seconds": wav_seconds(data),
            "method": "web",
            "meta": meta,
        }
        self.log(speaker, event)
        return {"saved": dest.name, "take": takes}


def _json(status: int, payload: dict) -> Response:
    return status, {"Content-Type": "application/json; charset=utf-8"}, json.dumps(payload).encode()


def _clean_meta(raw: object) -> dict:
    """Keep only short, plain values from what the page reports about the recording."""
    if not isinstance(raw, dict):
        return {}
    clean = {}
    for key, value in list(raw.items())[:24]:
        if isinstance(value, (bool, int, float)) or value is None:
            clean[str(key)[:40]] = value
        elif isinstance(value, str):
            clean[str(key)[:40]] = value[:300]
    return clean


Action = tuple[str, str, str]  # (speaker, "device" | "clip" | "skip", sentence ID or "")


class App:
    """Requests to responses, with no sockets: the HTTP handler below is a thin shell."""

    def __init__(self, kit: Kit, page: bytes, clock: Callable[[], float] = time.monotonic) -> None:
        self.kit = kit
        self.page = page
        self.clock = clock

    def resolve(self, method: str, path: str, length: int = 0) -> Response | Action:
        """Everything that can be decided from the address and the declared length alone.

        Returns the response, or for a post that may go ahead, what it is. The handler calls
        this before it reads a body, so a caller without a token never gets one read.
        """
        path = path.split("?", 1)[0]
        parts = [part for part in path.split("/") if part]
        if not ((len(parts) == 2 and parts[0] == "r") or (len(parts) >= 3 and parts[0] == "api")):
            return _json(404, {"error": "not found"})
        token = parts[1]
        speaker = self.kit.speaker_for(token) if TOKEN.match(token) else None
        if speaker is None or speaker not in self.kit.speakers():
            if self.kit.bad_token(self.clock()):
                return _json(429, {"error": "too many requests"})
            return _json(404, {"error": "not found"})
        if parts[0] == "r":
            if method != "GET":
                return _json(405, {"error": "method not allowed"})
            return 200, {"Content-Type": "text/html; charset=utf-8"}, self.page
        rest = parts[2:]
        if method == "GET":
            if rest == ["state"]:
                return _json(200, self.kit.state(speaker))
            known_post = rest == ["device"] or (len(rest) == 2 and rest[0] in ("clip", "skip"))
            return _json(405 if known_post else 404, {"error": "not found"})
        if method != "POST":
            return _json(405, {"error": "method not allowed"})
        if rest == ["device"]:
            action: Action = (speaker, "device", "")
        elif len(rest) == 2 and rest[0] in ("clip", "skip"):
            item_id = rest[1]
            known = {str(item["id"]) for item in self.kit.items(speaker)}
            if not ITEM_ID.match(item_id) or item_id not in known:
                return _json(404, {"error": "not on this list"})
            action = (speaker, rest[0], item_id)
        else:
            return _json(404, {"error": "not found"})
        if not self.kit.post_allowed(speaker, self.clock()):
            return _json(429, {"error": "too many requests; wait a minute"})
        if action[1] == "clip":
            if self.kit.takes_of(speaker, action[2]) >= MAX_TAKES_PER_ITEM:
                return _json(429, {"error": "too many takes of this sentence"})
            problem = self.kit.storage_problem(speaker, length)
            if problem:
                return _json(507, {"error": problem})
        return action

    def post(self, action: Action, headers: dict[str, str], body: bytes) -> Response:
        """Carry out a post that `resolve` let through, now that its body is here."""
        speaker, kind, item_id = action
        kit = self.kit
        if kind == "device":
            kit.log(
                speaker,
                {"event": "device", "method": "web", "meta": _clean_meta(_parse_json(body))},
            )
            return _json(200, {"ok": True})
        if kind == "skip":
            reason = _clean_meta(_parse_json(body)).get("reason")
            kit.skip(speaker, item_id, reason if reason in SKIP_REASONS else "other")
            return _json(200, {"ok": True})
        container = sniff_audio(body)
        if container is None:
            return _json(415, {"error": "not an audio file"})
        problem = wav_problem(body) if container == "wav" else None
        if problem:
            return _json(400, {"error": problem})
        # The page percent-encodes this header, since a header can't carry every character.
        raw_meta = urllib.parse.unquote(headers.get("x-clip-meta", ""))
        meta = _clean_meta(_parse_json(raw_meta.encode("utf-8")))
        return _json(200, kit.save_clip(speaker, item_id, body, meta))

    def handle(self, method: str, path: str, headers: dict[str, str], body: bytes) -> Response:
        """`resolve`, then `post` if it is one: a whole request in one call."""
        resolved = self.resolve(method, path, len(body))
        if len(resolved) == 3 and isinstance(resolved[0], str):
            return self.post(resolved, headers, body)  # type: ignore[arg-type]
        return resolved  # type: ignore[return-value]


def _parse_json(raw: bytes) -> object:
    if not raw or len(raw) > MAX_JSON_BYTES:
        return {}
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, RecursionError):
        return {}


class LimitedServer(ThreadingHTTPServer):
    """A threading server that handles at most `MAX_CONNECTIONS` requests at once. One more
    is closed straight away, so slow or idle callers can't use up the machine's files."""

    daemon_threads = True

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._slots = threading.BoundedSemaphore(MAX_CONNECTIONS)

    def process_request(self, request: object, client_address: object) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)  # type: ignore[arg-type]
            return
        super().process_request(request, client_address)  # type: ignore[arg-type]

    def process_request_thread(self, request: object, client_address: object) -> None:
        try:
            super().process_request_thread(request, client_address)  # type: ignore[arg-type]
        finally:
            self._slots.release()


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "recorder"
        sys_version = ""
        timeout = 30  # seconds a connection may stall

        def _respond(self, response: Response) -> None:
            status, headers, body = response
            self.send_response(status)
            for name, value in dict(SECURITY_HEADERS, **headers).items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read(self, length: int) -> bytes | None:
            """The whole body, or None when it stops short or takes too long."""
            deadline = time.monotonic() + MAX_BODY_SECONDS
            parts, left = [], length
            while left > 0:
                if time.monotonic() > deadline:
                    return None
                chunk = self.rfile.read(min(left, 1 << 16))
                if not chunk:
                    return None
                parts.append(chunk)
                left -= len(chunk)
            return b"".join(parts)

        def _serve(self, method: str) -> None:
            self.close_connection = True  # one request per connection; a body may be unread
            length = 0
            if method == "POST":
                declared = self.headers.get("Content-Length", "")
                if not CONTENT_LENGTH.match(declared):
                    return self._respond(_json(411, {"error": "length required"}))
                length = int(declared)
                if length > MAX_CLIP_BYTES:
                    return self._respond(_json(413, {"error": "too large"}))
            resolved = app.resolve(method, self.path, length)
            if not (len(resolved) == 3 and isinstance(resolved[0], str)):
                return self._respond(resolved)  # type: ignore[arg-type]
            body = self._read(length)
            if body is None:
                return self._respond(_json(400, {"error": "incomplete upload"}))
            headers = {name.lower(): value for name, value in self.headers.items()}
            return self._respond(app.post(resolved, headers, body))  # type: ignore[arg-type]

        def _guarded(self, method: str) -> None:
            try:
                self._serve(method)
            except (ConnectionError, TimeoutError):
                return  # the caller went away
            except Exception as error:
                print(f"request failed: {type(error).__name__}")
                try:
                    self._respond(_json(500, {"error": "server error"}))
                except OSError:
                    return

        def do_GET(self) -> None:
            self._guarded("GET")

        def do_POST(self) -> None:
            self._guarded("POST")

        def log_message(self, format: str, *args: object) -> None:
            # The default line prints the request path, which holds the speaker's token.
            return

    return Handler


# --- commands ---


def cmd_init(kit: Kit, args: argparse.Namespace) -> int:
    speakers = kit.speakers()
    if not speakers:
        print(
            f"No lists found in {kit.lists_dir}. Copy the lists/ folder next to recorder.py first."
        )
        return 1
    for speaker in speakers:
        kit.items(speaker)  # fail now on a broken list, not in front of a speaker
    new = kit.init_tokens()
    print(f"{len(speakers)} lists; {len(new)} new tokens written to {kit.tokens_path}")
    print("Next: python3 recorder.py links --base-url https://<machine>.<tailnet>.ts.net")
    return 0


def link_for(base_url: str, token: str) -> str:
    # openExternalBrowser=1 asks LINE to open the link in Safari, not its in-app browser.
    return "{}/r/{}?openExternalBrowser=1".format(base_url.rstrip("/"), token)


def cmd_links(kit: Kit, args: argparse.Namespace) -> int:
    tokens = kit.tokens()
    if not tokens:
        print("No tokens yet: run `python3 recorder.py init` first.")
        return 1
    print("One private link per speaker. Anyone who has a link can record as that speaker.")
    for speaker in sorted(tokens):
        if args.speaker and speaker not in args.speaker:
            continue
        print(f"{speaker}  {link_for(args.base_url, tokens[speaker])}")
    return 0


def cmd_status(kit: Kit, args: argparse.Namespace) -> int:
    tokens = kit.tokens()
    print("speaker  link  done  skipped  left  format")
    for speaker in kit.speakers():
        status = list(kit.status_of(speaker).values())
        formats = sorted(
            {str(e.get("container")) for e in kit.events(speaker) if e.get("event") == "clip"}
        )
        link = "on" if speaker in tokens else "off"
        done, skipped, left = (status.count(s) for s in ("done", "skipped", "todo"))
        kinds = ",".join(formats) or "-"
        print(f"{speaker:<7}  {link:<4}  {done:4d}  {skipped:7d}  {left:4d}  {kinds}")
    return 0


def cmd_revoke(kit: Kit, args: argparse.Namespace) -> int:
    for speaker in args.speaker:
        print("{}: {}".format(speaker, "link revoked" if kit.revoke(speaker) else "had no link"))
    return 0


def cmd_serve(kit: Kit, args: argparse.Namespace) -> int:
    page_path = Path(__file__).resolve().parent / "page.html"
    if not kit.tokens():
        print("No tokens yet: run `python3 recorder.py init` first.")
        return 1
    app = App(kit, page_path.read_bytes())
    server = LimitedServer(("127.0.0.1", args.port), make_handler(app))
    print(f"Recorder on http://127.0.0.1:{args.port} (this computer only). Ctrl+C stops it.")
    print(f"Recordings go to {kit.recordings_dir}")
    print(f"To let speakers in, run in another terminal:  tailscale funnel {args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. If Funnel is still on, stop it too:  tailscale funnel reset")
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recorder for read-speech sessions.")
    parser.add_argument(
        "--dir", type=Path, default=Path(__file__).resolve().parent, help="the kit folder"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="make a private token for every speaker list")
    links = commands.add_parser("links", help="print each speaker's private link")
    links.add_argument(
        "--base-url", required=True, help="the Funnel address, https://<machine>.<tailnet>.ts.net"
    )
    links.add_argument("speaker", nargs="*", help="only these speakers (default: all)")
    commands.add_parser("status", help="recorded, skipped and remaining sentences per speaker")
    revoke = commands.add_parser("revoke", help="make a speaker's link stop working")
    revoke.add_argument("speaker", nargs="+")
    serve = commands.add_parser("serve", help="run the recorder on this computer")
    serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    for speaker in getattr(args, "speaker", None) or []:
        if not SPEAKER.match(speaker):
            parser.error(f"speaker codes look like S03, not {speaker!r}")
    kit = Kit(args.dir)
    return {
        "init": cmd_init,
        "links": cmd_links,
        "status": cmd_status,
        "revoke": cmd_revoke,
        "serve": cmd_serve,
    }[args.command](kit, args)


if __name__ == "__main__":
    sys.exit(main())
