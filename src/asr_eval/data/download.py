"""Resumable, verified downloads, and the Mozilla Data Collective (MDC) download call.

- A download writes `<name>.part` and resumes it with an HTTP Range request. The file is
  renamed into place only once its size and digest match the pinned values in
  configs/slices.yaml. A `<name>.verified` marker saves re-hashing on the next run.
- If a resume gets 200 instead of 206, the server ignored the Range header, so the
  download starts over instead of appending a second copy.
- A dropped connection is retried on the same URL with backoff. An HTTP error moves on
  to the next URL: the next mirror, or a fresh presigned URL from MDC.
- Presigned URLs carry credentials, so logs show only their host.
- MDC_API_KEY goes only into the Authorization header, never into a message or a log.
- HF_TOKEN, for gated Hugging Face repos, goes only into an Authorization header that is
  not passed on when Hugging Face redirects to its file CDN, and never into a log.
- Disk space: before a download, the guard checks that the limiting drive (on WSL, /mnt/c)
  keeps its reserve afterward, and it checks again every GB. A disk error (no space, I/O
  error) stops the download at once instead of being retried as a network problem.

All HTTP goes through `Http`, which tests replace with a fake server.
"""

import errno
import hashlib
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from http.client import HTTPException, HTTPResponse
from pathlib import Path
from typing import BinaryIO, Protocol
from urllib.parse import urlsplit

from asr_eval import __version__
from asr_eval.config import RemoteFile
from asr_eval.diskspace import DEFAULT_GUARD, DiskSpaceError, SpaceGuard

CHUNK = 1 << 20
USER_AGENT = f"asr-eval/{__version__} (multilingual ASR evaluation harness)"
MDC_SITE = "https://mozilladatacollective.com"

Log = Callable[[str], None]
FLOOR_EVERY_BYTES = 1 << 30  # how often long downloads re-check free space
# Write errors that mean the disk, not the network, failed: never retry these.
DISK_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.EROFS})


class DownloadError(RuntimeError):
    """A download failed or didn't verify."""


class DataAccessError(RuntimeError):
    """The provider refused access. The message says what to do."""


def _disk_error(exc: OSError, name: str) -> DiskSpaceError:
    return DiskSpaceError(
        f"{name}: writing failed ({exc.strerror or exc}). The disk is full or failing: free"
        " some space on the drive that holds the data (on WSL, C:), then rerun; the"
        " download resumes where it stopped"
    )


@dataclass
class HttpResponse:
    status: int
    headers: Mapping[str, str]  # lowercase names
    body: BinaryIO


class Http(Protocol):
    def get(self, url: str, headers: Mapping[str, str]) -> AbstractContextManager[HttpResponse]: ...

    def post(self, url: str, headers: Mapping[str, str]) -> tuple[int, Mapping[str, str], bytes]:
        """An empty-body POST; returns status, lowercase headers and the response body."""
        ...


class UrllibHttp:
    """The real `Http`, on the standard library."""

    def __init__(self, timeout_s: float = 60.0) -> None:
        self.timeout_s = timeout_s

    def _open(self, request: urllib.request.Request) -> HTTPResponse:
        try:
            return urllib.request.urlopen(request, timeout=self.timeout_s)
        except urllib.error.HTTPError as error:
            return error  # type: ignore[return-value]  # a readable response with a status

    @staticmethod
    def get_request(url: str, headers: Mapping[str, str]) -> urllib.request.Request:
        """A GET whose Authorization header, if any, stays with the first host.

        urllib copies ordinary headers onto the request it makes after a redirect, which
        would hand a token to whatever host the redirect names. An "unredirected" header
        is sent to the original host only.
        """
        plain = {name: value for name, value in headers.items() if name.lower() != "authorization"}
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **plain})
        for name, value in headers.items():
            if name.lower() == "authorization":
                request.add_unredirected_header("Authorization", value)
        return request

    @contextmanager
    def get(self, url: str, headers: Mapping[str, str]) -> Iterator[HttpResponse]:
        response = self._open(self.get_request(url, headers))
        with response:
            yield HttpResponse(
                status=response.status,
                headers={name.lower(): value for name, value in response.headers.items()},
                body=response,
            )

    def post(self, url: str, headers: Mapping[str, str]) -> tuple[int, Mapping[str, str], bytes]:
        request = self.get_request(url, headers)  # Authorization stays with the first host
        request.data = b""
        request.method = "POST"
        with self._open(request) as response:
            lowered = {name.lower(): value for name, value in response.headers.items()}
            return response.status, lowered, response.read()


# --- Digests ----------------------------------------------------------------------------


def file_digest(path: Path, algorithm: str) -> str:
    """`algorithm:hex` for sha256, md5, or git-sha1 (the git blob ID Hugging Face shows)."""
    if algorithm == "git-sha1":
        hasher = hashlib.sha1(usedforsecurity=False)
        hasher.update(f"blob {path.stat().st_size}\0".encode())
    else:
        hasher = hashlib.new(algorithm, usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(8 * CHUNK):
            hasher.update(chunk)
    return f"{algorithm}:{hasher.hexdigest()}"


def marker_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".verified")


def part_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part")


def is_verified(dest: Path, remote: RemoteFile) -> bool:
    """True once a download has been checked; a later run then skips re-hashing it."""
    marker = marker_path(dest)
    return (
        dest.is_file()
        and dest.stat().st_size == remote.size
        and marker.is_file()
        and marker.read_text().strip() == remote.digest
    )


def verify(path: Path, remote: RemoteFile) -> str | None:
    """Why a file doesn't match its pin, or None."""
    size = path.stat().st_size
    if size != remote.size:
        return f"size {size:,} bytes, expected {remote.size:,}"
    actual = file_digest(path, remote.digest.split(":", 1)[0])
    if actual != remote.digest:
        return f"digest {actual}, expected {remote.digest}"
    return None


# --- URL sources ------------------------------------------------------------------------


class UrlSource(Protocol):
    def url(self) -> str: ...

    def next(self, reason: str) -> bool:
        """Switch to another URL after an HTTP error. False when there is none left."""
        ...


class Mirrors:
    """Fixed URLs tried in order, such as OpenSLR's mirrors."""

    def __init__(self, urls: Sequence[str]) -> None:
        self._urls = list(urls)
        self._index = 0

    def url(self) -> str:
        return self._urls[self._index]

    def next(self, reason: str) -> bool:
        self._index += 1
        return self._index < len(self._urls)


def host_of(url: str) -> str:
    return urlsplit(url).netloc or "?"


def hf_url(repo_id: str, revision: str, path: str, *, model: bool = False) -> str:
    """A Hugging Face file at a pinned commit: a dataset's, or with `model` a model's.
    Public files need no token; the URL redirects to a CDN that serves Range requests, so
    the normal resumable download works."""
    kind = "" if model else "datasets/"
    return f"https://huggingface.co/{kind}{repo_id}/resolve/{revision}/{path}"


def hf_access_help(repo_id: str, reason: str) -> str:
    """What to do when Hugging Face refuses a gated dataset."""
    return (
        f"Hugging Face refused {repo_id} ({reason}). It is a gated dataset: sign in at"
        f" https://huggingface.co/datasets/{repo_id} with the account that owns HF_TOKEN and"
        " accept its access conditions. A fine-grained token also needs 'Read access to"
        " contents of all public gated repos you can access'. Then rerun"
    )


def hf_token(repo_id: str, environ: Mapping[str, str]) -> str:
    """HF_TOKEN for a gated repo, or a `DataAccessError` that says how to set it."""
    token = environ.get("HF_TOKEN", "").strip()
    if not token:
        raise DataAccessError(
            f"HF_TOKEN isn't set, and {repo_id} is a gated dataset. Create a read token at"
            " https://huggingface.co/settings/tokens, put it in .env, and accept the access"
            f" conditions at https://huggingface.co/datasets/{repo_id}"
        )
    return token


class GatedHf:
    """One URL of a gated Hugging Face repo. A 401 or 403 means access isn't set up, so it
    raises a `DataAccessError` that says what to do instead of reporting a failed mirror."""

    def __init__(self, url: str, repo_id: str) -> None:
        self._url = url
        self._repo_id = repo_id

    def url(self) -> str:
        return self._url

    def next(self, reason: str) -> bool:
        if reason.startswith(("HTTP 401", "HTTP 403")):
            raise DataAccessError(hf_access_help(self._repo_id, reason))
        return False


def _gb(n_bytes: float) -> str:
    return f"{n_bytes / 1e9:.2f} GB"


@dataclass
class _Progress:
    log: Log
    name: str
    total: int
    every_s: float
    started: float
    start_bytes: int
    last: float

    def update(self, done: int, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last < self.every_s:
            return
        self.last = now
        rate = (done - self.start_bytes) / max(now - self.started, 1e-9)
        eta = (self.total - done) / rate / 60 if rate > 0 else float("inf")
        self.log(
            f"{self.name}: {_gb(done)} of {_gb(self.total)} ({100 * done / self.total:.1f}%),"
            f" {rate / 1e6:.1f} MB/s, about {eta:.0f} min left"
        )


def _fetch(
    name: str,
    part: Path,
    offset: int,
    urls: UrlSource,
    http: Http,
    progress: _Progress,
    log: Log,
    guard: SpaceGuard,
    floor_every: int,
    bearer: str | None = None,
) -> tuple[int, str | None]:
    """One request from `offset`, appended to `part`.

    Returns the bytes written and the problem, if any. The problem is None when the request
    failed but `urls` moved on to another URL, which is tried at once.
    """
    url = urls.url()
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    written = since_floor = 0
    try:
        with http.get(url, headers) as response:
            if response.status == 416 and offset:
                log(f"{name}: server refused the resume (416); starting over")
                part.unlink()
                return 0, "resume refused"
            if response.status not in (200, 206):
                reason = f"HTTP {response.status} from {host_of(url)}"
                if not urls.next(reason):
                    raise DownloadError(f"{name}: {reason}, and no other URL to try")
                log(f"{name}: {reason}; trying {host_of(urls.url())}")
                return 0, None
            if response.status == 200 and offset:
                log(f"{name}: server ignored the Range request; starting over")
                offset = 0
            with part.open("ab" if offset else "wb") as out:
                while chunk := response.body.read(CHUNK):
                    if offset + written + len(chunk) > progress.total:
                        raise DownloadError(
                            f"{name}: the server sent more than the pinned {progress.total:,}"
                            " bytes; the pin or the source is wrong"
                        )
                    out.write(chunk)
                    written += len(chunk)
                    since_floor += len(chunk)
                    progress.update(offset + written)
                    if since_floor >= floor_every:
                        since_floor = 0
                        guard.floor(part.parent, f"downloading {name}")
    except OSError as exc:
        if exc.errno in DISK_ERRNOS:
            raise _disk_error(exc, name) from exc
        return written, f"connection problem ({exc.__class__.__name__}: {exc})"
    except HTTPException as exc:
        return written, f"connection problem ({exc.__class__.__name__}: {exc})"
    return written, "the server sent no data"


def download(
    dest: Path,
    remote: RemoteFile,
    urls: UrlSource,
    *,
    http: Http,
    log: Log = print,
    retries: int = 8,
    progress_every_s: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    guard: SpaceGuard = DEFAULT_GUARD,
    floor_every_bytes: int = FLOOR_EVERY_BYTES,
    bearer: str | None = None,
) -> Path:
    """Fetch `remote` to `dest` (resuming a `.part` file), verify it, and mark it verified.

    `bearer` is a token for the URL's own host (a gated Hugging Face repo). It is sent as an
    Authorization header that doesn't follow redirects, and it is never logged.
    """
    if is_verified(dest, remote):
        log(f"{dest.name}: already downloaded and verified")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise DownloadError(
            f"{dest} exists but isn't marked verified; delete it (or rename it to"
            f" {part_path(dest).name} to resume) and rerun"
        )
    part = part_path(dest)
    now = time.monotonic()
    start = part.stat().st_size if part.exists() else 0
    log(guard.require(max(remote.size - start, 0), dest.parent, f"downloading {dest.name}"))
    progress = _Progress(log, dest.name, remote.size, progress_every_s, now, start, now)
    stalls = 0  # attempts in a row that added no bytes
    while True:
        offset = part.stat().st_size if part.exists() else 0
        if offset > remote.size:
            log(f"{dest.name}: partial file is larger than expected; starting over")
            part.unlink()
            offset = 0
        if offset == remote.size:
            break
        written, error = _fetch(
            dest.name, part, offset, urls, http, progress, log, guard, floor_every_bytes, bearer
        )
        if written or error is None:  # progress, or a fresh URL to try
            stalls = 0 if written else stalls
            continue
        stalls += 1
        if stalls > retries:
            raise DownloadError(f"{dest.name}: no progress after {retries} retries ({error})")
        wait_s = min(2.0**stalls, 60.0)
        log(f"{dest.name}: {error}; retrying in {wait_s:.0f} s")
        sleep(wait_s)
    progress.update(remote.size, force=True)
    log(f"{dest.name}: verifying {remote.digest.split(':', 1)[0]}")
    problem = verify(part, remote)
    if problem:
        part.unlink()
        raise DownloadError(f"{dest.name}: {problem}; deleted the partial file, rerun to retry")
    os.replace(part, dest)
    marker_path(dest).write_text(remote.digest + "\n")
    log(f"{dest.name}: done and verified")
    return dest


# --- Parallel chunked downloads ---------------------------------------------------------


def chunk_dir(dest: Path) -> Path:
    return dest.with_name(dest.name + ".chunks")


def download_parallel(
    dest: Path,
    remote: RemoteFile,
    mirrors: Sequence[str],
    *,
    http: Http,
    log: Log = print,
    workers: int = 12,
    chunk_bytes: int = 16 << 20,
    retries: int = 8,
    progress_every_s: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    guard: SpaceGuard = DEFAULT_GUARD,
    floor_every_bytes: int = FLOOR_EVERY_BYTES,
) -> Path:
    """Fetch `remote` as byte-range chunks, several at once, spread over `mirrors`.

    This is for servers that throttle each connection (the OpenSLR mirrors). Each chunk is
    its own resumable file in `<name>.chunks/`, so a crash loses at most a little of each
    chunk in flight. When every chunk is complete, they are joined into `<name>.part`,
    verified like any download, and renamed into place.
    """
    if is_verified(dest, remote):
        log(f"{dest.name}: already downloaded and verified")
        return dest
    if dest.exists():
        raise DownloadError(f"{dest} exists but isn't marked verified; delete it and rerun")
    folder = chunk_dir(dest)
    folder.mkdir(parents=True, exist_ok=True)
    spans = [
        (i, start, min(start + chunk_bytes, remote.size))
        for i, start in enumerate(range(0, remote.size, chunk_bytes))
    ]

    def have(i: int) -> int:
        path = folder / f"{i:06d}"
        return path.stat().st_size if path.exists() else 0

    lock = threading.Lock()
    stop = threading.Event()  # set when one chunk fails, so the others stop too
    started = time.monotonic()
    done = [sum(have(i) for i, _, _ in spans)]
    first_done = done[0]
    last_log = [started]
    since_floor = [0]
    # The chunks still to fetch, plus one joined copy of the whole file.
    need = remote.size - done[0] + remote.size
    log(guard.require(need, dest.parent, f"downloading {dest.name} (chunks, then one join)"))

    def fetch(i: int, start: int, end: int) -> None:
        path = folder / f"{i:06d}"
        failures = 0
        mirror = i % len(mirrors)
        while (got := have(i)) < end - start:
            if stop.is_set():
                return
            url = f"{mirrors[mirror].rstrip('/')}/{remote.path}"
            problem = None
            try:
                headers = {"Range": f"bytes={start + got}-{end - 1}"}
                with http.get(url, headers) as response:
                    if response.status != 206:
                        problem = f"HTTP {response.status} from {host_of(url)}"
                    else:
                        position = got
                        with path.open("ab") as out:
                            while chunk := response.body.read(CHUNK):
                                if stop.is_set():
                                    return
                                position += len(chunk)
                                if position > end - start:
                                    raise DownloadError(f"{dest.name}: a range overran its end")
                                out.write(chunk)
                                with lock:
                                    done[0] += len(chunk)
                                    since_floor[0] += len(chunk)
                                    if since_floor[0] >= floor_every_bytes:
                                        since_floor[0] = 0
                                        guard.floor(folder, f"downloading {dest.name}")
                                    now = time.monotonic()
                                    if now - last_log[0] >= progress_every_s:
                                        last_log[0] = now
                                        rate = (done[0] - first_done) / (now - started)
                                        left = (remote.size - done[0]) / rate / 60 if rate else 0
                                        log(
                                            f"{dest.name}: {_gb(done[0])} of {_gb(remote.size)},"
                                            f" {rate / 1e6:.2f} MB/s, about {left:.0f} min left"
                                        )
            except OSError as exc:
                if exc.errno in DISK_ERRNOS:
                    raise _disk_error(exc, dest.name) from exc
                problem = f"{exc.__class__.__name__} from {host_of(url)}"
            except HTTPException as exc:
                problem = f"{exc.__class__.__name__} from {host_of(url)}"
            if problem is None and have(i) > got:
                failures = 0
                continue
            failures += 1
            if failures > retries:
                raise DownloadError(f"{dest.name}: chunk {i} failed {retries} times ({problem})")
            mirror = (mirror + 1) % len(mirrors)  # try the next mirror at once
            if failures % len(mirrors) == 0:  # every mirror failed in a row: back off
                sleep(min(2.0 ** (failures // len(mirrors)), 60.0))

    todo = [span for span in spans if have(span[0]) < span[2] - span[1]]
    log(
        f"{dest.name}: {len(spans) - len(todo)} of {len(spans)} chunks done; fetching"
        f" {len(todo)} with {workers} connections over {len(mirrors)} mirrors"
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, *span) for span in todo]
        try:
            for future in futures:
                future.result()
        except BaseException:
            stop.set()
            for future in futures:
                future.cancel()
            raise
    log(guard.require(remote.size, dest.parent, f"joining {dest.name}"))
    part = part_path(dest)
    with part.open("wb") as out:
        for i, _, _ in spans:
            with (folder / f"{i:06d}").open("rb") as handle:
                while block := handle.read(8 * CHUNK):
                    out.write(block)
    log(f"{dest.name}: joined {len(spans)} chunks; verifying {remote.digest.split(':', 1)[0]}")
    problem = verify(part, remote)
    if problem:
        part.unlink()
        shutil.rmtree(folder)
        raise DownloadError(f"{dest.name}: {problem}; deleted the chunks, rerun to retry")
    os.replace(part, dest)
    marker_path(dest).write_text(remote.digest + "\n")
    shutil.rmtree(folder)
    log(f"{dest.name}: done and verified")
    return dest


# --- Mozilla Data Collective ------------------------------------------------------------


@dataclass(frozen=True)
class MdcTicket:
    """One MDC download session: a short-lived presigned URL plus the archive's details."""

    url: str
    size: int
    sha256: str | None
    filename: str
    expires_at: str


def mdc_ticket(
    api_url: str,
    dataset_id: str,
    api_key: str,
    *,
    http: Http,
    log: Log = print,
    sleep: Callable[[float], None] = time.sleep,
    max_wait_s: float = 300.0,
) -> MdcTicket:
    """Ask MDC for a download URL (`POST /datasets/{id}/download`). Each call is a new session."""
    if not api_key.strip():
        raise DataAccessError(
            f"MDC_API_KEY isn't set. Create a key at {MDC_SITE}/profile/credentials and put it"
            " in .env"
        )
    page = f"{MDC_SITE}/datasets/{dataset_id}"
    url = f"{api_url.rstrip('/')}/datasets/{dataset_id}/download"
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    for _ in range(3):
        status, response_headers, body = http.post(url, headers)
        if status != 429:
            break
        retry_after = response_headers.get("retry-after", "60")
        wait_s = float(retry_after) if retry_after.isdigit() else 60.0
        if wait_s > max_wait_s:
            raise DataAccessError(
                f"MDC's download quota is used up (429; retry after {wait_s:.0f} s). Rerun later;"
                " the download resumes where it stopped"
            )
        log(f"MDC rate limit (429); waiting {wait_s:.0f} s")
        sleep(wait_s)
    else:
        raise DataAccessError("MDC kept answering 429 (rate limited). Rerun in a few minutes")
    if status == 401:
        raise DataAccessError(
            f"MDC rejected MDC_API_KEY (401). Create a new key at {MDC_SITE}/profile/credentials"
            " and put it in .env"
        )
    if status == 403:
        raise DataAccessError(
            f"MDC refused the download (403). Sign in at {MDC_SITE}, complete your profile, and"
            f" accept this dataset's terms at {page}; then rerun"
        )
    if status in (404, 410):
        raise DataAccessError(
            f"MDC has no dataset {dataset_id} (HTTP {status}). Older Common Voice versions are"
            " made private when a new one is released; ask commonvoice@mozilla.com for this one"
        )
    if status != 200:
        detail = body[:200].decode("utf-8", "replace").replace(api_key, "***")
        raise DataAccessError(f"MDC download request failed with HTTP {status}: {detail}")
    data = json.loads(body)
    return MdcTicket(
        url=data["downloadUrl"],
        size=int(data["sizeBytes"]),
        sha256=data.get("checksum"),
        filename=data["filename"],
        expires_at=str(data.get("expiresAt", "")),
    )


class MdcUrls:
    """Presigned MDC URLs: the first ticket's, then a fresh one each time storage refuses."""

    def __init__(
        self, first: MdcTicket, renew: Callable[[], MdcTicket], max_renewals: int = 5
    ) -> None:
        self._ticket = first
        self._renew = renew
        self._left = max_renewals

    def url(self) -> str:
        return self._ticket.url

    def next(self, reason: str) -> bool:
        if self._left <= 0:
            return False
        self._left -= 1
        self._ticket = self._renew()
        return True


def check_ticket(ticket: MdcTicket, remote: RemoteFile) -> None:
    """The archive MDC offers must be the one configs/slices.yaml pins."""
    problems = []
    if ticket.filename != remote.path:
        problems.append(f"file {ticket.filename!r}, pinned {remote.path!r}")
    if ticket.size != remote.size:
        problems.append(f"size {ticket.size:,}, pinned {remote.size:,}")
    if ticket.sha256 and f"sha256:{ticket.sha256}" != remote.digest:
        problems.append(f"sha256 {ticket.sha256}, pinned {remote.digest}")
    if problems:
        raise DownloadError(
            "MDC offers a different archive than the pinned one: " + "; ".join(problems)
        )
