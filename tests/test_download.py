"""Resumable verified downloads and the MDC call, against a fake server (no network)."""

import hashlib
import io
import json
from contextlib import contextmanager

import pytest

from asr_eval.config import RemoteFile
from asr_eval.data.download import (
    DataAccessError,
    DownloadError,
    HttpResponse,
    MdcTicket,
    MdcUrls,
    Mirrors,
    check_ticket,
    chunk_dir,
    download,
    download_parallel,
    file_digest,
    is_verified,
    marker_path,
    mdc_ticket,
    part_path,
)

CONTENT = bytes(range(256)) * 40  # 10,240 bytes
SECRET_KEY = "mdc_SENTINEL_api_key_9f2e"
PRESIGNED = "https://storage.example/archive.tar.gz?X-Amz-Signature=SENTINELsig"


def pin(content=CONTENT, algorithm="sha256"):
    hasher = hashlib.new(algorithm)
    hasher.update(content)
    return RemoteFile(
        path="x.tar.gz", size=len(content), digest=f"{algorithm}:{hasher.hexdigest()}"
    )


class Reader:
    """A response body that returns small pieces and can drop the connection."""

    def __init__(self, data, drop_after=None, piece=1000):
        self.data, self.pos, self.drop_after, self.piece = data, 0, drop_after, piece

    def read(self, n):
        if self.drop_after is not None and self.pos >= self.drop_after:
            raise ConnectionResetError("connection reset by peer")
        end = min(self.pos + min(n, self.piece), len(self.data))
        if self.drop_after is not None:
            end = min(end, self.drop_after)
        chunk = self.data[self.pos : end]
        self.pos = end
        return chunk


class FakeServer:
    def __init__(self, content=CONTENT, *, ignore_range=False, drops=(), status_for=None):
        self.content = content
        self.ignore_range = ignore_range
        self.drops = list(drops)  # per request: drop after this many bytes (None: never)
        self.status_for = status_for or {}
        self.requests = []

    @contextmanager
    def get(self, url, headers):
        self.requests.append((url, dict(headers)))
        if url in self.status_for:
            yield HttpResponse(self.status_for[url], {}, io.BytesIO(b""))
            return
        start, end, status = 0, len(self.content), 200
        if "Range" in headers and not self.ignore_range:
            first, _, last = headers["Range"].removeprefix("bytes=").partition("-")
            start, status = int(first), 206
            end = int(last) + 1 if last else len(self.content)
        drop = self.drops.pop(0) if self.drops else None
        yield HttpResponse(status, {}, Reader(self.content[start:end], drop))


def run(tmp_path, server, remote=None, urls=None, **kwargs):
    lines = []
    dest = tmp_path / "x.tar.gz"
    download(
        dest,
        remote or pin(),
        urls or Mirrors(["https://a.example/x.tar.gz"]),
        http=server,
        log=lines.append,
        sleep=lambda s: None,
        **kwargs,
    )
    return dest, lines


def test_fresh_download_is_verified_and_marked(tmp_path):
    dest, _ = run(tmp_path, FakeServer())
    assert dest.read_bytes() == CONTENT
    assert is_verified(dest, pin())
    assert not part_path(dest).exists()
    assert marker_path(dest).read_text().strip() == pin().digest


def test_resume_sends_a_range_request(tmp_path):
    part_path(tmp_path / "x.tar.gz").write_bytes(CONTENT[:3000])
    server = FakeServer()
    dest, _ = run(tmp_path, server)
    assert dest.read_bytes() == CONTENT
    assert server.requests[0][1] == {"Range": "bytes=3000-"}


def test_a_200_on_resume_starts_over_instead_of_appending(tmp_path):
    part_path(tmp_path / "x.tar.gz").write_bytes(CONTENT[:3000])
    dest, lines = run(tmp_path, FakeServer(ignore_range=True))
    assert dest.read_bytes() == CONTENT
    assert any("ignored the Range request" in line for line in lines)


def test_dropped_connections_resume(tmp_path):
    server = FakeServer(drops=[2500, 2500, None])
    dest, _ = run(tmp_path, server)
    assert dest.read_bytes() == CONTENT
    assert [headers.get("Range") for _, headers in server.requests] == [
        None,
        "bytes=2500-",
        "bytes=5000-",
    ]


def test_no_progress_gives_up(tmp_path):
    with pytest.raises(DownloadError, match="no progress after 3 retries"):
        run(tmp_path, FakeServer(drops=[0] * 10), retries=3)


def test_a_short_source_gives_up(tmp_path):
    # The server's file is shorter than the pin: resuming past its end yields nothing.
    remote = RemoteFile(path="x.tar.gz", size=len(CONTENT) + 10, digest=pin().digest)
    with pytest.raises(DownloadError, match="no progress"):
        run(tmp_path, FakeServer(), remote=remote, retries=2)


def test_a_long_source_is_rejected(tmp_path):
    remote = RemoteFile(path="x.tar.gz", size=len(CONTENT) - 10, digest=pin().digest)
    with pytest.raises(DownloadError, match="more than the pinned"):
        run(tmp_path, FakeServer(), remote=remote)


def test_digest_mismatch_deletes_the_partial_file(tmp_path):
    bad = bytes(reversed(CONTENT))
    with pytest.raises(DownloadError, match="digest"):
        run(tmp_path, FakeServer(content=bad))
    assert list(tmp_path.iterdir()) == []


def test_verified_download_makes_no_requests(tmp_path):
    run(tmp_path, FakeServer())
    server = FakeServer()
    _, lines = run(tmp_path, server)
    assert server.requests == []
    assert lines == ["x.tar.gz: already downloaded and verified"]


def test_unverified_existing_file_is_not_overwritten(tmp_path):
    (tmp_path / "x.tar.gz").write_bytes(b"something")
    with pytest.raises(DownloadError, match="isn't marked verified"):
        run(tmp_path, FakeServer())


def test_mirror_fallback(tmp_path):
    urls = Mirrors(["https://down.example/x", "https://up.example/x"])
    server = FakeServer(status_for={"https://down.example/x": 404})
    dest, lines = run(tmp_path, server, urls=urls)
    assert dest.read_bytes() == CONTENT
    assert any("HTTP 404 from down.example; trying up.example" in line for line in lines)


def test_all_mirrors_failing_is_an_error(tmp_path):
    urls = Mirrors(["https://a.example/x", "https://b.example/x"])
    server = FakeServer(status_for={"https://a.example/x": 503, "https://b.example/x": 404})
    with pytest.raises(DownloadError, match="no other URL"):
        run(tmp_path, server, urls=urls)


def ticket(url):
    return MdcTicket(url=url, size=len(CONTENT), sha256=None, filename="x.tar.gz", expires_at="")


def test_expired_presigned_url_is_renewed_and_never_logged(tmp_path):
    fresh = "https://storage.example/archive.tar.gz?X-Amz-Signature=FRESHsig"
    renewals = []
    urls = MdcUrls(ticket(PRESIGNED), renew=lambda: renewals.append(1) or ticket(fresh))
    server = FakeServer(status_for={PRESIGNED: 403})
    dest, lines = run(tmp_path, server, urls=urls)
    assert dest.read_bytes() == CONTENT
    assert renewals == [1]
    assert not any("Signature" in line for line in lines)


@pytest.mark.parametrize(
    ("content", "digest"),
    [
        # `git hash-object` of "hello\n"
        (b"hello\n", "git-sha1:ce013625030ba8dba906f756967f9e9ca394464a"),
        (b"abc", "md5:900150983cd24fb0d6963f7d28e17f72"),
        (b"abc", "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    ],
)
def test_file_digest_vectors(tmp_path, content, digest):
    path = tmp_path / "f"
    path.write_bytes(content)
    assert file_digest(path, digest.split(":")[0]) == digest


# --- MDC --------------------------------------------------------------------------------


class FakeApi:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, headers):
        self.calls.append((url, dict(headers)))
        return self.responses.pop(0)


OK_BODY = json.dumps(
    {
        "downloadUrl": PRESIGNED,
        "sizeBytes": "51943162413",
        "checksum": "ab" * 32,
        "filename": "cv.tar.gz",
        "expiresAt": "2026-11-10T00:00:00Z",
        "downloadToken": "dlt_x",
    }
).encode()


def call(api, key=SECRET_KEY, **kwargs):
    return mdc_ticket(
        "https://mdc.example/api", "cmu5abc123", key, http=api, sleep=lambda s: None, **kwargs
    )


def test_mdc_ticket_parses_the_session():
    api = FakeApi((200, {}, OK_BODY))
    result = call(api)
    assert result == MdcTicket(
        url=PRESIGNED,
        size=51943162413,
        sha256="ab" * 32,
        filename="cv.tar.gz",
        expires_at="2026-11-10T00:00:00Z",
    )
    url, headers = api.calls[0]
    assert url == "https://mdc.example/api/datasets/cmu5abc123/download"
    assert headers["Authorization"] == f"Bearer {SECRET_KEY}"


@pytest.mark.parametrize(
    ("status", "advice"),
    [
        (401, "profile/credentials"),
        (
            403,
            "accept this dataset's terms at https://mozilladatacollective.com/datasets/cmu5abc123",
        ),
        (404, "commonvoice@mozilla.com"),
        (410, "commonvoice@mozilla.com"),
    ],
)
def test_mdc_errors_say_what_to_do_without_the_key(status, advice):
    with pytest.raises(DataAccessError) as info:
        call(FakeApi((status, {}, b'{"error": "nope"}')))
    assert advice in str(info.value)
    assert SECRET_KEY not in str(info.value)


def test_mdc_other_errors_redact_the_key():
    body = f'{{"error": "bad header Bearer {SECRET_KEY}"}}'.encode()
    with pytest.raises(DataAccessError, match="HTTP 500") as info:
        call(FakeApi((500, {}, body)))
    assert SECRET_KEY not in str(info.value)


def test_mdc_rate_limit_waits_then_retries():
    waits = []
    api = FakeApi((429, {"retry-after": "5"}, b""), (200, {}, OK_BODY))
    result = mdc_ticket(
        "https://mdc.example/api", "cmu5abc123", SECRET_KEY, http=api, sleep=waits.append
    )
    assert result.size == 51943162413
    assert waits == [5.0]


def test_mdc_daily_quota_is_an_error():
    with pytest.raises(DataAccessError, match="quota"):
        call(FakeApi((429, {"retry-after": "86400"}, b"")))


def test_mdc_needs_a_key():
    with pytest.raises(DataAccessError, match="MDC_API_KEY isn't set"):
        call(FakeApi(), key="  ")


def test_check_ticket_rejects_a_different_archive():
    remote = RemoteFile(path="cv.tar.gz", size=10, digest="sha256:" + "cd" * 32)
    offered = MdcTicket(url="u", size=11, sha256="ab" * 32, filename="cv.tar.gz", expires_at="")
    with pytest.raises(DownloadError, match="size 11, pinned 10; sha256"):
        check_ticket(offered, remote)
    check_ticket(MdcTicket("u", 10, "cd" * 32, "cv.tar.gz", ""), remote)


# --- Parallel chunked downloads ---------------------------------------------------------

MIRRORS = ["https://a.example/61", "https://b.example/61"]


def run_parallel(tmp_path, server, remote=None, **kwargs):
    lines = []
    dest = tmp_path / "x.tar.gz"
    download_parallel(
        dest,
        remote or pin(),
        MIRRORS,
        http=server,
        log=lines.append,
        workers=3,
        chunk_bytes=1000,
        sleep=lambda s: None,
        **kwargs,
    )
    return dest, lines


def test_parallel_download_joins_chunks_in_order(tmp_path):
    server = FakeServer()
    dest, _ = run_parallel(tmp_path, server)
    assert dest.read_bytes() == CONTENT
    assert is_verified(dest, pin())
    assert not chunk_dir(dest).exists()
    ranges = sorted(h["Range"] for _, h in server.requests)
    assert len(ranges) == 11  # 10,240 bytes in 1,000-byte chunks
    assert "bytes=10000-10239" in ranges
    assert {url.split("/")[2] for url, _ in server.requests} == {"a.example", "b.example"}


def test_parallel_download_resumes_finished_and_partial_chunks(tmp_path):
    folder = chunk_dir(tmp_path / "x.tar.gz")
    folder.mkdir()
    (folder / "000000").write_bytes(CONTENT[:1000])  # complete
    (folder / "000001").write_bytes(CONTENT[1000:1400])  # partial
    server = FakeServer()
    dest, _ = run_parallel(tmp_path, server)
    assert dest.read_bytes() == CONTENT
    ranges = {h["Range"] for _, h in server.requests}
    assert "bytes=0-999" not in ranges
    assert "bytes=1400-1999" in ranges


def test_parallel_download_moves_to_another_mirror(tmp_path):
    server = FakeServer(status_for={"https://a.example/61/x.tar.gz": 404})
    dest, _ = run_parallel(tmp_path, server)
    assert dest.read_bytes() == CONTENT


def test_parallel_download_needs_range_support(tmp_path):
    with pytest.raises(DownloadError, match="failed 2 times"):
        run_parallel(tmp_path, FakeServer(ignore_range=True), retries=2)


def test_parallel_download_rejects_a_bad_digest(tmp_path):
    with pytest.raises(DownloadError, match="digest"):
        run_parallel(tmp_path, FakeServer(content=bytes(reversed(CONTENT))))
    assert list(tmp_path.iterdir()) == []


# --- Disk space -------------------------------------------------------------------------

from asr_eval.diskspace import GB, DiskSpaceError, SpaceGuard  # noqa: E402


def fixed_guard(free_bytes):
    return SpaceGuard(free=lambda path: (free_bytes, "/mnt/c"))


def test_download_checks_space_before_any_request(tmp_path):
    server = FakeServer()
    with pytest.raises(DiskSpaceError, match="under the 20 GB reserve"):
        run(tmp_path, server, guard=fixed_guard(20 * GB))  # 10 KB more would cross it
    assert server.requests == []


def test_download_stops_when_space_runs_low_midway(tmp_path):
    readings = iter([100 * GB, 1 * GB])  # plenty at the start, then nearly full
    guard = SpaceGuard(free=lambda path: (next(readings), "/mnt/c"))
    with pytest.raises(DiskSpaceError, match=r"stopped with 1\.0 GB free"):
        run(tmp_path, FakeServer(), guard=guard, floor_every_bytes=2000)
    assert part_path(tmp_path / "x.tar.gz").exists()  # kept: the download can resume


class FullDisk:
    def read(self, n):
        raise OSError(28, "No space left on device")


def test_disk_write_errors_are_not_retried_as_network_problems(tmp_path):
    class Server(FakeServer):
        @contextmanager
        def get(self, url, headers):
            self.requests.append((url, dict(headers)))
            yield HttpResponse(200, {}, FullDisk())

    server = Server()
    with pytest.raises(DiskSpaceError, match="writing failed"):
        run(tmp_path, server)
    assert len(server.requests) == 1


def test_parallel_download_checks_space_for_chunks_and_the_join(tmp_path):
    # 10,240 bytes of chunks plus a 10,240-byte joined copy must fit above the reserve.
    with pytest.raises(DiskSpaceError):
        run_parallel(tmp_path, FakeServer(), guard=fixed_guard(20 * GB + 15_000))
    run_parallel(tmp_path, FakeServer(), guard=fixed_guard(20 * GB + 25_000))


def test_parallel_download_stops_every_connection_on_a_disk_error(tmp_path):
    class Server(FakeServer):
        @contextmanager
        def get(self, url, headers):
            self.requests.append((url, dict(headers)))
            yield HttpResponse(206, {}, FullDisk())

    server = Server()
    with pytest.raises(DiskSpaceError, match="writing failed"):
        run_parallel(tmp_path, server)
    assert len(server.requests) <= 11  # no retries after the first disk error
