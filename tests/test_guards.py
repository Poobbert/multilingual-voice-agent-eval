"""The conftest guards block the network and hide the GPU.

Each target below is harmless even if its guard failed: 192.0.2.1 is TEST-NET-1 (RFC 5737,
never routable), .invalid never resolves (RFC 2606), and port 9 is loopback's discard port.
"""

import os
import socket

import pytest

BLOCKED = "must not use the network"


def test_create_connection_is_blocked():
    with pytest.raises(RuntimeError, match=BLOCKED):
        socket.create_connection(("192.0.2.1", 80), timeout=1)


@pytest.mark.parametrize("method", ["connect", "connect_ex"])
def test_tcp_connects_are_blocked(method):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        with pytest.raises(RuntimeError, match=BLOCKED):
            getattr(sock, method)(("192.0.2.1", 80))


@pytest.mark.parametrize(
    "send",
    [
        lambda sock: sock.sendto(b"x", ("127.0.0.1", 9)),
        lambda sock: sock.sendmsg([b"x"], [], 0, ("127.0.0.1", 9)),
    ],
    ids=["sendto", "sendmsg"],
)
def test_udp_sends_are_blocked(send):
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
        pytest.raises(RuntimeError, match=BLOCKED),
    ):
        send(sock)


@pytest.mark.parametrize(
    ("lookup", "args"),
    [
        ("getaddrinfo", ("example.invalid", 443)),
        ("gethostbyname", ("example.invalid",)),
        ("gethostbyname_ex", ("example.invalid",)),
        ("gethostbyaddr", ("192.0.2.1",)),
    ],
)
def test_dns_lookups_are_blocked(lookup, args):
    # Looked up by name inside the test: the guard patches the socket module per test.
    with pytest.raises(RuntimeError, match=BLOCKED):
        getattr(socket, lookup)(*args)


def test_numeric_loopback_lookups_still_work():
    assert socket.getaddrinfo("127.0.0.1", 80, flags=socket.AI_NUMERICHOST)


def test_unix_sockets_still_work(tmp_path):
    path = str(tmp_path / "s.sock")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(path)
        server.listen(1)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(path)
            conn, _ = server.accept()
            with conn:
                client.sendall(b"ok")
                assert conn.recv(2) == b"ok"


def test_gpu_is_hidden():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


@pytest.mark.parametrize("name", ["HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"])
def test_hugging_face_libraries_run_offline(name):
    assert os.environ[name] == "1"


def test_a_process_started_by_a_test_does_not_read_the_repo_env_file():
    # The CLI loads the env file when it starts. A test that starts the CLI as a process
    # would otherwise hand it the real keys.
    import subprocess
    import sys

    code = (
        "from asr_eval import settings\n"
        "from asr_eval.cli import app\n"
        "print(settings.ENV_FILE)\n"
        "print(settings.ENV_FILE == settings.PROJECT_ROOT / '.env')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["/nonexistent/asr-eval-tests/.env", "False"]
