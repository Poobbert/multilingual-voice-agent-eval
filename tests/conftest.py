"""Guards for every test: tests never touch the GPU or the network.

- No GPU: CUDA_VISIBLE_DEVICES is empty before anything imports torch.
- No network from Python code: IPv4/IPv6 connects and sends raise, and so do DNS lookups
  of anything but loopback. Unix sockets keep working. Hugging Face libraries run offline,
  because their native downloader doesn't use Python sockets. Subprocesses aren't covered.
- No real secrets: tests never read the repo's .env, and environment changes are undone.
  That holds for the processes a test starts as well: ASR_EVAL_ENV_FILE points them, and
  whatever they start, at a file that does not exist.
- No host-disk check: the disk guard ignores /mnt/c, so tests don't depend on how full the
  real C: drive is. Guard tests inject their own free-space numbers.
"""

import os
import socket
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

# Set before anything imports torch or a Hugging Face library, which read these early.
# This is also why asr_eval is imported inside a fixture below, not up here.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ASR_EVAL_HOST_DISK"] = "none"
os.environ["ASR_EVAL_ENV_FILE"] = "/nonexistent/asr-eval-tests/.env"
for _offline in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[_offline] = "1"

_NETWORK_FAMILIES = (socket.AF_INET, socket.AF_INET6)
_LOOPBACK_HOSTS = (None, "localhost", "127.0.0.1", "::1")
_DNS_LOOKUPS = ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr")
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_sendto = socket.socket.sendto
_real_sendmsg = socket.socket.sendmsg


def _refuse_network(sock: socket.socket, target: object) -> None:
    if sock.family in _NETWORK_FAMILIES:
        raise RuntimeError(f"tests must not use the network (tried to reach {target!r})")


def _loopback_only(lookup: Callable[..., object]) -> Callable[..., object]:
    def guarded(host: object, *args: object, **kwargs: object) -> object:
        if host not in _LOOPBACK_HOSTS:
            raise RuntimeError(f"tests must not use the network (tried to look up {host!r})")
        return lookup(host, *args, **kwargs)

    return guarded


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block IPv4/IPv6 connects and sends, and DNS lookups of anything but loopback."""

    def connect(self: socket.socket, address: object) -> None:
        _refuse_network(self, address)
        _real_connect(self, address)

    def connect_ex(self: socket.socket, address: object) -> int:
        _refuse_network(self, address)
        return _real_connect_ex(self, address)

    def sendto(self: socket.socket, *args: object) -> int:
        _refuse_network(self, args[-1])
        return _real_sendto(self, *args)

    def sendmsg(self: socket.socket, *args: object) -> int:
        _refuse_network(self, args[3] if len(args) > 3 else "a connected peer")
        return _real_sendmsg(self, *args)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", sendto)
    monkeypatch.setattr(socket.socket, "sendmsg", sendmsg)
    for name in _DNS_LOOKUPS:
        monkeypatch.setattr(socket, name, _loopback_only(getattr(socket, name)))


@pytest.fixture
def no_rule_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    """A command that reads the repo's metric settings finds no normalization rule frozen.

    The CLI loads `configs/metrics.yaml` itself, and the repo's rules are frozen there. A
    test of what a command refuses or shows without a rule asks for this."""
    from no_rules import no_rules

    import asr_eval.config

    unfrozen = no_rules()
    monkeypatch.setattr(asr_eval.config, "load_metrics_config", lambda path=None: unfrozen)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Point ENV_FILE at an empty temp dir, and undo every os.environ change afterwards.

    load_dotenv writes os.environ directly, so monkeypatch alone can't undo it.
    """
    from asr_eval import settings

    monkeypatch.setattr(settings, "ENV_FILE", tmp_path / ".env")
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)
