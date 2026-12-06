"""A disk-space guard for large writes: downloads, extraction and the audio cache.

On WSL the real limit is the Windows drive that holds Linux's virtual disk: C:, mounted at
/mnt/c. Ubuntu's own `/` reports the virtual disk's maximum size, so it overstates free
space by hundreds of GB. When C: fills up, the virtual disk can't grow, writes fail and
processes crash.

So every large write first checks that the tighter of its own filesystem and the host
drive keeps `RESERVE_BYTES` free afterward, and long downloads check again as they go.

GB here means 1024 MiB, the unit `df -h` uses.
"""

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

GB = 1024**3
RESERVE_BYTES = 20 * GB
HOST_DISK_ENV = "ASR_EVAL_HOST_DISK"
DEFAULT_HOST_DISK = Path("/mnt/c")


class DiskSpaceError(RuntimeError):
    """A write would leave less than the reserve free. The message says what to do."""


def host_disk() -> Path | None:
    """The drive under WSL's virtual disk: /mnt/c, or $ASR_EVAL_HOST_DISK.

    Returns None when there is no such drive (native Linux), or when the variable is "none".
    """
    value = os.environ.get(HOST_DISK_ENV, "").strip()
    if value.lower() == "none":
        return None
    path = Path(value) if value else DEFAULT_HOST_DISK
    return path if path.is_dir() else None


def limiting_free(path: Path) -> tuple[int, str]:
    """(free bytes, where) on the tighter of `path`'s filesystem and the host drive."""
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    options = [(shutil.disk_usage(target).free, str(target))]
    host = host_disk()
    if host is not None:
        options.append((shutil.disk_usage(host).free, str(host)))
    return min(options)


@dataclass(frozen=True)
class SpaceGuard:
    reserve_bytes: int = RESERVE_BYTES
    free: Callable[[Path], tuple[int, str]] = limiting_free

    def require(self, need_bytes: int, path: Path, what: str) -> str:
        """Raise unless `path` keeps the reserve after `need_bytes` more; return a log line."""
        free, where = self.free(path)
        left = free - need_bytes
        if left < self.reserve_bytes:
            raise DiskSpaceError(
                f"{what} needs about {need_bytes / GB:.1f} GB, and {where} has"
                f" {free / GB:.1f} GB free, which would leave {left / GB:.1f} GB: under the"
                f" {self.reserve_bytes / GB:.0f} GB reserve. Free some space first (or ask),"
                " then rerun; downloads resume where they stopped"
            )
        return (
            f"disk: {what}: {need_bytes / GB:.1f} GB needed, {free / GB:.0f} GB free on"
            f" {where}, {left / GB:.0f} GB left after"
        )

    def floor(self, path: Path, what: str) -> None:
        """Raise if `path` is already under the reserve (long writes check this as they go)."""
        free, where = self.free(path)
        if free < self.reserve_bytes:
            raise DiskSpaceError(
                f"{what}: stopped with {free / GB:.1f} GB free on {where}, under the"
                f" {self.reserve_bytes / GB:.0f} GB reserve. Free some space, then rerun;"
                " the download resumes where it stopped"
            )


DEFAULT_GUARD = SpaceGuard()
