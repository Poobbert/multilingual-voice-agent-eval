"""The disk-space guard: the reserve, the host drive, and the hermetic test setting."""

import os
import shutil
from collections import namedtuple
from pathlib import Path

import pytest

from asr_eval.diskspace import (
    GB,
    HOST_DISK_ENV,
    DiskSpaceError,
    SpaceGuard,
    host_disk,
    limiting_free,
)


def guard(free_gb):
    return SpaceGuard(free=lambda path: (int(free_gb * GB), "/mnt/c"))


def test_require_passes_when_the_reserve_stays_free():
    line = guard(30).require(9 * GB, Path("/x"), "downloading es")
    assert line == "disk: downloading es: 9.0 GB needed, 30 GB free on /mnt/c, 21 GB left after"


def test_require_refuses_to_eat_into_the_reserve():
    with pytest.raises(DiskSpaceError, match=r"would leave 19\.0 GB: under the 20 GB reserve"):
        guard(30).require(11 * GB, Path("/x"), "downloading es")


def test_floor_checks_the_reserve_alone():
    guard(20.5).floor(Path("/x"), "downloading es")
    with pytest.raises(DiskSpaceError, match=r"stopped with 19\.5 GB free on /mnt/c"):
        guard(19.5).floor(Path("/x"), "downloading es")


def test_host_disk_comes_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(HOST_DISK_ENV, str(tmp_path))
    assert host_disk() == tmp_path
    monkeypatch.setenv(HOST_DISK_ENV, "none")
    assert host_disk() is None
    monkeypatch.setenv(HOST_DISK_ENV, str(tmp_path / "missing"))
    assert host_disk() is None


def test_tests_never_check_the_real_host_disk():
    assert os.environ[HOST_DISK_ENV] == "none"


def test_limiting_free_takes_the_tighter_drive(monkeypatch, tmp_path):
    host, data = tmp_path / "host", tmp_path / "data"
    host.mkdir()
    data.mkdir()
    monkeypatch.setenv(HOST_DISK_ENV, str(host))
    usage = {str(host): 10 * GB, str(data): 900 * GB}
    disk = namedtuple("disk", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: disk(0, 0, usage[str(path)]))
    # A path that doesn't exist yet is measured on its nearest existing parent.
    assert limiting_free(data / "raw" / "x.tar.gz") == (10 * GB, str(host))
    monkeypatch.setenv(HOST_DISK_ENV, "none")
    assert limiting_free(data) == (900 * GB, str(data))
