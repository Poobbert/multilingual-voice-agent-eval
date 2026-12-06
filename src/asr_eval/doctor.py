"""`asr-eval doctor`: is this machine ready for the harness?

Three layers keep the logic testable without a GPU:
- `collect_facts()` runs thin probes (nvidia-smi, torch, ffmpeg, disk, mounts, keys).
- `evaluate()` turns the facts into checks. It is pure.
- `render()` prints a table.

Secret values never enter the facts, only whether each key is set.
GB here means 1024 MiB, the unit nvidia-smi and `df -h` use.
"""

import os
import platform
import re
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.text import Text

from asr_eval.diskspace import RESERVE_BYTES, host_disk
from asr_eval.settings import KEYS, PROJECT_ROOT, key_status

MIB_PER_GB = 1024
BYTES_PER_GB = 1024**3
GPU_QUERY_FIELDS = "index,name,memory.total,memory.used,memory.free,driver_version,compute_cap"
# Utilization is sampled, not read once: a single reading can catch an idle moment of a busy
# GPU, or a blip of the desktop on an idle one.
LOAD_QUERY_FIELDS = "index,utilization.gpu"
LOAD_SAMPLES = 6
LOAD_INTERVAL_S = 0.5
WINDOWS_FSTYPES = frozenset({"9p", "drvfs", "v9fs"})
TOOLS = ("ffmpeg", "ffprobe")


class Status(StrEnum):
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    total_mib: int | None
    used_mib: int | None
    free_mib: int | None
    driver: str
    compute_cap: str


@dataclass(frozen=True)
class GpuLoad:
    """GPU utilization, sampled over a few seconds before our own job touches the GPU."""

    samples: Mapping[int, tuple[int | None, ...]]  # by GPU index, in percent; None: not reported
    seconds: float  # from the first sample to the last
    error: str | None = None  # why there are no samples


@dataclass(frozen=True)
class TorchInfo:
    version: str
    cuda_build: str | None  # torch.version.cuda; None for CPU-only builds
    cudnn: int | None  # torch.backends.cudnn.version()
    cuda_available: bool
    device_name: str | None
    capability: tuple[int, int] | None


@dataclass(frozen=True)
class ToolInfo:
    name: str
    path: str | None
    version: str | None


@dataclass(frozen=True)
class SystemFacts:
    python_version: str
    gpus: tuple[GpuInfo, ...]
    cuda_driver_version: str | None
    nvidia_smi_error: str | None
    torch: TorchInfo | None
    torch_error: str | None
    tools: tuple[ToolInfo, ...]
    disk_free_bytes: int
    repo_fstype: str | None
    keys_set: Mapping[str, bool]
    # WSL: the Windows drive under the virtual disk (/mnt/c), the real limit on disk use.
    host_disk: str | None = None
    host_disk_free_bytes: int | None = None
    gpu_load: GpuLoad | None = None  # None: not sampled, so no check


# --- Parsing (pure) ---------------------------------------------------------------------


def _int_or_none(value: str) -> int | None:
    """nvidia-smi prints "[N/A]" or "[Not Supported]" for numbers it doesn't have."""
    value = value.strip()
    return int(value) if value.isdigit() else None


def parse_gpu_query(text: str) -> list[GpuInfo]:
    """Parse `nvidia-smi --query-gpu=<GPU_QUERY_FIELDS> --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 7:
            raise ValueError(f"unexpected nvidia-smi line: {line!r}")
        index, name, total, used, free, driver, compute_cap = fields
        gpus.append(
            GpuInfo(
                index=int(index),
                name=name,
                total_mib=_int_or_none(total),
                used_mib=_int_or_none(used),
                free_mib=_int_or_none(free),
                driver=driver,
                compute_cap=compute_cap,
            )
        )
    return gpus


def parse_load_query(text: str) -> dict[int, int | None]:
    """Parse `nvidia-smi --query-gpu=<LOAD_QUERY_FIELDS> --format=csv,noheader,nounits`."""
    load = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            raise ValueError(f"unexpected nvidia-smi line: {line!r}")
        load[int(fields[0])] = _int_or_none(fields[1])
    return load


_CUDA_VERSION = re.compile(r"CUDA (?:UMD )?Version:\s*(\d+(?:\.\d+)*)")


def parse_cuda_version(nvidia_smi_text: str) -> str | None:
    """Highest CUDA version the driver supports, read from the `nvidia-smi` banner.

    Handles the classic banner ("CUDA Version: 12.4") and the newer one
    ("CUDA UMD Version: 13.5").
    """
    match = _CUDA_VERSION.search(nvidia_smi_text)
    return match.group(1) if match else None


def format_cudnn(version: int) -> str:
    """cuDNN's integer version as text: 92600 -> "9.26.0", 8902 -> "8.9.2"."""
    if version >= 90000:  # cuDNN 9+: major * 10000 + minor * 100 + patch
        major, rest = divmod(version, 10000)
    else:  # cuDNN 8: major * 1000 + minor * 100 + patch
        major, rest = divmod(version, 1000)
    minor, patch = divmod(rest, 100)
    return f"{major}.{minor}.{patch}"


def _unescape_mount_field(field: str) -> str:
    r"""/proc/mounts writes space, tab, newline and backslash as octal escapes (\040 ...)."""
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), field)


def mount_fstype(path: Path, mounts_text: str) -> str | None:
    """Filesystem type of the mount that holds the absolute `path`.

    The longest mount point that contains `path` wins. If a mount point is listed
    twice, the later entry (mounted on top) wins.
    """
    best_depth = -1
    best_fstype = None
    for line in mounts_text.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        mount_parts = Path(_unescape_mount_field(fields[1])).parts
        if path.parts[: len(mount_parts)] == mount_parts and len(mount_parts) >= best_depth:
            best_depth, best_fstype = len(mount_parts), fields[2]
    return best_fstype


# --- Checks (pure) ----------------------------------------------------------------------


def check_python(version: str) -> Check:
    if version.startswith("3.12."):
        return Check("Python", Status.OK, version)
    return Check("Python", Status.FAIL, f"{version}; this project needs 3.12")


def check_torch(info: TorchInfo | None, error: str | None) -> list[Check]:
    if info is None:
        return [
            Check("torch", Status.FAIL, f"import failed: {error}"),
            Check("CUDA (torch)", Status.FAIL, "torch is not importable"),
        ]
    build = f"CUDA {info.cuda_build} build" if info.cuda_build else "CPU-only build"
    cudnn = format_cudnn(info.cudnn) if info.cudnn else "none"
    checks = [Check("torch", Status.OK, f"{info.version}, {build}, cuDNN {cudnn}")]
    if info.cuda_available and info.device_name and info.capability:
        major, minor = info.capability
        detail = f"available: {info.device_name}, compute capability {major}.{minor}"
        checks.append(Check("CUDA (torch)", Status.OK, detail))
    else:
        checks.append(Check("CUDA (torch)", Status.FAIL, "torch.cuda.is_available() is False"))
    return checks


def check_vram(gpu: GpuInfo, warn_above_gb: float = 2.0) -> Check:
    """Flag VRAM that something else already holds, before our job starts.

    WSL2's nvidia-smi can't list processes, so this uses the GPU's total used memory.
    Run it before this process touches CUDA. GPU jobs reuse this check.
    Free VRAM is nvidia-smi's own figure, not total minus used: the driver reserves some.
    """
    name = f"VRAM in use (GPU {gpu.index})"
    if gpu.used_mib is None or gpu.total_mib is None:
        return Check(name, Status.WARN, "unknown: nvidia-smi reported no memory figures")
    used = gpu.used_mib / MIB_PER_GB
    total = gpu.total_mib / MIB_PER_GB
    free = "free unknown" if gpu.free_mib is None else f"{gpu.free_mib / MIB_PER_GB:.1f} GB free"
    detail = f"{used:.1f} GB used of {total:.1f} GB ({free})"
    if gpu.used_mib > warn_above_gb * MIB_PER_GB:
        return Check(
            name,
            Status.WARN,
            f"{detail}: over {warn_above_gb:g} GB in use, free it before GPU jobs"
            " (WSL2 can't show which app holds it)",
        )
    return Check(name, Status.OK, detail)


def check_load(gpu_index: int, load: GpuLoad, warn_above_pct: float = 10.0) -> Check:
    """Flag a GPU that something else is working, before our job starts.

    Memory doesn't show it: another GPU job can hold almost no VRAM and still take the
    compute, and every speed number measured beside it would be wrong. The mean of the
    samples is compared with the limit, so one blip of the desktop doesn't warn and a
    steady load does.
    Run it before this process touches CUDA. GPU jobs reuse this check.
    """
    name = f"GPU load (GPU {gpu_index})"
    samples = load.samples.get(gpu_index, ())
    by_hand = "confirm by hand that nothing else is using the GPU"
    if load.error is not None:
        return Check(name, Status.WARN, f"unknown: {load.error}; {by_hand}")
    if not samples or any(sample is None for sample in samples):
        return Check(name, Status.WARN, f"unknown: nvidia-smi reported no utilization; {by_hand}")
    values = [sample for sample in samples if sample is not None]
    mean = sum(values) / len(values)
    detail = (
        f"mean {mean:.0f}% over {load.seconds:.1f} s, peak {max(values)}% ({len(values)} samples)"
    )
    if mean > warn_above_pct:
        return Check(
            name,
            Status.WARN,
            f"{detail}: over {warn_above_pct:g}%, so something else is working the GPU and"
            " speed numbers would be off; stop it before GPU jobs (WSL2 can't show which app)",
        )
    return Check(name, Status.OK, detail)


def check_gpus(
    gpus: Sequence[GpuInfo],
    cuda_version: str | None,
    error: str | None,
    warn_above_gb: float = 2.0,
    load: GpuLoad | None = None,
    load_warn_pct: float = 10.0,
) -> list[Check]:
    if error is not None:
        return [Check("GPU", Status.FAIL, error)]
    if not gpus:
        return [Check("GPU", Status.FAIL, "nvidia-smi lists no GPUs")]
    checks = []
    for gpu in gpus:
        detail = (
            f"{gpu.name}, driver {gpu.driver}, supports CUDA {cuda_version or 'unknown'},"
            f" compute capability {gpu.compute_cap}"
        )
        checks.append(Check(f"GPU {gpu.index}", Status.OK, detail))
        checks.append(check_vram(gpu, warn_above_gb))
        if load is not None:
            checks.append(check_load(gpu.index, load, load_warn_pct))
    return checks


def check_tool(tool: ToolInfo) -> Check:
    if tool.path is None:
        return Check(tool.name, Status.FAIL, "not found on PATH (install: sudo apt install ffmpeg)")
    return Check(tool.name, Status.OK, tool.version or tool.path)


def check_disk(free_bytes: int, min_free_gb: float = 100.0, *, virtual: bool = False) -> Check:
    free_gb = free_bytes / BYTES_PER_GB
    detail = f"{free_gb:.0f} GB free on the repo's filesystem"
    if virtual:
        return Check(
            "Free disk",
            Status.OK,
            f"{detail} (WSL's virtual disk, which overstates it: the host drive is the limit)",
        )
    if free_gb < min_free_gb:
        return Check(
            "Free disk",
            Status.WARN,
            f"{detail}: under {min_free_gb:g} GB; datasets, models and checkpoints need room",
        )
    return Check("Free disk", Status.OK, detail)


def check_host_disk(
    path: str | None, free_bytes: int | None, min_free_gb: float = 100.0
) -> Check | None:
    """The drive that holds WSL's virtual disk: its free space is the real limit.

    FAIL under the guard's reserve (downloads refuse to start), WARN under `min_free_gb`.
    """
    if path is None or free_bytes is None:
        return None
    name = f"Host disk ({path})"
    free_gb = free_bytes / BYTES_PER_GB
    reserve_gb = RESERVE_BYTES / BYTES_PER_GB
    if free_bytes < RESERVE_BYTES:
        return Check(
            name,
            Status.FAIL,
            f"{free_gb:.1f} GB free: under the {reserve_gb:.0f} GB reserve. Free space on this"
            " drive before any download or build",
        )
    detail = f"{free_gb:.0f} GB free: the real limit, since WSL's virtual disk lives here"
    if free_gb < min_free_gb:
        return Check(name, Status.WARN, f"{detail}; under {min_free_gb:g} GB")
    return Check(name, Status.OK, detail)


def check_repo_filesystem(fstype: str | None) -> Check:
    name = "Repo filesystem"
    if fstype is None:
        return Check(name, Status.WARN, "unknown: could not read /proc/mounts")
    if fstype in WINDOWS_FSTYPES:
        return Check(
            name,
            Status.FAIL,
            f"{fstype}: a Windows drive; keep the repo and data under ~/ (Linux filesystem)",
        )
    return Check(name, Status.OK, fstype)


def check_keys(keys_set: Mapping[str, bool]) -> list[Check]:
    """One check per key in settings.KEYS: set or not set, never the value."""
    checks = []
    for spec in KEYS:
        name = f"Key {spec.name}"
        if keys_set.get(spec.name, False):
            checks.append(Check(name, Status.OK, f"set ({spec.purpose})"))
        elif spec.needed_from is None:
            checks.append(Check(name, Status.OK, f"not set; optional ({spec.purpose})"))
        else:
            detail = f"not set; needed from {spec.needed_from} ({spec.purpose})"
            checks.append(Check(name, Status.WARN, detail))
    return checks


def evaluate(
    facts: SystemFacts,
    *,
    vram_warn_gb: float = 2.0,
    min_free_disk_gb: float = 100.0,
    load_warn_pct: float = 10.0,
) -> list[Check]:
    """Turn collected facts into checks. Pure: no I/O."""
    host = check_host_disk(facts.host_disk, facts.host_disk_free_bytes, min_free_disk_gb)
    return [
        check_python(facts.python_version),
        *check_torch(facts.torch, facts.torch_error),
        *check_gpus(
            facts.gpus,
            facts.cuda_driver_version,
            facts.nvidia_smi_error,
            vram_warn_gb,
            facts.gpu_load,
            load_warn_pct,
        ),
        *(check_tool(tool) for tool in facts.tools),
        check_disk(facts.disk_free_bytes, min_free_disk_gb, virtual=host is not None),
        *([host] if host is not None else []),
        check_repo_filesystem(facts.repo_fstype),
        *check_keys(facts.keys_set),
    ]


def has_failures(checks: Sequence[Check]) -> bool:
    return any(check.status is Status.FAIL for check in checks)


# --- Probes (thin I/O) ------------------------------------------------------------------


def _run(cmd: Sequence[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15).stdout


def probe_nvidia_smi() -> tuple[tuple[GpuInfo, ...], str | None, str | None]:
    """(GPUs, the driver's CUDA version, error). Call before anything touches CUDA."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return (), None, "nvidia-smi not found on PATH"
    try:
        query = [exe, f"--query-gpu={GPU_QUERY_FIELDS}", "--format=csv,noheader,nounits"]
        gpus = parse_gpu_query(_run(query))
        cuda_version = parse_cuda_version(_run([exe]))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return (), None, f"nvidia-smi failed: {exc}"
    return tuple(gpus), cuda_version, None


def probe_gpu_load(
    samples: int = LOAD_SAMPLES,
    interval_s: float = LOAD_INTERVAL_S,
    *,
    run: Callable[[Sequence[str]], str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> GpuLoad:
    """Sample GPU utilization `samples` times, `interval_s` apart. Call before anything
    touches CUDA: afterwards the samples would show our own work."""
    exe = shutil.which("nvidia-smi")
    if exe is None and run is None:
        return GpuLoad({}, 0.0, "nvidia-smi not found on PATH")
    query = [
        exe or "nvidia-smi",
        f"--query-gpu={LOAD_QUERY_FIELDS}",
        "--format=csv,noheader,nounits",
    ]
    seen: dict[int, list[int | None]] = {}
    started = last = clock()
    try:
        for n in range(samples):
            if n:
                sleep(interval_s)
            for index, percent in parse_load_query((run or _run)(query)).items():
                seen.setdefault(index, []).append(percent)
            last = clock()
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return GpuLoad({}, last - started, f"nvidia-smi failed: {exc}")
    return GpuLoad({index: tuple(values) for index, values in seen.items()}, last - started)


def gpu_preflight(
    vram_warn_gb: float = 2.0, load_warn_pct: float = 10.0
) -> tuple[GpuInfo | None, GpuLoad, list[Check]]:
    """What a GPU job checks before it loads a model: memory and compute held by others.

    Returns the first GPU, the load samples and the two checks. The job stops on anything
    but OK, and records what was seen in its `run.json`.
    """
    gpus, _, error = probe_nvidia_smi()
    if error is not None or not gpus:
        problem = Check("GPU", Status.FAIL, error or "nvidia-smi lists no GPUs")
        return None, GpuLoad({}, 0.0, problem.detail), [problem]
    load = probe_gpu_load()
    gpu = gpus[0]
    return gpu, load, [check_vram(gpu, vram_warn_gb), check_load(gpu.index, load, load_warn_pct)]


def probe_torch() -> tuple[TorchInfo | None, str | None]:
    """torch's version and CUDA status. Reads device properties only: no CUDA context."""
    try:
        import torch
    except (ImportError, OSError) as exc:
        return None, str(exc)
    available = torch.cuda.is_available()
    info = TorchInfo(
        version=torch.__version__,
        cuda_build=torch.version.cuda,
        cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        cuda_available=available,
        device_name=torch.cuda.get_device_name(0) if available else None,
        capability=torch.cuda.get_device_capability(0) if available else None,
    )
    return info, None


def probe_tool(name: str) -> ToolInfo:
    path = shutil.which(name)
    if path is None:
        return ToolInfo(name, None, None)
    try:
        first_line = _run([path, "-version"]).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return ToolInfo(name, path, None)
    match = re.search(r"version (\S+)", first_line)
    return ToolInfo(name, path, match.group(1) if match else first_line)


def read_mounts() -> str | None:
    try:
        return Path("/proc/mounts").read_text()
    except OSError:
        return None


def collect_facts(repo: Path = PROJECT_ROOT) -> SystemFacts:
    """Run every probe. nvidia-smi goes first, before torch can touch the GPU."""
    gpus, cuda_version, smi_error = probe_nvidia_smi()
    load = probe_gpu_load() if gpus else None
    torch_info, torch_error = probe_torch()
    mounts = read_mounts()
    host = host_disk()
    return SystemFacts(
        python_version=platform.python_version(),
        gpus=gpus,
        cuda_driver_version=cuda_version,
        nvidia_smi_error=smi_error,
        torch=torch_info,
        torch_error=torch_error,
        tools=tuple(probe_tool(name) for name in TOOLS),
        disk_free_bytes=shutil.disk_usage(repo).free,
        repo_fstype=mount_fstype(repo, mounts) if mounts is not None else None,
        keys_set=key_status((spec.name for spec in KEYS), os.environ),
        host_disk=str(host) if host is not None else None,
        host_disk_free_bytes=shutil.disk_usage(host).free if host is not None else None,
        gpu_load=load,
    )


# --- Output -----------------------------------------------------------------------------

_STATUS_STYLE = {Status.OK: "green", Status.WARN: "yellow", Status.FAIL: "bold red"}


def render(checks: Sequence[Check], console: Console) -> None:
    table = Table(title="asr-eval doctor")
    table.add_column("Check", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Detail")
    for check in checks:
        # Text, not markup: details can contain brackets, such as "[Errno 2]".
        status = Text(str(check.status), style=_STATUS_STYLE[check.status])
        table.add_row(Text(check.name), status, Text(check.detail))
    console.print(table)
    counts = Counter(check.status for check in checks)
    console.print(
        f"{counts[Status.OK]} OK, {counts[Status.WARN]} WARN, {counts[Status.FAIL]} FAIL",
        highlight=False,
    )
