"""doctor: golden tests for the parsers and checks, and the CLI with faked hardware probes."""

import dataclasses
from pathlib import Path

import pytest
from typer.testing import CliRunner

from asr_eval import doctor, settings
from asr_eval.cli import app
from asr_eval.doctor import (
    GpuInfo,
    GpuLoad,
    Status,
    SystemFacts,
    ToolInfo,
    TorchInfo,
    check_disk,
    check_host_disk,
    check_keys,
    check_load,
    check_repo_filesystem,
    check_vram,
    evaluate,
    format_cudnn,
    mount_fstype,
    parse_cuda_version,
    parse_gpu_query,
    parse_load_query,
    probe_gpu_load,
)

FIXTURES = Path(__file__).parent / "fixtures"
GB = 1024**3

RTX_4090 = GpuInfo(
    index=0,
    name="NVIDIA GeForce RTX 4090",
    total_mib=24564,
    used_mib=1248,
    free_mib=22891,
    driver="621.14",
    compute_cap="8.9",
)
TORCH_OK = TorchInfo(
    version="2.15.0+cu132",
    cuda_build="13.2",
    cudnn=92600,
    cuda_available=True,
    device_name="NVIDIA GeForce RTX 4090",
    capability=(8, 9),
)
FFMPEG_TOOLS = (
    ToolInfo("ffmpeg", "/usr/bin/ffmpeg", "6.1.1-3ubuntu5"),
    ToolInfo("ffprobe", "/usr/bin/ffprobe", "6.1.1-3ubuntu5"),
)


def healthy_facts(**changes):
    facts = SystemFacts(
        python_version="3.12.16",
        gpus=(RTX_4090,),
        cuda_driver_version="13.5",
        nvidia_smi_error=None,
        torch=TORCH_OK,
        torch_error=None,
        tools=FFMPEG_TOOLS,
        disk_free_bytes=954 * GB,
        repo_fstype="ext4",
        keys_set={"HF_TOKEN": True, "MDC_API_KEY": True, "ANTHROPIC_API_KEY": True},
        host_disk="/mnt/c",
        host_disk_free_bytes=301 * GB,
        gpu_load=IDLE,
    )
    return dataclasses.replace(facts, **changes)


# --- nvidia-smi parsing ---------------------------------------------------------------


def test_parse_gpu_query_real_4090_line():
    # Captured on the dev machine with the exact query doctor runs.
    text = (FIXTURES / "nvidia_smi_query_4090.csv").read_text()
    assert parse_gpu_query(text) == [
        GpuInfo(
            index=0,
            name="NVIDIA GeForce RTX 4090",
            total_mib=24564,
            used_mib=1386,
            free_mib=22753,
            driver="621.14",
            compute_cap="8.9",
        )
    ]


def test_parse_gpu_query_two_gpus_and_missing_numbers():
    text = (
        "0, NVIDIA GeForce RTX 4090, 24564, 1248, 22891, 621.14, 8.9\n"
        "1, NVIDIA RTX A2000, [N/A], [N/A], [Not Supported], 621.14, 8.6\n"
    )
    gpus = parse_gpu_query(text)
    assert [gpu.index for gpu in gpus] == [0, 1]
    assert gpus[1].name == "NVIDIA RTX A2000"
    assert (gpus[1].total_mib, gpus[1].used_mib, gpus[1].free_mib) == (None, None, None)


def test_parse_gpu_query_empty_output():
    assert parse_gpu_query("\n") == []


def test_parse_gpu_query_rejects_unexpected_columns():
    with pytest.raises(ValueError, match="unexpected nvidia-smi line"):
        parse_gpu_query("0, NVIDIA GeForce RTX 4090, 24564\n")


def test_parse_cuda_version_new_banner():
    # Captured on the dev machine (WSL2): "KMD Version: 621.14 ... CUDA UMD Version: 13.5"
    assert parse_cuda_version((FIXTURES / "nvidia_smi_wsl.txt").read_text()) == "13.5"


def test_parse_cuda_version_classic_banner():
    assert parse_cuda_version((FIXTURES / "nvidia_smi_classic.txt").read_text()) == "12.4"


def test_parse_cuda_version_without_banner():
    text = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."
    assert parse_cuda_version(text) is None


@pytest.mark.parametrize(("raw", "text"), [(92600, "9.26.0"), (91002, "9.10.2"), (8902, "8.9.2")])
def test_format_cudnn(raw, text):
    assert format_cudnn(raw) == text


# --- VRAM -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("used_mib", "status"), [(1248, Status.OK), (2048, Status.OK), (2049, Status.WARN)]
)
def test_check_vram_warns_strictly_above_the_limit(used_mib, status):
    gpu = dataclasses.replace(RTX_4090, used_mib=used_mib)
    assert check_vram(gpu, warn_above_gb=2.0).status is status


def test_check_vram_detail():
    # 1248 / 1024 = 1.219, 24564 / 1024 = 23.988, 22891 / 1024 = 22.354
    assert check_vram(RTX_4090).detail == "1.2 GB used of 24.0 GB (22.4 GB free)"


def test_check_vram_detail_on_the_real_4090_line():
    # 1386 / 1024 = 1.354. Free is nvidia-smi's figure, not total minus used:
    # 22753 / 1024 = 22.220, while (24564 - 1386) / 1024 = 22.635 (the driver reserves some).
    (gpu,) = parse_gpu_query((FIXTURES / "nvidia_smi_query_4090.csv").read_text())
    assert check_vram(gpu).detail == "1.4 GB used of 24.0 GB (22.2 GB free)"


def test_check_vram_free_unknown():
    check = check_vram(dataclasses.replace(RTX_4090, free_mib=None))
    assert check.status is Status.OK
    assert check.detail == "1.2 GB used of 24.0 GB (free unknown)"


def test_check_vram_warning_says_what_to_do():
    # 3000 / 1024 = 2.930
    check = check_vram(dataclasses.replace(RTX_4090, used_mib=3000))
    assert check.detail.startswith(
        "2.9 GB used of 24.0 GB (22.4 GB free): over 2 GB in use, free it before GPU jobs"
    )


def test_check_vram_unknown_memory_warns():
    check = check_vram(dataclasses.replace(RTX_4090, used_mib=None))
    assert check.status is Status.WARN
    assert check.detail.startswith("unknown")


# --- Mounts and disk ------------------------------------------------------------------

MOUNTS = (FIXTURES / "proc_mounts_wsl.txt").read_text()


@pytest.mark.parametrize(
    ("path", "fstype"),
    [
        ("/home/me/code/multilingual-asr-eval", "ext4"),
        ("/mnt/c/Users/me/multilingual-asr-eval", "9p"),
        ("/mnt/wsl/shared", "tmpfs"),
        ("/mnt/cc/repo", "ext4"),  # /mnt/c must not match /mnt/cc
        ("/mnt/my disk/data", "xfs"),  # /proc/mounts writes the space as \040
        ("/usr/lib/wsl/drivers/nv", "9p"),
    ],
)
def test_mount_fstype(path, fstype):
    assert mount_fstype(Path(path), MOUNTS) == fstype


def test_mount_fstype_later_entry_wins():
    mounts = "/dev/sda / ext4 rw 0 0\n/dev/sdb /data ext4 rw 0 0\noverlay /data overlay rw 0 0\n"
    assert mount_fstype(Path("/data/x"), mounts) == "overlay"


def test_mount_fstype_without_mounts():
    assert mount_fstype(Path("/home/x"), "") is None


@pytest.mark.parametrize(
    ("fstype", "status"),
    [("ext4", Status.OK), ("9p", Status.FAIL), ("drvfs", Status.FAIL), (None, Status.WARN)],
)
def test_check_repo_filesystem(fstype, status):
    assert check_repo_filesystem(fstype).status is status


@pytest.mark.parametrize(
    ("free_gb", "status"),
    [(301, Status.OK), (100, Status.OK), (99, Status.WARN), (20, Status.WARN), (19.9, Status.FAIL)],
)
def test_check_host_disk(free_gb, status):
    check = check_host_disk("/mnt/c", int(free_gb * GB), min_free_gb=100)
    assert check is not None
    assert (check.name, check.status) == ("Host disk (/mnt/c)", status)


def test_check_host_disk_details():
    assert check_host_disk("/mnt/c", 301 * GB).detail == (
        "301 GB free: the real limit, since WSL's virtual disk lives here"
    )
    assert check_host_disk("/mnt/c", 19 * GB).detail.startswith(
        "19.0 GB free: under the 20 GB reserve"
    )


def test_no_host_disk_no_check():
    assert check_host_disk(None, None) is None
    names = [c.name for c in evaluate(healthy_facts(host_disk=None, host_disk_free_bytes=None))]
    assert not any(name.startswith("Host disk") for name in names)


def test_free_disk_on_wsl_says_it_overstates():
    (check,) = [c for c in evaluate(healthy_facts()) if c.name == "Free disk"]
    assert "overstates" in check.detail
    # Without a host drive (native Linux), the repo's filesystem is the real limit again.
    alone = evaluate(
        healthy_facts(host_disk=None, host_disk_free_bytes=None, disk_free_bytes=50 * GB)
    )
    assert next(c for c in alone if c.name == "Free disk").status is Status.WARN


def test_check_disk():
    assert check_disk(954 * GB, min_free_gb=100).status is Status.OK
    assert check_disk(954 * GB).detail == "954 GB free on the repo's filesystem"
    assert check_disk(50 * GB, min_free_gb=100).status is Status.WARN


# --- Keys -----------------------------------------------------------------------------


def test_check_keys():
    keys_set = {"HF_TOKEN": False, "MDC_API_KEY": True, "ANTHROPIC_API_KEY": False}
    checks = {check.name: check for check in check_keys(keys_set)}
    assert checks["Key HF_TOKEN"].status is Status.WARN
    assert checks["Key HF_TOKEN"].detail.startswith(
        "not set; needed from the Speech-MASSIVE download"
    )
    assert checks["Key MDC_API_KEY"].status is Status.OK
    assert checks["Key MDC_API_KEY"].detail.startswith("set (")
    assert checks["Key ANTHROPIC_API_KEY"].status is Status.WARN
    assert checks["Key ANTHROPIC_API_KEY"].detail.startswith(
        "not set; needed from the planned tool-call stage"
    )


# --- GPU load ---------------------------------------------------------------------------

IDLE = GpuLoad({0: (5, 1, 4, 2, 0, 6)}, 2.6)


def test_parse_load_query():
    assert parse_load_query("0, 5\n") == {0: 5}
    assert parse_load_query("0, 97\n1, [N/A]\n\n") == {0: 97, 1: None}
    assert parse_load_query("") == {}
    with pytest.raises(ValueError, match="unexpected nvidia-smi line"):
        parse_load_query("0, 5, 12\n")


def test_an_idle_gpu_is_ok_and_the_detail_gives_mean_and_peak():
    check = check_load(0, IDLE)
    assert check.status is Status.OK
    assert check.detail == "mean 3% over 2.6 s, peak 6% (6 samples)"


@pytest.mark.parametrize(
    ("samples", "status"),
    [
        ((10, 10, 10, 10), Status.OK),  # the limit itself is allowed
        ((11, 10, 10, 10), Status.WARN),  # mean 10.25
        ((0, 0, 0, 60), Status.WARN),  # mean 15: a load a quarter of the time still counts
        ((0, 0, 0, 30), Status.OK),  # mean 7.5: one blip of the desktop does not
        ((100, 99, 100, 100), Status.WARN),  # another GPU job has the compute
    ],
)
def test_the_mean_of_the_samples_is_compared_with_the_limit(samples, status):
    assert check_load(0, GpuLoad({0: samples}, 1.5)).status is status


def test_a_busy_gpu_warns_even_with_no_memory_in_use_and_says_what_to_do():
    # 300 MiB of VRAM would pass the memory check; the compute is taken all the same.
    idle_memory = dataclasses.replace(RTX_4090, used_mib=300)
    assert check_vram(idle_memory).status is Status.OK
    check = check_load(0, GpuLoad({0: (98, 100, 99, 100, 100, 99)}, 2.6))
    assert check.status is Status.WARN
    assert check.detail.startswith("mean 99% over 2.6 s, peak 100% (6 samples): over 10%")
    assert "speed numbers would be off" in check.detail
    assert check_load(0, GpuLoad({0: (98, 100)}, 0.5), warn_above_pct=100).status is Status.OK


@pytest.mark.parametrize(
    "load",
    [
        GpuLoad({}, 0.0),  # nothing sampled
        GpuLoad({0: (5, None, 4)}, 1.0),  # nvidia-smi printed [N/A] for one sample
        GpuLoad({1: (5, 5)}, 0.5),  # samples for another GPU only
        GpuLoad({}, 0.0, "nvidia-smi failed: boom"),
    ],
)
def test_utilization_that_cannot_be_read_warns_and_asks_for_a_check_by_hand(load):
    check = check_load(0, load)
    assert check.status is Status.WARN
    assert check.detail.startswith("unknown: ")
    assert check.detail.endswith("confirm by hand that nothing else is using the GPU")


def test_probe_samples_several_times_with_a_pause_between():
    outputs = iter(["0, 5\n", "0, 1\n", "0, 4\n"])
    ticks = iter([10.0, 10.1, 10.7, 11.3])
    pauses = []
    load = probe_gpu_load(
        3, 0.5, run=lambda cmd: next(outputs), sleep=pauses.append, clock=lambda: next(ticks)
    )
    assert load == GpuLoad({0: (5, 1, 4)}, pytest.approx(1.3))
    assert pauses == [0.5, 0.5]  # between samples, not before the first


def test_probe_reports_a_failing_nvidia_smi_instead_of_raising():
    def broken(cmd):
        raise OSError("boom")

    load = probe_gpu_load(3, 0.0, run=broken)
    assert load.samples == {}
    assert load.error == "nvidia-smi failed: boom"


# --- evaluate -------------------------------------------------------------------------


def test_evaluate_healthy_machine():
    checks = evaluate(healthy_facts())
    assert [check.name for check in checks] == [
        "Python",
        "torch",
        "CUDA (torch)",
        "GPU 0",
        "VRAM in use (GPU 0)",
        "GPU load (GPU 0)",
        "ffmpeg",
        "ffprobe",
        "Free disk",
        "Host disk (/mnt/c)",
        "Repo filesystem",
        "Key HF_TOKEN",
        "Key MDC_API_KEY",
        "Key ANTHROPIC_API_KEY",
    ]
    assert {check.status for check in checks} == {Status.OK}
    details = {check.name: check.detail for check in checks}
    assert details["torch"] == "2.15.0+cu132, CUDA 13.2 build, cuDNN 9.26.0"
    assert details["CUDA (torch)"] == "available: NVIDIA GeForce RTX 4090, compute capability 8.9"


@pytest.mark.parametrize(
    ("changes", "failing_check"),
    [
        ({"python_version": "3.13.1"}, "Python"),
        ({"torch": None, "torch_error": "No module named 'torch'"}, "torch"),
        ({"torch": dataclasses.replace(TORCH_OK, cuda_available=False)}, "CUDA (torch)"),
        ({"gpus": (), "nvidia_smi_error": "nvidia-smi not found on PATH"}, "GPU"),
        ({"gpus": ()}, "GPU"),
        ({"tools": (ToolInfo("ffmpeg", None, None), FFMPEG_TOOLS[1])}, "ffmpeg"),
        ({"repo_fstype": "9p"}, "Repo filesystem"),
        ({"host_disk_free_bytes": 5 * GB}, "Host disk (/mnt/c)"),
    ],
)
def test_evaluate_failures(changes, failing_check):
    checks = evaluate(healthy_facts(**changes))
    assert failing_check in [check.name for check in checks if check.status is Status.FAIL]


# --- CLI, with the GPU, torch and ffmpeg probes faked ---------------------------------

SECRET_IN_ENV = "hf_SENTINEL_from_environment_7c1e"
SECRET_IN_DOTENV = "mdc_SENTINEL_from_dotenv_52ab"


@pytest.fixture
def machine(monkeypatch):
    """A fake 4090 box. Disk, mounts and keys are probed for real (local reads only)."""
    state = {"gpu": RTX_4090, "torch": TORCH_OK, "load": IDLE}
    monkeypatch.setattr(doctor, "probe_nvidia_smi", lambda: ((state["gpu"],), "13.5", None))
    monkeypatch.setattr(doctor, "probe_gpu_load", lambda: state["load"])
    monkeypatch.setattr(doctor, "probe_torch", lambda: (state["torch"], None))
    monkeypatch.setattr(
        doctor, "probe_tool", lambda name: ToolInfo(name, f"/usr/bin/{name}", "6.1.1")
    )
    return state


def run_doctor(*args):
    return CliRunner().invoke(app, ["doctor", *args], env={"COLUMNS": "200"})


def row(output, check_name):
    return next(line for line in output.splitlines() if check_name in line)


def test_doctor_reports_keys_but_never_their_values(machine, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", SECRET_IN_ENV)
    monkeypatch.delenv("MDC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"MDC_API_KEY={SECRET_IN_DOTENV}\nANTHROPIC_API_KEY=\n")
    monkeypatch.setattr(settings, "ENV_FILE", env_file)

    result = run_doctor()

    assert result.exit_code == 0, result.output
    assert "NVIDIA GeForce RTX 4090" in result.output
    assert SECRET_IN_ENV not in result.output
    assert SECRET_IN_DOTENV not in result.output
    for name in ("Key HF_TOKEN", "Key MDC_API_KEY"):  # set in the environment / in .env
        assert "set (" in row(result.output, name)
        assert "not set" not in row(result.output, name)
    assert "not set" in row(result.output, "Key ANTHROPIC_API_KEY")


def test_doctor_fails_when_cuda_is_unavailable(machine):
    machine["torch"] = dataclasses.replace(
        TORCH_OK, cuda_available=False, device_name=None, capability=None
    )
    result = run_doctor()
    assert result.exit_code == 1
    assert "FAIL" in row(result.output, "CUDA (torch)")


def test_doctor_warns_but_passes_when_vram_is_busy(machine):
    machine["gpu"] = dataclasses.replace(RTX_4090, used_mib=3000)
    result = run_doctor()
    assert result.exit_code == 0, result.output
    assert "WARN" in row(result.output, "VRAM in use")
    relaxed = run_doctor("--vram-warn-gb", "4")
    assert "OK" in row(relaxed.output, "VRAM in use")


def test_doctor_warns_when_something_else_is_working_the_gpu(machine):
    machine["load"] = GpuLoad({0: (97, 100, 99, 100, 98, 100)}, 2.6)
    result = run_doctor()
    assert result.exit_code == 0, result.output
    assert "WARN" in row(result.output, "GPU load")
    assert "OK" in row(result.output, "VRAM in use")  # memory alone would not have shown it
    assert "OK" in row(run_doctor("--load-warn-pct", "100").output, "GPU load")


def test_gpu_preflight_gives_a_job_the_two_checks_and_what_was_seen(machine):
    gpu, load, checks = doctor.gpu_preflight()
    assert (gpu, load) == (RTX_4090, IDLE)
    assert [(check.name, check.status) for check in checks] == [
        ("VRAM in use (GPU 0)", Status.OK),
        ("GPU load (GPU 0)", Status.OK),
    ]
    machine["gpu"] = dataclasses.replace(RTX_4090, used_mib=3000)
    machine["load"] = GpuLoad({0: (50, 60)}, 0.5)
    assert [check.status for check in doctor.gpu_preflight()[2]] == [Status.WARN, Status.WARN]


def test_gpu_preflight_fails_without_a_gpu(monkeypatch):
    monkeypatch.setattr(doctor, "probe_nvidia_smi", lambda: ((), None, "nvidia-smi not found"))
    gpu, _, checks = doctor.gpu_preflight()
    assert gpu is None
    assert [(check.name, check.status) for check in checks] == [("GPU", Status.FAIL)]
