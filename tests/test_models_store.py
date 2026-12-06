"""Pinned model files: fetched through the verified download, with no token and the disk guard."""

import hashlib
import io
from contextlib import contextmanager
from pathlib import Path

import pytest
from typer.testing import CliRunner

from asr_eval.cli import app
from asr_eval.config import WhisperModel, load_models_config
from asr_eval.data.download import DownloadError, HttpResponse, file_digest, hf_url
from asr_eval.diskspace import DiskSpaceError, SpaceGuard
from asr_eval.models.store import (
    ModelMissing,
    fetch_model,
    missing_files,
    model_dir,
    require_model,
)

FILES = {"config.json": b'{"d_model": 16}\n', "model.safetensors": bytes(range(256)) * 20}
REVISION = "a" * 40
BASE = f"https://huggingface.co/acme/tiny-asr/resolve/{REVISION}/"


def spec(files=FILES):
    pins = [
        {"path": path, "size": len(data), "digest": "sha256:" + hashlib.sha256(data).hexdigest()}
        for path, data in files.items()
    ]
    return WhisperModel(
        backend="whisper_hf",
        repo_id="acme/tiny-asr",
        revision=REVISION,
        license="Apache-2.0",
        dtype="float16",
        batch_size=8,
        files=pins,
    )


class Hub:
    """A fake Hugging Face that serves FILES and remembers every request."""

    def __init__(self, files=FILES):
        self.files = {BASE + path: data for path, data in files.items()}
        self.requests = []

    @contextmanager
    def get(self, url, headers):
        self.requests.append((url, dict(headers)))
        if url not in self.files:
            yield HttpResponse(404, {}, io.BytesIO(b""))
            return
        start = (
            int(headers["Range"].removeprefix("bytes=").rstrip("-")) if "Range" in headers else 0
        )
        yield HttpResponse(206 if start else 200, {}, io.BytesIO(self.files[url][start:]))


def fetch(tmp_path, hub, model=None, **options):
    lines = []
    folder = fetch_model(
        "tiny-asr", model or spec(), tmp_path, http=hub, log=lines.append, **options
    )
    return folder, lines


def test_a_model_url_is_not_a_dataset_url():
    assert hf_url("acme/tiny-asr", REVISION, "config.json", model=True) == BASE + "config.json"
    assert "/datasets/acme/x/resolve/" in hf_url("acme/x", REVISION, "a.tsv")


def test_files_land_under_repo_and_revision_and_are_verified(tmp_path):
    assert [remote.path for remote in missing_files(tmp_path, spec())] == list(FILES)
    hub = Hub()
    folder, _ = fetch(tmp_path, hub)
    assert folder == model_dir(tmp_path, spec()) == tmp_path / "acme/tiny-asr" / REVISION
    for path, data in FILES.items():
        assert (folder / path).read_bytes() == data
    assert missing_files(tmp_path, spec()) == []
    assert require_model(tmp_path, "tiny-asr", spec()) == folder
    assert sorted(url for url, _ in hub.requests) == sorted(BASE + path for path in FILES)


def test_no_token_is_sent_even_when_one_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_SENTINEL_never_sent")
    hub = Hub()
    fetch(tmp_path, hub)
    for _, headers in hub.requests:
        assert "authorization" not in {name.lower() for name in headers}
        assert "SENTINEL" not in str(headers)


def test_a_second_fetch_asks_for_nothing(tmp_path):
    fetch(tmp_path, Hub())
    again = Hub()
    _, lines = fetch(tmp_path, again)
    assert again.requests == []
    assert lines == ["tiny-asr: all 2 files are downloaded and verified"]


def test_the_disk_guard_refuses_before_any_request(tmp_path):
    hub = Hub()
    tight = SpaceGuard(reserve_bytes=1000, free=lambda path: (5000, "/mnt/c"))
    with pytest.raises(DiskSpaceError, match="fetching tiny-asr needs"):
        fetch(tmp_path, hub, guard=tight)  # 5,136 bytes would leave less than the reserve
    assert hub.requests == []
    roomy = SpaceGuard(reserve_bytes=1000, free=lambda path: (50_000, "/mnt/c"))
    _, lines = fetch(tmp_path, hub, guard=roomy)
    assert lines[0].startswith("disk: fetching tiny-asr:")


def test_a_file_that_does_not_match_its_pin_is_refused_and_removed(tmp_path):
    tampered = Hub({**FILES, "model.safetensors": bytes(5120)})  # the right size, other bytes
    with pytest.raises(DownloadError, match=r"model.safetensors: digest sha256:"):
        fetch(tmp_path, tampered)
    folder = model_dir(tmp_path, spec())
    assert not (folder / "model.safetensors").exists()
    assert [remote.path for remote in missing_files(tmp_path, spec())] == ["model.safetensors"]


def test_a_run_is_told_how_to_fetch_what_is_missing(tmp_path):
    with pytest.raises(ModelMissing) as error:
        require_model(tmp_path, "tiny-asr", spec())
    assert "2 of 2 pinned files are not on disk" in str(error.value)
    assert "uv run asr-eval models fetch tiny-asr" in str(error.value)


def test_a_changed_file_on_disk_no_longer_counts_as_fetched(tmp_path):
    folder, _ = fetch(tmp_path, Hub())
    (folder / "config.json").write_bytes(b"{}")  # another size: the marker no longer vouches
    assert [remote.path for remote in missing_files(tmp_path, spec())] == ["config.json"]


def test_before_a_load_every_file_is_hashed_again(tmp_path):
    # The marker says the file was right once. Other bytes of the same size since then
    # would pass a check of size and marker, and decode as something that was never pinned.
    folder, _ = fetch(tmp_path, Hub())
    lines = []
    assert require_model(tmp_path, "tiny-asr", spec(), lines.append) == folder
    assert lines == ["tiny-asr: 2 pinned files hashed again, 0.00 GB"]
    (folder / "model.safetensors").write_bytes(bytes(5120))  # the same size, other bytes
    assert missing_files(tmp_path, spec()) == []  # size and marker still agree
    with pytest.raises(ModelMissing, match=r"model.safetensors is not the pinned file \(digest"):
        require_model(tmp_path, "tiny-asr", spec())


def test_a_file_the_config_does_not_pin_is_refused(tmp_path):
    folder, _ = fetch(tmp_path, Hub())
    (folder / "adapter_config.json").write_text("{}")  # a library might pick this up
    with pytest.raises(ModelMissing, match=r"does not pin: \['adapter_config.json'\]"):
        require_model(tmp_path, "tiny-asr", spec())
    (folder / "adapter_config.json").unlink()
    assert require_model(tmp_path, "tiny-asr", spec()) == folder  # the markers are no such file


def test_every_pinned_model_in_the_repo_config_names_what_a_load_needs():
    for name, model in load_models_config().models.items():
        if model.backend == "mock":
            continue
        paths = {remote.path for remote in model.files}
        assert "config.json" in paths, name
        assert any(path.endswith(".safetensors") for path in paths), name
        # Weights in other formats are never pinned: nothing loads them.
        assert not any(path.endswith((".bin", ".msgpack", ".h5", ".pt")) for path in paths), name
        assert all(remote.digest.startswith(("sha256:", "git-sha1:")) for remote in model.files)


def test_git_blob_digests_are_checked_as_hugging_face_lists_them(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b"hello\n")
    # `git hash-object` of a file holding "hello\n".
    assert file_digest(path, "git-sha1") == "git-sha1:ce013625030ba8dba906f756967f9e9ca394464a"


def test_the_dry_run_lists_sizes_and_downloads_nothing(tmp_path):
    result = CliRunner().invoke(
        app, ["models", "fetch", "whisper-tiny", "--dry-run", "--data-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "whisper-tiny  (Apache-2.0)" in result.output
    assert "0.16 GB to download" in result.output
    assert not Path(tmp_path / "models").exists()
    unknown = CliRunner().invoke(app, ["models", "fetch", "mock", "--dry-run"])
    assert unknown.exit_code == 2
    assert "not a pinned model" in unknown.output
