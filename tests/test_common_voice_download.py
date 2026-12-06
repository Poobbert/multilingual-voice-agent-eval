"""Common Voice archives: the MDC session, the pinned-archive check and the CLI dry run."""

import copy
import hashlib
import io
import json
from contextlib import contextmanager

import pytest
import yaml
from typer.testing import CliRunner

from asr_eval import settings
from asr_eval.cli import app
from asr_eval.config import SlicesConfig
from asr_eval.data import common_voice
from asr_eval.data.download import DownloadError, HttpResponse, is_verified

ARCHIVE = b"pretend tar.gz " * 500
KEY = "mdc_SENTINEL_key_77"


def config_with_tiny_archive(content=ARCHIVE):
    raw = yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text())
    raw = copy.deepcopy(raw)
    raw["sources"]["common_voice"]["datasets"]["es"]["file"] = {
        "path": "cv-es.tar.gz",
        "size": len(content),
        "digest": "sha256:" + hashlib.sha256(content).hexdigest(),
    }
    return SlicesConfig.model_validate(raw)


class FakeMdc:
    """MDC's API plus the storage behind its presigned URLs."""

    def __init__(self, content=ARCHIVE, filename="cv-es.tar.gz"):
        self.content, self.filename = content, filename
        self.posts, self.gets = [], []

    def post(self, url, headers):
        self.posts.append((url, dict(headers)))
        body = {
            "downloadUrl": f"https://storage.example/{len(self.posts)}?sig=SECRET",
            "sizeBytes": str(len(self.content)),
            "checksum": hashlib.sha256(self.content).hexdigest(),
            "filename": self.filename,
            "expiresAt": "2026-11-10T00:00:00Z",
        }
        return 200, {}, json.dumps(body).encode()

    @contextmanager
    def get(self, url, headers):
        self.gets.append((url, dict(headers)))
        yield HttpResponse(200, {}, io.BytesIO(self.content))


def test_download_archive_through_mdc(tmp_path):
    config = config_with_tiny_archive()
    mdc = FakeMdc()
    lines = []
    common_voice.download_archives(
        config, tmp_path, api_key=KEY, http=mdc, log=lines.append, locales=["es"]
    )
    dest = tmp_path / "common_voice" / "cv-es.tar.gz"
    assert dest.read_bytes() == ARCHIVE
    assert is_verified(dest, config.sources.common_voice.datasets["es"].file)
    assert [url for url, _ in mdc.posts] == [
        "https://mozilladatacollective.com/api/datasets/cmu5kitx700pemi073feoiqqu/download"
    ]
    assert "Authorization" not in mdc.gets[0][1]  # presigned: no key sent to storage
    assert not any(KEY in line or "SECRET" in line for line in lines)

    # A second run is a no-op: no new MDC session.
    common_voice.download_archives(
        config, tmp_path, api_key=KEY, http=mdc, log=lines.append, locales=["es"]
    )
    assert len(mdc.posts) == 1


def test_a_different_archive_on_mdc_is_refused(tmp_path):
    config = config_with_tiny_archive()
    with pytest.raises(DownloadError, match="different archive"):
        common_voice.download_archives(
            config,
            tmp_path,
            api_key=KEY,
            http=FakeMdc(filename="cv-es-28.0.tar.gz"),
            log=lambda line: None,
            locales=["es"],
        )


def test_unknown_locale_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no Common Voice dataset"):
        common_voice.planned_downloads(config_with_tiny_archive(), tmp_path, ["fr"])


def test_cli_lists_data_commands():
    result = CliRunner().invoke(app, ["data", "--help"])
    assert result.exit_code == 0
    assert "download" in result.output


def test_cli_dry_run_lists_the_pinned_archives_without_network(tmp_path):
    result = CliRunner().invoke(
        app, ["data", "download", "common_voice", "--dry-run", "--data-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    # One line per locale that has a slice, then the total: read from the config, so adding
    # a locale there needs no change here.
    from asr_eval.config import CommonVoiceSlice, load_slices_config

    config = load_slices_config()
    used = {s.cv_locale for s in config.slices if isinstance(s, CommonVoiceSlice)}
    sizes = [d.file.size for loc, d in config.sources.common_voice.datasets.items() if loc in used]
    assert len(lines) == len(sizes) + 1
    assert "51.94 GB  to download" in lines[0]
    assert lines[-1].strip() == f"{sum(sizes) / 1e9:.2f} GB  total"
