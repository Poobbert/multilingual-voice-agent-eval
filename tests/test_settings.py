"""settings: project paths, .env loading and key status."""

import os
import re

from asr_eval import settings
from asr_eval.settings import KEYS, key_status, load_env_file


def test_project_root_holds_pyproject():
    assert (settings.PROJECT_ROOT / "pyproject.toml").is_file()


def test_key_status_is_booleans_only():
    environ = {"SET": "hf_x", "EMPTY": "", "BLANK": "   "}
    assert key_status(["SET", "EMPTY", "BLANK", "MISSING"], environ) == {
        "SET": True,
        "EMPTY": False,
        "BLANK": False,
        "MISSING": False,
    }


def test_load_env_file_never_overrides_the_environment(tmp_path, monkeypatch):
    env_file = tmp_path / "test.env"
    env_file.write_text("ONLY_IN_FILE=from-file\nALSO_IN_ENV=from-file\n")
    monkeypatch.setenv("ALSO_IN_ENV", "from-env")
    load_env_file(env_file)
    assert os.environ["ONLY_IN_FILE"] == "from-file"
    assert os.environ["ALSO_IN_ENV"] == "from-env"


def test_load_env_file_defaults_to_settings_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / "default.env"
    env_file.write_text("FROM_DEFAULT_FILE=1\n")
    monkeypatch.setattr(settings, "ENV_FILE", env_file)
    load_env_file()
    assert os.environ["FROM_DEFAULT_FILE"] == "1"


def test_missing_env_file_is_not_an_error(tmp_path):
    load_env_file(tmp_path / "absent.env")


def test_keys_match_env_example():
    text = (settings.PROJECT_ROOT / ".env.example").read_text()
    names = set(re.findall(r"^([A-Z][A-Z0-9_]*)=", text, flags=re.MULTILINE))
    assert names == {spec.name for spec in KEYS}
