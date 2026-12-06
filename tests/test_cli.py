"""The CLI entry point."""

from typer.testing import CliRunner

from asr_eval import __version__
from asr_eval.cli import app

runner = CliRunner()


def test_help_runs():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Multilingual ASR evaluation harness" in result.output


def test_help_lists_doctor():
    result = runner.invoke(app, ["--help"])
    assert "doctor" in result.output


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"asr-eval {__version__}"


def test_anchor_commands_are_listed():
    result = runner.invoke(app, ["anchor", "--help"])
    assert result.exit_code == 0
    assert "kit" in result.output and "import-memo" in result.output


def test_anchor_import_memo_needs_the_speakers_list(tmp_path):
    result = runner.invoke(
        app, ["anchor", "import-memo", "S03", str(tmp_path / "memo.m4a"), "--kit", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "no list for S03" in result.output
