"""The mock recognizer: what the runner's tests lean on."""

import subprocess
import sys
from pathlib import Path

import pytest

from asr_eval.models.base import Audio, Hypothesis
from asr_eval.models.mock import MockFailure, MockModel, batch_mark


def clips(*ids):
    return [Audio(id=utt_id, path=Path(f"{utt_id}.flac"), n_samples=16_000) for utt_id in ids]


def test_a_clip_knows_its_duration():
    assert Audio(id="x/a", path=Path("a.flac"), n_samples=24_000).duration_s == 1.5


def test_forced_runs_answer_from_the_table_in_order_and_detect_nothing():
    model = MockModel("mock", {"x/a": "uno", "x/b": "dos"})
    assert model.transcribe(clips("x/b", "x/a"), "es") == [
        Hypothesis(text="dos", detected_language=None, batch_s=0.0),
        Hypothesis(text="uno", detected_language=None, batch_s=0.0),
    ]
    assert model.calls == [(("x/b", "x/a"), "es")]


def test_auto_runs_report_a_detected_language():
    model = MockModel("mock", {"x/a": "uno", "x/b": "two"}, detected={"x/b": "en"})
    hyps = model.transcribe(clips("x/a", "x/b"), None)
    assert [hyp.detected_language for hyp in hyps] == ["und", "en"]


def test_fail_at_batch_raises_on_that_batch_and_only_then():
    model = MockModel("mock", {"x/a": "uno", "x/b": "dos"}, fail_at_batch=2)
    model.transcribe(clips("x/a"), "es")
    with pytest.raises(MockFailure, match="batch 2"):
        model.transcribe(clips("x/b"), "es")
    assert model.calls == [(("x/a",), "es")]  # the failed batch decoded nothing


def test_marked_text_depends_on_who_shares_the_batch():
    texts = {"x/a": "uno", "x/b": "dos", "x/c": "tres"}
    together = MockModel("mock", texts, mark_batches=True).transcribe(clips("x/a", "x/b"), "es")
    apart = MockModel("mock", texts, mark_batches=True).transcribe(clips("x/a", "x/c"), "es")
    assert together[0].text == f"uno #{batch_mark(clips('x/a', 'x/b'))}"
    assert together[0].text != apart[0].text
    assert batch_mark(clips("x/a", "x/b")) != batch_mark(clips("x/b", "x/a"))


def test_importing_the_mock_does_not_import_torch():
    # A mock run has to start fast: the kill-and-restart test launches it as a process.
    code = "import sys, asr_eval.models.mock; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
