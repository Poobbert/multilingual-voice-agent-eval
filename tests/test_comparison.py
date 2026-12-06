"""Two runs compared slice by slice: a paired difference with its arithmetic, what can't be
compared, the gate's outcomes through the wiring, and what the file may hold.

Every text is invented (tests/run_fixture.py).
"""

import json
import re

import pytest
from no_rules import no_rules
from run_fixture import SLICES, make_world, mock_run
from typer.testing import CliRunner

from asr_eval.cli import app
from asr_eval.comparison import (
    SLICE_KEYS,
    CompareError,
    compare_runs,
    comparison_path,
    comparison_text,
    withheld_problems,
)
from asr_eval.runs import HYPS_FILE, read_hyps

METRICS = no_rules()  # the repo's settings, with no rule frozen
runner = CliRunner()

# The baseline's English: one word lost and one added in a2, nothing heard for a3. The
# candidate hears a3 and loses only the one word of a2.
BASELINE = {
    "fleurs/en_us/a2": "walruses borrow my umbrella twice",
    "fleurs/en_us/a3": "",
}
CANDIDATE = {"fleurs/en_us/a2": "walruses borrow my umbrella"}
# Spanish, one wrong word in every recording, and two.
ONE_WRONG = {
    "openslr/arf_1_01": "el búho azul pinta la corneta",
    "openslr/arf_1_02": "tres ranas cantan en el tejido",
    "openslr/arm_2_01": "mi abuela colecciona relojes raros",
}
TWO_WRONG = {
    "openslr/arf_1_01": "el búho gris pinta la corneta",
    "openslr/arf_1_02": "tres ranas saltan en el tejido",
    "openslr/arm_2_01": "mi abuela repara relojes raros",
}


def compare(world, baseline, candidate, config=None, **options):
    (before_dir, before), (after_dir, after) = baseline, candidate
    return compare_runs(
        before,
        read_hyps(before_dir / HYPS_FILE),
        after,
        read_hyps(after_dir / HYPS_FILE),
        slices_config=config or world.config,
        metrics_config=METRICS,
        report=world.report,
        data_dir=world.data_dir,
        manifests_dir=world.manifests_dir,
        **options,
    )


def rows(comparison, name):
    return {row["name"]: row for row in comparison["slices"][name]["rows"]}


def few_clusters(world, limit=2):
    """The world's config with the low-n line at two clusters, so that its tiny slices can
    carry a PASS or a FAIL."""
    rules = world.config.rules.model_copy(update={"low_n_clusters": limit})
    return world.config.model_copy(update={"rules": rules})


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    world = make_world(tmp_path_factory.mktemp("pair"), SLICES)
    baseline = mock_run(world, {**BASELINE, **TWO_WRONG})
    candidate = mock_run(world, {**CANDIDATE, **ONE_WRONG}, name="mock-b")
    return world, baseline, candidate


# --- A paired difference, with its arithmetic -------------------------------------------


def test_english_candidate_against_baseline_on_a_worked_example(pair):
    # Errors over reference words, by sentence (FLEURS has no speakers; a3 and a4 share one):
    #   sentence 1: a1, 7 words: baseline 0, candidate 0
    #   sentence 2: a2, 5 words: baseline 2 (one lost, one added), candidate 1 (one lost)
    #   sentence 3: a3 and a4, 10 words: baseline 4 (a3 not heard), candidate 0
    # Baseline 6/22, candidate 1/22: the difference is -5/22, and relative to 6/22 it is -5/6.
    comparison = compare(*pair)
    wer = rows(comparison, "en/fleurs")["wer"]
    assert wer["baseline"] == 6 / 22
    assert wer["candidate"] == 1 / 22
    assert wer["delta"]["point"] == pytest.approx(-5 / 22)
    assert wer["relative"]["point"] == pytest.approx(-5 / 6)
    # The interval, from the three sentences. A resample that draws sentence 1 three times
    # shows no difference at all, and that happens once in 27 draws: more often than the
    # 2.5% beyond the interval's upper end. So the upper end is 0, and the interval does
    # not exclude it. The lower end is three draws of sentence 3: 12/30 against 0.
    assert wer["delta"]["high"] == 0
    assert wer["delta"]["low"] == pytest.approx(-0.4)
    assert wer["excludes_zero"] is False
    assert wer["resamples"] == 10_000
    assert comparison["slices"]["en/fleurs"]["n"] == {
        "utterances": 4, "clusters": 3, "cluster_kind": "sentence", "low_n": True, "scope": None,
    }  # fmt: skip


def test_spanish_twice_the_errors_in_every_cluster_is_half_whatever_is_drawn(pair):
    # Baseline two wrong words in each of three recordings, candidate one: 6/17 and 3/17.
    # Each speaker's errors halve, so every resample gives the same relative change.
    wer = rows(compare(*pair), "es/slr/ar")["wer"]
    assert (wer["baseline"], wer["candidate"]) == (6 / 17, 3 / 17)
    assert wer["relative"] == {
        "point": pytest.approx(-0.5),
        "low": pytest.approx(-0.5),
        "high": pytest.approx(-0.5),
    }
    assert wer["excludes_zero"] is True


def test_every_row_of_a_slice_is_compared_and_an_untouched_slice_shows_no_change(pair):
    comparison = compare(*pair)
    assert list(rows(comparison, "en/fleurs")) == [
        "wer",
        "wer_no_number_step",
        "wer_parentheses_keep",
    ]
    assert list(rows(comparison, "ja/cv"))[:2] == ["cer", "reading_cer"]
    cer = rows(comparison, "ja/cv")["cer"]
    assert (cer["baseline"], cer["candidate"], cer["delta"]["point"]) == (0, 0, 0)
    assert cer["relative"]["point"] is None  # no change can be stated against a rate of 0


def test_the_file_names_both_runs_and_is_the_same_bytes_every_time(pair):
    world, (before_dir, before), (after_dir, after) = pair
    options = {"slices_config": world.config, "metrics_config": METRICS, "report": world.report,
               "data_dir": world.data_dir, "manifests_dir": world.manifests_dir}  # fmt: skip
    text = comparison_text(before_dir, before, after_dir, after, **options)
    assert text == comparison_text(before_dir, before, after_dir, after, **options)
    comparison = json.loads(text)
    assert comparison["baseline"]["run_id"] == before.run_id
    assert comparison["candidate"]["run_id"] == after.run_id
    assert comparison["baseline"]["fingerprint"] == before.fingerprint
    assert (comparison["baseline"]["model"], comparison["candidate"]["model"]) == (
        "mock",
        "mock-b",
    )
    assert comparison["split"] == "dev"
    assert comparison["versions"]["norm"] == "4"
    assert comparison["verdict"] is None
    assert comparison["settings"]["gate"] is False
    assert comparison_path(world.results_dir, before, after) == (
        world.results_dir / "scratch" / "comparisons" / f"{before.run_id}--{after.run_id}.json"
    )


def test_no_utterance_id_speaker_or_text_is_in_the_file(pair):
    world, (before_dir, before), (after_dir, after) = pair
    text = json.dumps(compare(world, (before_dir, before), (after_dir, after)))
    for clips in SLICES.values():
        for clip in clips:
            assert clip.id not in text
            assert clip.text not in text
            assert clip.speaker is None or f'"{clip.speaker}"' not in text
    assert not re.search(r"seconds|duration", text)


def test_a_supplement_slice_is_never_compared(tmp_path):
    from run_fixture import SMASSIVE, Clip

    extra = (
        Clip("speech-massive/es-ES/14", "cierra la ventana", "p-04", 0.4, {"massive_id": "14"}),
    )
    slices = {"es-es/smassive": SMASSIVE, "es-es/smassive/unvalidated": extra}
    world = make_world(tmp_path, slices)
    comparison = compare(world, mock_run(world), mock_run(world, name="mock-b"))
    assert list(comparison["slices"]) == ["es-es/smassive"]
    alone = make_world(tmp_path / "alone", {"es-es/smassive/unvalidated": extra})
    with pytest.raises(CompareError, match="supplement slices only"):
        compare(alone, mock_run(alone), mock_run(alone, name="mock-b"))


# --- What can't be compared -------------------------------------------------------------


def test_what_cannot_be_compared(tmp_path, pair):
    world, baseline, candidate = pair
    with pytest.raises(CompareError, match="not compared with itself"):
        compare(world, baseline, baseline)
    with pytest.raises(CompareError, match="pass --gate with --target"):
        compare(world, baseline, candidate, targets=("en/*",))
    with pytest.raises(CompareError, match="no compared slice matches the target"):
        compare(world, baseline, candidate, gate=True, targets=("ko/*",))
    # another split holds other recordings
    other = make_world(tmp_path / "test", SLICES, split="test")
    with pytest.raises(CompareError, match="they hold different recordings"):
        compare(world, baseline, mock_run(other, split="test"))
    # a limited run holds a sample
    with pytest.raises(CompareError, match="limited differently"):
        compare(world, baseline, mock_run(world, name="mock-c", limit=1))
    # no slice in common
    english = mock_run(world, name="mock-d", patterns=("en/*",))
    japanese = mock_run(world, name="mock-e", patterns=("ja/*",))
    with pytest.raises(CompareError, match="share no slice"):
        compare(world, english, japanese)
    # a run that is not finished
    running_dir, running = mock_run(world, name="mock-f")
    unfinished = running.model_copy(update={"status": "running"})
    with pytest.raises(CompareError, match="is not complete"):
        compare(world, baseline, (running_dir, unfinished))


def test_runs_that_share_some_slices_are_compared_on_those(pair):
    world, baseline, _ = pair
    english = mock_run(world, CANDIDATE, name="mock-g", patterns=("en/*",))
    comparison = compare(world, baseline, english)
    assert list(comparison["slices"]) == ["en/fleurs"]
    assert rows(comparison, "en/fleurs")["wer"]["candidate"] == 1 / 22


def test_hypotheses_that_are_not_on_this_machine_stop_the_comparison(tmp_path):
    world = make_world(tmp_path, SLICES)
    (before_dir, before), (after_dir, after) = mock_run(world), mock_run(world, name="mock-b")
    (after_dir / HYPS_FILE).unlink()
    with pytest.raises(CompareError, match="is not on this machine"):
        comparison_text(
            before_dir, before, after_dir, after, slices_config=world.config,
            metrics_config=METRICS, report=world.report, data_dir=world.data_dir,
            manifests_dir=world.manifests_dir,
        )  # fmt: skip


def test_a_test_split_is_compared_only_once_its_rules_are_frozen(tmp_path):
    from asr_eval.scoring import NotFrozen

    world = make_world(tmp_path, SLICES, split="test")
    runs = mock_run(world, split="test"), mock_run(world, name="mock-b", split="test")
    with pytest.raises(NotFrozen, match="not frozen for en, es, ja, zh-en"):
        compare(world, *runs)


# --- The gate, through the wiring --------------------------------------------------------


def test_every_slice_here_is_low_n_so_the_gate_calls_none_of_them(pair):
    comparison = compare(*pair, gate=True)
    gates = {name: entry["gate"] for name, entry in comparison["slices"].items() if "gate" in entry}
    assert {gate["outcome"] for gate in gates.values()} == {"INCONCLUSIVE"}
    assert all(gate["tags"] == ["low-n"] for gate in gates.values())
    assert comparison["settings"]["error_rate_margin"] == 0.05
    assert comparison["verdict"] is None  # no target, no SHIP or HOLD
    # The comparability slice is compared and never gated.
    assert "gate" not in comparison["slices"]["zh-en/ascend-official"]
    assert "zh-en/ascend-official" not in gates


def test_pass_fail_and_ship_or_hold_with_the_low_n_line_moved_down(pair):
    world, baseline, candidate = pair
    config = few_clusters(world)
    better = compare(world, baseline, candidate, config, gate=True, targets=("es/slr/*",))
    spanish = better["slices"]["es/slr/ar"]["gate"]
    # Half the errors in every resample: the interval is -50% to -50%, far inside the margin.
    assert (spanish["outcome"], spanish["regression"]) == ("PASS", pytest.approx(-0.5))
    assert spanish["tags"] == []
    # English improved too, but one resample in 27 shows no change: a PASS, since the
    # interval's upper end is at 0 and under the margin, and not an established gain.
    assert better["slices"]["en/fleurs"]["gate"]["outcome"] == "PASS"
    # One conversation is still under two clusters.
    assert better["slices"]["zh-en/ascend/en"]["gate"]["tags"] == ["low-n"]
    verdict = better["verdict"]
    assert (verdict["verdict"], verdict["target_slices"]) == ("SHIP", ["es/slr/ar"])
    assert verdict["established"] == ["es/slr/ar"]
    assert verdict["failed"] == []
    assert "zh-en/ascend/en" in verdict["open_risks"]

    worse = compare(world, candidate, baseline, config, gate=True, targets=("es/slr/*",))
    spanish = worse["slices"]["es/slr/ar"]["gate"]
    # Twice the errors in every resample: +100%, beyond the margin, and 0 is excluded.
    assert (spanish["outcome"], spanish["regression"]) == ("FAIL", pytest.approx(1.0))
    # English fails as well. A change can be stated only in a resample that holds sentence
    # 2, the one place the new baseline has an error, and there the candidate has at least
    # twice as many: every such resample is +100% or more. The target's slices come first.
    english = worse["slices"]["en/fleurs"]["gate"]
    assert english["outcome"] == "FAIL" and english["low"] >= 1.0
    assert worse["verdict"]["verdict"] == "HOLD"
    assert worse["verdict"]["failed"] == ["es/slr/ar", "en/fleurs"]


# --- A withheld slice ----------------------------------------------------------------------


def test_a_withheld_slice_gets_what_every_slice_gets_and_its_totals_must_hide_it(pair):
    world, _, _ = pair
    comparison = compare(*pair, gate=True)
    for entry in comparison["slices"].values():
        assert set(entry) <= SLICE_KEYS
    born = comparison["slices"]["es-es/smassive/born-mexico"]
    assert set(born["n"]) == {"utterances", "clusters", "cluster_kind", "low_n", "scope"}
    # The parent's size comes from the build report: 81 of 170 recordings fit, 2 of 3 do not.
    report = {"slices": {"es-es/smassive": {"splits": {"dev": {"utterances": 170,
                                                              "seconds": 746.8}}}}}  # fmt: skip
    born["n"]["utterances"] = 81
    assert withheld_problems(comparison, world.config, report) == []
    born["n"]["utterances"] = 2
    report["slices"]["es-es/smassive"]["splits"]["dev"]["utterances"] = 3
    (problem,) = withheld_problems(comparison, world.config, report)
    assert problem.startswith("es-es/smassive/born-mexico: its totals rest on 2 of")
    born["by_speaker"] = {}
    assert (
        "holds ['by_speaker'] beyond its totals"
        in withheld_problems(comparison, world.config, report)[0]
    )
    assert withheld_problems(comparison, world.config, {}) == [
        "es-es/smassive/born-mexico: holds ['by_speaker'] beyond its totals",
        "es-es/smassive/born-mexico: nothing says how large es-es/smassive is, to judge it by",
    ]


# --- The command ---------------------------------------------------------------------------


def test_compare_end_to_end(tmp_path):
    world = make_world(tmp_path, SLICES)
    dirs = ["--data-dir", str(world.data_dir), "--manifests-dir", str(world.manifests_dir),
            "--results-dir", str(world.results_dir)]  # fmt: skip
    ids = []
    for tag in ("a", "b"):
        command = ["run", "--model", "mock", "--slices", "*", "--tag", tag, *dirs]
        result = runner.invoke(app, command, env={"COLUMNS": "200"})
        assert result.exit_code == 0, result.output
        ids.append(
            next(line for line in result.output.splitlines() if line.startswith("run_id: "))[8:]
        )
    missing = runner.invoke(app, ["compare", *ids, "--check", *dirs])
    assert missing.exit_code == 1
    made = runner.invoke(app, ["compare", *ids, "--gate", *dirs], env={"COLUMNS": "200"})
    assert made.exit_code == 0, made.output
    path = world.results_dir / "scratch" / "comparisons" / f"{ids[0]}--{ids[1]}.json"
    assert path.is_file()
    assert "INCONCLUSIVE" in made.output and "low-n" in made.output
    assert "a verdict needs the target market's slices" in made.output
    check = runner.invoke(app, ["compare", *ids, "--gate", "--check", *dirs])
    assert check.exit_code == 0 and "is up to date" in check.output
    # Without --gate it is another file's worth of content: the check says so.
    assert runner.invoke(app, ["compare", *ids, "--check", *dirs]).exit_code == 1
    unknown = runner.invoke(app, ["compare", ids[0], "no-such-run", *dirs])
    assert unknown.exit_code == 1 and "no run 'no-such-run'" in unknown.output
