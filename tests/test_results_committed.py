"""What is committed under results/: every run record validates, a comparison names two
committed runs, and no file there holds a recording ID, a speaker ID or a path to audio.

Only files git tracks are read, so scratch runs and hypotheses never enter.
"""

import json
import re
import subprocess

import pytest

from asr_eval import settings
from asr_eval.runs import ROOTS, RUN_FILE, SCORES_FILE, read_record

# A recording ID is "<source>/<native id>": a string that starts with its source. A slice
# name can hold a source's name too (zh-en/ascend/en), but it starts with a language.
RECORDING_ID = re.compile(
    r'"(fleurs|openslr|common_voice|ascend|speech-massive|slurp|massive-agents)/'
)


def tracked(pattern):
    listed = subprocess.run(
        ["git", "-C", str(settings.PROJECT_ROOT), "ls-files", "results"],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    return sorted(settings.PROJECT_ROOT / path for path in listed if path.endswith(pattern))


RECORDS = tracked(RUN_FILE)
EVERYTHING = tracked(".json")


def test_only_run_records_score_files_and_comparisons_are_committed_and_never_from_scratch():
    from asr_eval.comparison import COMPARISONS

    for path in tracked(""):
        relative = path.relative_to(settings.RESULTS_DIR)
        if relative.parts[0] == COMPARISONS:
            # results/comparisons/<baseline run>--<candidate run>.json, and nothing below it
            assert len(relative.parts) == 2 and re.fullmatch(r"[^/]+--[^/]+\.json", relative.name)
            continue
        assert relative.parts[0] in (ROOTS["full"], ROOTS["experiment"]), relative
        assert relative.name in (RUN_FILE, SCORES_FILE), relative


@pytest.mark.parametrize("path", RECORDS, ids=lambda path: path.parent.name)
def test_a_committed_run_validates_is_complete_and_sits_in_its_own_folder(path):
    record = read_record(path.parent)
    assert record.status == "complete"
    assert path.parent.name == record.run_id
    assert path.parent.parent.name == ROOTS[record.kind]
    assert record.kind != "scratch"
    # A run that is kept never started on a busy GPU: --allow-busy-gpu is refused for it.
    assert record.identity.imported is not None or record.sessions
    for session in record.sessions:
        assert not any(not reason.startswith("at the end") for reason in session.busy_gpu)
        # A kept run of a real model has a record of the GPU before it started, under the limit.
        assert session.gpu_before is not None
        samples = session.gpu_before.utilization_pct
        assert samples and sum(samples) / len(samples) <= 10


@pytest.mark.parametrize("path", EVERYTHING, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_no_recording_id_speaker_or_audio_path_is_in_a_committed_result(path):
    text = path.read_text(encoding="utf-8")
    json.loads(text)
    assert not RECORDING_ID.search(text), f"{path.name} holds what looks like a recording ID"
    assert "audio16k" not in text and ".flac" not in text
    assert not re.search(r"client_id|speaker_id|ref_text", text)


SCORES = tracked(SCORES_FILE)


@pytest.mark.parametrize("path", SCORES, ids=lambda path: path.parent.name)
def test_a_withheld_slice_has_totals_only_and_no_bucket_rests_on_a_few_recordings(path):
    from asr_eval.config import load_slices_config
    from asr_eval.scoring import MIN_BUCKET_UTTERANCES

    withheld = {spec.name for spec in load_slices_config().slices if spec.withheld}
    assert withheld == {"es-es/smassive/born-mexico", "es-es/smassive/born-spain"}
    scores = json.loads(path.read_text(encoding="utf-8"))
    for name, entry in scores["slices"].items():
        if name in withheld:
            # A breakdown of a birthplace slice, set beside the committed list of the slice
            # it is cut from, could show which recordings are in it.
            assert set(entry) <= {
                "language", "decode_language", "metric", "role", "manifest_sha256",
                "references_sha256", "rule", "n", "empty_hypotheses", "empty_references", "rows",
            }, name  # fmt: skip
            continue
        buckets = entry["duration_buckets"]
        assert sum(bucket["utterances"] for bucket in buckets.values()) == entry["n"]["utterances"]
        if len(buckets) > 1:
            assert min(b["utterances"] for b in buckets.values()) >= MIN_BUCKET_UTTERANCES, name


@pytest.mark.parametrize("path", SCORES, ids=lambda path: path.parent.name)
def test_a_flag_row_is_a_markets_own_and_never_rests_on_a_few_recordings(path):
    """Speech-MASSIVE's two extra rows. The row without the reported transcripts, set
    beside the headline, gives the removed recordings' counts by subtraction: at least ten
    are removed and ten stay. The row with the unvalidated recordings adds what the
    supplement slice's own entry already says, so that slice has to be in the file."""
    from asr_eval.config import load_slices_config
    from asr_eval.scoring import MIN_BUCKET_UTTERANCES, is_market, supplement_of

    config = load_slices_config()
    markets = {spec.name: spec for spec in config.slices if is_market(spec)}
    assert sorted(markets) == [
        "es-es/smassive", "fr-fr/smassive", "ko-kr/smassive", "pt-pt/smassive",
    ]  # fmt: skip
    scores = json.loads(path.read_text(encoding="utf-8"))
    for name, entry in scores["slices"].items():
        if name not in markets:
            assert "flag_rows" not in entry, name
            continue
        rows = entry["flag_rows"]
        assert set(rows) == {"without_transcript_reported", "with_unvalidated"}, name
        whole = entry["n"]["utterances"]
        for kind, row in rows.items():
            if set(row) == {"omitted"}:
                continue
            assert set(row) == {"n", "row"} and row["row"]["name"] == entry["rows"][0]["name"]
            assert set(row["n"]) == {"utterances", "clusters", "cluster_kind", "low_n"}
            size = row["n"]["utterances"]
            if kind == "without_transcript_reported":
                assert MIN_BUCKET_UTTERANCES <= size <= whole - MIN_BUCKET_UTTERANCES, name
            else:
                supplement = supplement_of(markets[name], config)
                assert supplement is not None and supplement.name in scores["slices"], name
                assert size == whole + scores["slices"][supplement.name]["n"]["utterances"]


# --- Nothing committed lets a withheld attribute be worked out -----------------------------
#
# A withheld slice (a birthplace slice) is a subset of a slice whose recordings are listed
# in git with their durations, and whose reference texts are public. Any figure about the
# subset is therefore an equation in who belongs to it. The rule, checked here on every
# committed file: a withheld slice shows its totals only, and those totals fit at least a
# million groups of its parent's recordings.

REPORT = json.loads((settings.MANIFESTS_DIR / "build_report.json").read_text(encoding="utf-8"))
# What the build report may say about one split of a withheld slice: counts and a checksum.
REPORT_TOTALS = {
    "pool", "excluded", "bad_audio", "capped_from", "utterances", "speakers", "sentences",
    "seconds", "meets_thresholds", "sha256",
}  # fmt: skip


def withheld_specs():
    from asr_eval.config import load_slices_config

    config = load_slices_config()
    return config, [spec for spec in config.slices if spec.withheld]


def test_how_many_groups_fit_on_a_worked_example():
    from asr_eval.scoring import MIN_FITTING_GROUPS_LOG10, fitting_groups_log10

    # 20 of 40 recordings, 100 s in all: C(40, 20) = 137,846,528,820 groups. The totals can
    # take 100,000 values of milliseconds times 40 x 500 = 20,000 values of tokens, which is
    # 2e9. About 69 groups fit each: log10 = 1.84. Far too few.
    assert fitting_groups_log10(20, 40, 100.0) == pytest.approx(1.838, abs=0.001)
    assert fitting_groups_log10(20, 40, 100.0) < MIN_FITTING_GROUPS_LOG10
    # A duration bucket that would leak: one recording of the five that are 8 s or longer.
    assert fitting_groups_log10(1, 5, 45.0) < 0
    # A small group, a group that is nearly everyone, everyone, and no one.
    for group in (2, 168, 170, 0):
        assert fitting_groups_log10(group, 170, 746.8) < MIN_FITTING_GROUPS_LOG10, group
    # The birthplace slices as they are: 33 and 81 of the 170 dev recordings.
    assert fitting_groups_log10(33, 170, 746.8) > 20
    assert fitting_groups_log10(81, 170, 746.8) > 30


@pytest.mark.parametrize("path", SCORES, ids=lambda path: path.parent.name)
def test_no_committed_score_file_lets_a_withheld_slice_be_worked_out(path):
    from asr_eval.scoring import withheld_problems

    config, _ = withheld_specs()
    scores = json.loads(path.read_text(encoding="utf-8"))
    assert withheld_problems(scores, config, REPORT) == []


def dev_suites():
    """The committed full dev runs that hold the birthplace slices: one per system. They are
    found by what they hold, not by their IDs, which change when a run is made again."""
    found = [json.loads(path.read_text(encoding="utf-8")) for path in SCORES]
    return [
        scores
        for scores in found
        if (scores["kind"], scores["split"]) == ("full", "dev")
        and "es-es/smassive/born-spain" in scores["slices"]
    ]


def test_some_committed_dev_run_holds_the_birthplace_slices():
    assert dev_suites()


@pytest.mark.parametrize("scores", dev_suites(), ids=lambda scores: scores["run_id"])
def test_the_check_catches_a_breakdown_of_a_withheld_slice_and_a_group_that_is_too_small(scores):
    """On every system's dev suite: the numbers below are the dev split's, 170 recordings
    of es-es/smassive, 33 of them in the Spain-born slice."""
    from asr_eval.scoring import withheld_problems

    config, _ = withheld_specs()
    spain = scores["slices"]["es-es/smassive/born-spain"]
    assert withheld_problems(scores, config, REPORT) == []
    # A breakdown that must not be there: a bucket of one recording, 7 reference words.
    spain["duration_buckets"] = {"8+": {"utterances": 1, "hits": 7, "subs": 0, "dels": 0, "ins": 0}}
    assert withheld_problems(scores, config, REPORT) == [
        "es-es/smassive/born-spain: holds ['duration_buckets'] beyond its totals"
    ]
    del spain["duration_buckets"]
    spain["n"]["utterances"] = 3  # totals only, but of three recordings
    (problem,) = withheld_problems(scores, config, REPORT)
    assert problem.startswith(
        "es-es/smassive/born-spain: its totals rest on 3 of es-es/smassive's 170"
    )
    # Without its parent in the file, the build report says how large the parent is.
    spain["n"]["utterances"] = 33
    del scores["slices"]["es-es/smassive"]
    assert withheld_problems(scores, config, REPORT) == []
    assert withheld_problems(scores, config, {}) == [
        f"es-es/smassive/born-{place}: nothing says how large es-es/smassive is, to judge it by"
        for place in ("mexico", "spain")
    ]


def test_the_build_report_gives_a_withheld_slice_counts_and_a_checksum_only():
    from asr_eval.scoring import MIN_FITTING_GROUPS_LOG10, fitting_groups_log10, parent_of

    config, withheld = withheld_specs()
    assert withheld
    for spec in withheld:
        entry = REPORT["slices"][spec.name]
        parent = REPORT["slices"][parent_of(spec, config).name]
        assert entry["withheld"] is True
        for split, counts in entry["splits"].items():
            assert set(counts) <= REPORT_TOTALS, (
                spec.name,
                split,
            )  # no list, no path, no breakdown
            assert all(isinstance(value, int) for value in counts["excluded"].values())
            whole = parent["splits"][split]
            fit = fitting_groups_log10(counts["utterances"], whole["utterances"], whole["seconds"])
            assert fit >= MIN_FITTING_GROUPS_LOG10, (spec.name, split)


COMPARISON_FILES = [path for path in EVERYTHING if path.parent.name == "comparisons"]


@pytest.mark.parametrize("path", COMPARISON_FILES, ids=lambda path: path.stem)
def test_a_committed_comparison_names_two_committed_runs_and_says_no_more_than_a_score_file(path):
    """A comparison can't be recomputed from a clone, so what ties it to its runs is checked:
    each run is committed, with the fingerprint the comparison names, and its score file
    was made from the same hypotheses under the same normalizer and metric versions."""
    from asr_eval.comparison import SLICE_KEYS, withheld_problems
    from asr_eval.runs import find_run

    config, _ = withheld_specs()
    comparison = json.loads(path.read_text(encoding="utf-8"))
    sides = comparison["baseline"], comparison["candidate"]
    assert path.name == f"{sides[0]['run_id']}--{sides[1]['run_id']}.json"
    for side in sides:
        run_dir = find_run(settings.RESULTS_DIR, side["run_id"])
        assert run_dir / RUN_FILE in RECORDS, f"{side['run_id']} is not a committed run"
        record = read_record(run_dir)
        assert (record.fingerprint, record.kind) == (side["fingerprint"], side["kind"])
        assert record.identity.split == comparison["split"]
        scores = json.loads((run_dir / SCORES_FILE).read_text(encoding="utf-8"))
        assert scores["hypotheses_sha256"] == side["hypotheses_sha256"], side["run_id"]
        assert scores["versions"] == comparison["versions"], side["run_id"]
    for name, entry in comparison["slices"].items():
        assert set(entry) <= SLICE_KEYS, name
        assert set(entry["n"]) == {"utterances", "clusters", "cluster_kind", "low_n", "scope"}
        assert entry["role"] != "supplement", name
    assert withheld_problems(comparison, config, REPORT) == []


def test_only_files_with_a_check_of_their_own_name_a_withheld_slice():
    # A new kind of committed file that says something about a withheld slice fails here,
    # until it is given a check like the two above and added to this list.
    _, withheld = withheld_specs()
    listed = subprocess.run(
        ["git", "-C", str(settings.PROJECT_ROOT), "ls-files"],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    checked = {"manifests/build_report.json"}
    naming = set()
    for name in listed:
        path = settings.PROJECT_ROOT / name
        if path.suffix not in {".json", ".jsonl", ".tsv", ".csv"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if any(spec.name in text for spec in withheld):
            naming.add(name)
    scores_and_records = {
        n for n in naming if n.startswith("results/") and n.endswith((RUN_FILE, SCORES_FILE))
    }
    # A comparison has the check above: totals only, and totals that hide the subset.
    comparisons = {str(path.relative_to(settings.PROJECT_ROOT)) for path in COMPARISON_FILES}
    assert naming - scores_and_records - comparisons <= checked
    for name in sorted(n for n in scores_and_records if n.endswith(RUN_FILE)):
        record = json.loads((settings.PROJECT_ROOT / name).read_text(encoding="utf-8"))
        for spec in withheld:
            about = record["identity"]["slices"].get(spec.name, {})
            assert set(about) <= {"manifest_sha256", "utterances", "decode_language"}, name
    # And a withheld slice has no list in git at all.
    for spec in withheld:
        assert not [name for name in listed if name.startswith(f"manifests/slices/{spec.name}/")]


def test_the_pattern_tells_a_recording_id_from_a_slice_name():
    for recording in ("ascend/ses1_spk3_L1_0.1_0.5", "speech-massive/es-ES/11", "fleurs/en_us/7"):
        assert RECORDING_ID.search(f'{{"id": "{recording}"}}')
    for slice_name in ("zh-en/ascend/en", "en/slurp/native", "es-es/smassive", "ja/fleurs"):
        assert not RECORDING_ID.search(f'{{"{slice_name}": {{}}}}')
