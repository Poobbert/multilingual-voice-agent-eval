"""Voice Memo import on recordings synthesized at test time: tones for speech, near-silence
for the pauses. No speech recognition is involved anywhere."""

import itertools
import json

import numpy as np
import pytest

from asr_eval.anchor.memo import (
    FIX_HEADER,
    MediaInfo,
    MemoError,
    Segment,
    Sentence,
    Step,
    align,
    mora_count,
    plan_import,
    probe_media,
    read_fix,
    save_clips,
    short_sounds,
    split_on_silence,
    unresolved,
    write_check_page,
    write_review,
    write_wav,
)

RATE = 16_000


def recording(parts, rate=RATE):
    """`parts` is a list of ("tone" | "quiet", seconds). Quiet has a faint noise floor."""
    rng = np.random.default_rng(7)
    out = []
    for kind, seconds in parts:
        n = int(seconds * rate)
        noise = 0.0005 * rng.standard_normal(n)
        if kind == "tone":
            noise = noise + 0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / rate)
        out.append(noise.astype(np.float32))
    return np.concatenate(out)


def info(samples, rate=RATE):
    return MediaInfo("mov,mp4,m4a", "aac", rate, 1, 64_000, len(samples) / rate)


# Four sentences whose length in morae is 6, 12, 6 and 18.
TEXTS = ["窓を閉めて", "窓を閉めて窓を閉めて", "窓を閉めて", "窓を閉めて窓を閉めて窓を閉めて"]
SENTENCES = [Sentence(n, str(100 + n), text) for n, text in enumerate(TEXTS, start=1)]
SPOKEN = [1.0, 2.0, 1.0, 3.0]  # seconds each takes to read, in proportion


def memo(extra=None, joined=()):
    """The four sentences with 2 s pauses. `extra` = (after sentence k, seconds) adds a stray
    sound; `joined` lists sentences read with no pause before the next one."""
    parts = [("quiet", 1.0)]
    for position, seconds in enumerate(SPOKEN, start=1):
        parts.append(("tone", seconds))
        parts.append(("quiet", 0.2 if position in joined else 2.0))
        if extra and extra[0] == position:
            parts += [("tone", extra[1]), ("quiet", 2.0)]
    return recording(parts)


def test_mora_count_follows_the_reading():
    assert mora_count("窓を閉めて") == 6  # ma-do-o-shi-me-te
    assert mora_count("東京") == 4  # to-o-kyo-o: the small ョ doesn't count
    assert mora_count("7") == 1


def test_split_finds_each_sentence_and_keeps_a_little_quiet_around_it():
    segments = split_on_silence(memo(), RATE)
    assert len(segments) == 4
    assert [round(s.seconds, 1) for s in segments] == [1.6, 2.6, 1.6, 3.6]  # speech + 2 x 0.3 s
    assert segments[0].start_s == pytest.approx(0.7, abs=0.03)
    assert all(a.end_s <= b.start_s for a, b in itertools.pairwise(segments))


def test_split_ignores_clicks_and_keeps_short_pauses_inside_a_sentence():
    parts = [("quiet", 1), ("tone", 1.0), ("quiet", 0.4), ("tone", 1.0), ("quiet", 2),
             ("tone", 0.1), ("quiet", 2), ("tone", 1.5), ("quiet", 1)]  # fmt: skip
    segments = split_on_silence(recording(parts), RATE)
    assert len(segments) == 2  # the 0.4 s pause doesn't split; the 0.1 s click is dropped
    assert segments[0].seconds == pytest.approx(3.0, abs=0.05)
    assert short_sounds(recording(parts), RATE) == 1  # the click is left out, and counted


def test_split_of_silence_or_steady_noise_finds_nothing():
    assert split_on_silence(recording([("quiet", 3)]), RATE) == []
    assert split_on_silence(np.zeros(0, dtype=np.float32), RATE) == []


def test_align_reads_matching_lengths_one_to_one():
    assert align([1, 2, 1, 3], [6, 12, 6, 18]) == [Step((i,), (i,)) for i in range(4)]
    assert align([], [6]) == [Step((), (0,))]
    assert align([1.0], []) == [Step((0,), ())]


@pytest.mark.parametrize(
    "durations",
    [
        [1, 2, 0.4, 1, 3],  # a stray sound after sentence 2
        [1, 3, 3],  # sentences 2 and 3 in one clip
        [1, 2, 3],  # sentence 3 wasn't read
        [1, 0.9, 1.1, 1, 3],  # a long pause inside sentence 2
    ],
)
def test_align_accounts_for_every_clip_and_sentence_and_marks_what_is_odd(durations):
    steps = align(durations, [6, 12, 6, 18])
    assert [i for step in steps for i in step.segments] == list(range(len(durations)))
    assert [j for step in steps for j in step.sentences] == [0, 1, 2, 3]
    assert any(not step.plain for step in steps)
    assert unresolved(steps)  # something is always left for the operator's ear


def test_unresolved_marks_the_odd_steps_and_their_neighbours():
    steps = [Step((0,), (0,)), Step((1,), (1,)), Step((2,), ()), Step((3,), (2,)), Step((4,), (3,))]
    assert unresolved(steps) == [1, 2, 3]
    assert unresolved(steps[:2]) == []
    assert unresolved(steps[:2], doubtful=[0]) == [0, 1]  # a poor fit is checked by ear too


def test_matching_counts_are_mapped_in_order_and_saved(tmp_path):
    samples = memo()
    plan = plan_import("S03", tmp_path / "memo.m4a", SENTENCES, samples, info(samples))
    assert not plan.needs_review and plan.how == "in order"
    result = save_clips(plan, samples, tmp_path / "recordings", device="iPhone 14")
    assert result == {"saved": 4, "missing": 0, "skipped": 0}
    folder = tmp_path / "recordings" / "S03"
    assert sorted(p.name for p in folder.glob("*.wav")) == [f"S03_10{n}.wav" for n in (1, 2, 3, 4)]
    events = [json.loads(line) for line in (folder / "session_log.jsonl").read_text().splitlines()]
    device, *clips = events
    assert device["event"] == "device" and device["method"] == "memo"
    assert (device["device"], device["source_codec"], device["clips_found"]) == (
        "iPhone 14",
        "aac",
        4,
    )
    assert [c["seconds"] for c in clips] == pytest.approx([1.6, 2.6, 1.6, 3.6], abs=0.05)
    assert {c["mapping"] for c in clips} == {"in order"}
    assert all(c["source_file"] == "memo.m4a" and c["speaker"] == "S03" for c in clips)


def test_a_stray_sound_goes_to_review_and_nothing_is_saved_until_it_is_fixed(tmp_path):
    samples = memo(extra=(2, 0.5))  # a cough after sentence 2: clip 3 of 5
    plan = plan_import("S03", tmp_path / "memo.m4a", SENTENCES, samples, info(samples))
    assert plan.needs_review and plan.how == "by length"
    assert len(plan.segments) == 5
    assert plan.mapping == {0: (0,), 1: (1,)}  # sentences 1 and 2 are clear
    assert plan.review_segments == [2, 3, 4]  # the cough and what follows it
    assert [SENTENCES[i].n for i in plan.review_sentences] == [3, 4]
    fix_path = write_review(plan, samples, tmp_path / "review")
    assert sorted(p.name for p in (tmp_path / "review").iterdir()) == [
        "fix.tsv",
        "index.html",
        "seg_003.wav",
        "seg_004.wav",
        "seg_005.wav",
    ]
    text = fix_path.read_text(encoding="utf-8")
    assert "mado o shimete" in text  # each sentence comes with its romaji
    rows = [r for r in text.splitlines() if not r.startswith("#") and r != FIX_HEADER]
    assert [r.split("\t")[0] for r in rows] == ["003", "004", "005"]
    assert all(r.split("\t")[4] == "" for r in rows)  # the answer column is left empty
    page = (tmp_path / "review" / "index.html").read_text(encoding="utf-8")
    assert 'src="seg_003.wav"' in page and "machine-made" in page
    assert not (tmp_path / "recordings").exists()

    with pytest.raises(MemoError, match="clip 003 has no answer yet"):
        read_fix(fix_path, plan)
    fix_path = fix_with(plan, samples, tmp_path / "review", {"003": "-", "004": "3", "005": "4"})
    by_ear = read_fix(fix_path, plan)
    assert by_ear == {2: (3,), 3: (4,)}
    result = save_clips(plan, samples, tmp_path / "recordings", by_ear=by_ear)
    assert result == {"saved": 4, "missing": 0, "skipped": 0}
    log = (tmp_path / "recordings" / "S03" / "session_log.jsonl").read_text().splitlines()
    clips = {e["id"]: e for e in map(json.loads, log) if e["event"] == "clip"}
    assert {i: e["mapping"] for i, e in clips.items()} == {
        "101": "by length",
        "102": "by length",
        "103": "by ear",
        "104": "by ear",
    }
    # The cough is in no clip: each saved clip is as long as its own sentence.
    assert [clips[i]["seconds"] for i in ("101", "102", "103", "104")] == pytest.approx(
        [1.6, 2.6, 1.6, 3.6], abs=0.05
    )


def fix_with(plan, samples, folder, answers):
    """Write the review folder, then fill in the answer column as the operator would."""
    fix_path = write_review(plan, samples, folder)
    lines = []
    for row in fix_path.read_text(encoding="utf-8").splitlines():
        key = row.split("\t")[0]
        lines.append(row + answers[key] if key in answers else row)
    fix_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return fix_path


def test_fix_file_mistakes_are_reported(tmp_path):
    samples = memo(extra=(2, 0.5))
    plan = plan_import("S03", tmp_path / "memo.m4a", SENTENCES, samples, info(samples))
    bad_number = fix_with(plan, samples, tmp_path / "a", {"003": "9", "004": "-", "005": "4"})
    with pytest.raises(MemoError, match=r"says '9'; the sentences in this stretch are \[3, 4\]"):
        read_fix(bad_number, plan)
    apart = fix_with(plan, samples, tmp_path / "b", {"003": "3", "004": "4", "005": "3"})
    with pytest.raises(MemoError, match="clips that aren't next to each other"):
        read_fix(apart, plan)
    joined = fix_with(plan, samples, tmp_path / "c", {"003": "3", "004": "3", "005": "4"})
    assert read_fix(joined, plan) == {2: (2, 3), 3: (4,)}  # two clips joined into sentence 3


def test_two_sentences_in_one_clip_are_left_for_the_operator_and_can_end_up_missing(tmp_path):
    samples = memo(joined=(2,))  # no pause between sentences 2 and 3
    plan = plan_import("S03", tmp_path / "memo.m4a", SENTENCES, samples, info(samples))
    assert len(plan.segments) == 3 and plan.needs_review
    assert plan.mapping == {0: (0,)}
    assert plan.review_segments == [1, 2]
    assert [SENTENCES[i].n for i in plan.review_sentences] == [2, 3, 4]
    fix_path = fix_with(plan, samples, tmp_path / "r", {"002": "-", "003": "4"})
    result = save_clips(
        plan, samples, tmp_path / "recordings", by_ear=read_fix(fix_path, plan), skipped=["999"]
    )
    assert result == {"saved": 2, "missing": 2, "skipped": 1}
    log = (tmp_path / "recordings" / "S03" / "session_log.jsonl").read_text().splitlines()
    kinds = [(e["event"], e.get("id")) for e in map(json.loads, log)]
    assert ("missing", "102") in kinds and ("missing", "103") in kinds and ("skip", "999") in kinds


def test_equal_counts_are_not_trusted_when_the_lengths_do_not_fit(tmp_path):
    # A stray sound after sentence 1 and no pause between 3 and 4: four clips for four
    # sentences, yet mapping them in order would put every sentence after the first wrong.
    samples = memo(extra=(1, 0.6), joined=(3,))
    plan = plan_import("S03", tmp_path / "memo.m4a", SENTENCES, samples, info(samples))
    assert len(plan.segments) == len(SENTENCES) == 4
    assert plan.how == "by length" and plan.needs_review
    assert plan.mapping == {}  # nothing is taken on trust
    assert plan.review_segments == [0, 1, 2, 3]


def test_probe_media_reads_a_real_file(tmp_path):
    path = tmp_path / "tone.wav"
    write_wav(path, recording([("tone", 1.0)], rate=44_100), 44_100)
    media = probe_media(path)
    assert (media.codec, media.sample_rate, media.channels) == ("pcm_s16le", 44_100, 1)
    assert media.seconds == pytest.approx(1.0, abs=0.01)
    with pytest.raises(MemoError, match="ffprobe can't read"):
        probe_media(tmp_path / "missing.m4a")


def test_segment_seconds():
    assert Segment(1.5, 4.0).seconds == 2.5


def test_a_sentence_read_twice_keeps_the_second_take_and_sets_the_first_aside(tmp_path):
    # Sentence 2 was misread and read again: five clips for four sentences, as reported.
    parts = [("quiet", 1.0)]
    for position, seconds in enumerate(SPOKEN, start=1):
        for _ in range(2 if position == 2 else 1):
            parts += [("tone", seconds), ("quiet", 2.0)]
    samples = recording(parts)
    plan = plan_import("S03", tmp_path / "memo.m4a", SENTENCES, samples, info(samples), reread=[2])
    assert not plan.needs_review and plan.how == "in order"
    assert plan.mapping == {0: (0,), 1: (2,), 2: (3,), 3: (4,)}  # clip 3 is sentence 2
    assert plan.first_takes == {1: 1}
    result = save_clips(plan, samples, tmp_path / "recordings")
    assert result == {"saved": 4, "missing": 0, "skipped": 0}
    folder = tmp_path / "recordings" / "S03"
    assert (folder / "_replaced" / "S03_102.wav.first-take").is_file()  # kept, not deleted
    log = [json.loads(line) for line in (folder / "session_log.jsonl").read_text().splitlines()]
    assert [e["id"] for e in log if e["event"] == "replaced"] == ["102"]
    # Without the speaker's report the same recording goes to review instead.
    unreported = plan_import("S03", tmp_path / "memo.m4a", SENTENCES, samples, info(samples))
    assert unreported.needs_review


def test_every_import_writes_a_page_to_spot_check_by_ear(tmp_path):
    samples = memo()
    plan = plan_import("S03", tmp_path / "memo.m4a", SENTENCES, samples, info(samples))
    save_clips(plan, samples, tmp_path / "recordings")
    page = write_check_page(plan, tmp_path / "recordings", tmp_path / "review" / "S03")
    text = page.read_text(encoding="utf-8")
    assert text.count("<audio") == 4
    assert 'src="../../recordings/S03/S03_101.wav"' in text
    assert "mado o shimete" in text and "checked by count and length only" in text


def test_known_limit_a_cancelling_shift_among_similar_sentences_is_not_seen(tmp_path):
    # Eight sentences of the same length. Sentence 3 is read twice and sentence 6 left out,
    # and nobody says so: eight clips, every one the right length. Clips 4 to 6 now hold
    # sentences 3 to 5, and nothing in loudness or length shows it. The importer says
    # "in order", which is why every import writes check.html and logs how it mapped.
    same = [Sentence(n, str(200 + n), "窓を閉めて") for n in range(1, 9)]
    parts = [("quiet", 1.0)] + [("tone", 1.0), ("quiet", 2.0)] * 8
    samples = recording(parts)
    plan = plan_import("S03", tmp_path / "memo.m4a", same, samples, info(samples))
    assert plan.how == "in order" and not plan.needs_review
    assert len(plan.segments) == 8
