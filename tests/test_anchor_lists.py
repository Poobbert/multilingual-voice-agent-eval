"""Reading lists for the anchor set: different sentences per speaker, spread across functions."""

import json
from collections import Counter

import pytest

from asr_eval.anchor.lists import (
    ListError,
    committed_tsv,
    make_lists,
    recorder_json,
    review_tsv,
    speaker_codes,
    speaker_text,
    spread_by_function,
)
from asr_eval.data.massive_agents import Request, request_id

# 6 functions with 30, 20, 10, 5, 3 and 2 requests: 70 in all.
SIZES = {
    "calendar.set": 30,
    "qa.factoid": 20,
    "play.music": 10,
    "alarm.set": 5,
    "iot.on": 3,
    "x.y": 2,
}


def requests():
    made, number = [], 0
    for function, size in SIZES.items():
        for _ in range(size):
            number += 1
            massive_id = str(number)
            made.append(
                Request(
                    id=request_id("ja-JP", massive_id),
                    market="ja-JP",
                    massive_id=massive_id,
                    text=f"窓を閉めて{number}",  # mado o shimete: "close the window"
                    function=function,
                    arguments={},
                )
            )
    return made


def test_speaker_codes():
    assert speaker_codes(3) == ["S01", "S02", "S03"]
    with pytest.raises(ListError):
        speaker_codes(0)
    with pytest.raises(ListError):
        speaker_codes(100)


def test_spread_by_function_starts_with_every_function_and_keeps_every_request():
    order = spread_by_function(requests(), seed=1234, namespace="t")
    assert len(order) == 70 and len({r.id for r in order}) == 70
    assert {r.function for r in order[:6]} == set(SIZES)  # one of each first
    assert Counter(r.function for r in order[:12]) == Counter(dict.fromkeys(SIZES, 2))
    assert {r.function for r in order[-10:]} == {"calendar.set"}  # the largest runs last


def test_spread_by_function_is_seeded():
    first = [r.id for r in spread_by_function(requests(), seed=1234, namespace="t")]
    assert first == [r.id for r in spread_by_function(requests(), seed=1234, namespace="t")]
    assert first != [r.id for r in spread_by_function(requests(), seed=99, namespace="t")]


def test_first_lists_share_no_sentence_and_are_spread_across_functions():
    lists = make_lists(requests(), speakers=5, per_part=10, seed=1234)
    assert list(lists) == ["S01", "S02", "S03", "S04", "S05"]
    firsts = {code: [i for i in items if i.part == 1] for code, items in lists.items()}
    assert all(len(items) == 10 for items in firsts.values())
    read = [i.request.id for items in firsts.values() for i in items]
    assert len(read) == len(set(read)) == 50  # nobody reads another speaker's first sentence
    for items in firsts.values():
        assert [i.n for i in items] == list(range(1, 11))
        assert len({i.request.function for i in items}) >= 3


def test_reserve_lists_use_the_rest_then_borrow_from_other_speakers():
    lists = make_lists(requests(), speakers=5, per_part=10, seed=1234)
    first_of = {code: {i.request.id for i in items if i.part == 1} for code, items in lists.items()}
    used_first = set().union(*first_of.values())
    for code, items in lists.items():
        reserve = [i for i in items if i.part == 2]
        assert len(reserve) == 10
        assert [i.n for i in reserve] == list(range(11, 21))
        ids = [i.request.id for i in reserve]
        assert len(set(ids)) == 10
        assert not set(ids) & first_of[code]  # never the speaker's own first sentences
        fresh = [i for i in ids if i not in used_first]
        assert len(fresh) == 4  # 70 - 50 = 20 unused requests, 4 per speaker; the rest borrowed
    assert make_lists(requests(), speakers=5, per_part=10, seed=1234) == lists  # reproducible


def test_too_few_requests_for_unique_lists_overlap_and_keep_their_length():
    # 8 lists of 10 need 80 sentences and there are 70: lists stay 10 long and overlap.
    lists = make_lists(requests(), speakers=8, per_part=10, seed=1234)
    firsts = {code: [i.request.id for i in items if i.part == 1] for code, items in lists.items()}
    assert all(len(ids) == 10 and len(set(ids)) == 10 for ids in firsts.values())
    read = [i for ids in firsts.values() for i in ids]
    assert len(read) == 80 and len(set(read)) == 70  # every sentence is used; ten are read twice
    for code, items in lists.items():
        reserve = [i.request.id for i in items if i.part == 2]
        assert len(reserve) == 10 and not set(reserve) & set(firsts[code])


def test_fewer_requests_than_one_list_is_an_error():
    with pytest.raises(ListError, match="a list of 80 needs 80 different requests; there are 70"):
        make_lists(requests(), speakers=2, per_part=80, seed=1234)


def test_outputs_for_the_recorder_the_speaker_the_operator_and_git():
    lists = make_lists(requests(), speakers=2, per_part=3, seed=1234)
    items = lists["S01"]
    for_recorder = json.loads(recorder_json("S01", items))
    assert for_recorder["speaker"] == "S01"
    assert [i["n"] for i in for_recorder["items"]] == [1, 2, 3, 4, 5, 6]
    assert [i["part"] for i in for_recorder["items"]] == [1, 1, 1, 2, 2, 2]
    assert for_recorder["items"][0]["id"] == items[0].request.massive_id
    assert "窓を閉めて" in recorder_json("S01", items)  # readable Japanese, not escapes
    text = speaker_text(items, 1)
    assert text.splitlines()[0] == f"1. {items[0].request.text}"
    assert len(text.splitlines()) == 3
    assert speaker_text(items, 2).startswith("4. ")
    review = review_tsv(items).splitlines()
    assert review[0].endswith("romaji (machine-made)")
    assert "\tmado o shimete" in review[1]
    committed = committed_tsv(lists)
    assert committed.splitlines()[0] == "speaker\tn\tpart\trequest_id"
    assert f"S01\t1\t1\t{items[0].request.id}" in committed
    assert "音" not in committed  # IDs only: no text goes into git
