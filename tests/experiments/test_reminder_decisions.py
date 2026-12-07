"""판정을 입력으로 받는 거르기 경로(criteria.Decisions, marks(..., decisions=)): 판정이 없으면 6번 기준과 같은 결과, 판정이 있는 쌍은 문턱으로,
한 질문만 답이 있는 쌍과 문장이 바뀐 쌍은 판정이 없는 것으로 6번 기준, 그리고 BE 대조용 고정 입력(decisions.json, expected-decisions.json)이 가려야 할 경우를 가리는지."""

import copy
import json

import pytest

from experiments.reminder import criteria as C
from experiments.reminder import parity as PAR
from reminder_util import config, note

D = PAR.DIR
NOTES, CONFIG = PAR.load()
CORPUS = C.Corpus(NOTES)
BY = {n["id"]: n for n in NOTES}
DECISIONS = json.loads((D / PAR.DECISIONS).read_text(encoding="utf-8"))
EXPECTED = {(c["noteId"], tuple(c["dismissed"])): c for c in json.loads((D / PAR.EXPECTED_DECISIONS).read_text(encoding="utf-8"))["cases"]}
BASE = {(c["noteId"], tuple(c["dismissed"])): c for c in json.loads((D / "expected.json").read_text(encoding="utf-8"))["cases"]}
UNCAPPED = {**CONFIG, "max_marks": 10 ** 6}


def keys_of(case):
    return [(m["key"], m["source"]["noteId"]) for m in case["marks"]]


def scenario_pairs(prefix):
    return [p for p in DECISIONS["pairs"] if p["scenario"].startswith(prefix)]


def shown_without_cap(note_id, decisions=None):
    n = BY[note_id]
    return [(m["key"], m["source"]["noteId"]) for m in C.marks(n, CORPUS, UNCAPPED, decisions=decisions)]


# ---------------------------------------------------------------- Decisions 값

def test_passes_is_true_false_or_none_and_the_threshold_is_inclusive():
    d = C.Decisions(0.3, 0.4)
    d.add("n", "k", "o", "지금", "예전", 0.3, 0.4)
    d.add("n", "k2", "o", "지금", "예전", 0.2999, 0.9)
    d.add("n", "k3", "o", "지금", "예전", 0.9, 0.3999)
    d.add("n", "k4", "o", "지금", "예전", 0.9, None)
    d.add("n", "k5", "o", "지금", "예전", None, 0.9)
    d.add("n", "k6", "o", "지금", "예전", None, None)
    got = {k: d.passes("n", k, "o", "지금", "예전") for k in ("k", "k2", "k3", "k4", "k5", "k6", "없음")}
    assert got == {"k": True, "k2": False, "k3": False, "k4": None, "k5": None, "k6": None, "없음": None}
    assert d.passes("n", "k", "o", "지금", "예전 (고침)") is None and d.passes("n", "k", "o", "다른 지금", "예전") is None       # 문장이 바뀌면 다른 쌍
    assert d.passes("m", "k", "o", "지금", "예전") is None and d.passes("n", "k", "p", "지금", "예전") is None


@pytest.mark.parametrize("bad", [-0.1, 1.1, True, "0.5", float("nan")])
def test_probabilities_must_be_numbers_between_zero_and_one(bad):
    with pytest.raises(ValueError):
        C.Decisions(bad, 0.3)
    with pytest.raises(ValueError):
        C.Decisions(0.3, 0.3).add("n", "k", "o", "a", "b", 0.5, bad)


def test_from_json_reads_the_fixture_shape_and_ignores_the_scenario_note():
    d = C.Decisions.from_json(DECISIONS)
    assert (d.min_sense, d.min_explains) == (0.3, 0.3) and len(d.pairs) == len(DECISIONS["pairs"])
    p = DECISIONS["pairs"][0]
    assert d.pairs[(p["noteId"], p["key"], p["sourceNoteId"], p["currentSentence"], p["sourceSentence"])] == (p["sense"], p["explains"])
    with pytest.raises(KeyError):
        C.Decisions.from_json({"minSense": 0.3})


# ---------------------------------------------------------------- 판정이 없으면 지금과 같다

def test_no_decisions_and_empty_decisions_give_exactly_todays_marks():
    for n in NOTES:
        trace_a, trace_b, trace_c = [], [], []
        a = C.marks(n, CORPUS, CONFIG, trace=trace_a)
        b = C.marks(n, CORPUS, CONFIG, trace=trace_b, decisions=None)
        c = C.marks(n, CORPUS, CONFIG, trace=trace_c, decisions=C.Decisions(0.3, 0.3))
        assert a == b == c
        assert trace_a == trace_b and "decision" not in {e["reason"] for e in trace_c}


def test_empty_decisions_reproduce_expected_json_of_the_fixture():
    for case in BASE.values():
        got = C.marks(BY[case["noteId"]], CORPUS, CONFIG, frozenset(case["dismissed"]), decisions=C.Decisions(0.3, 0.3))
        assert [PAR.mark_view(m) for m in got] == case["marks"]


def test_candidates_also_take_decisions():
    n = BY[next(iter(BASE))[0]]
    assert C.candidates(n, CORPUS, CONFIG, decisions=C.Decisions(0.3, 0.3)) == C.candidates(n, CORPUS, CONFIG)


# ---------------------------------------------------------------- 쌍마다의 동작 (고정 입력)

def test_fixture_is_current_and_regenerates_identically():
    assert PAR.main(["--decisions"]) == 0
    assert PAR.make_decisions() == DECISIONS
    assert PAR.compute_decisions() == {"cases": [EXPECTED[k] for k in EXPECTED]}
    assert list(EXPECTED) == list(BASE)                                              # 경우의 순서와 입력은 expected.json 과 같다
    assert PAR.DECISIONS == "decisions.json" and PAR.EXPECTED_DECISIONS == "expected-decisions.json"


def test_fixture_covers_pairs_with_a_decision_without_one_at_the_threshold_and_with_one_answer_only():
    names = {p["scenario"] for p in DECISIONS["pairs"]}
    assert len(names) == 12 and PAR.STALE in names
    assert {0.29, 0.3, 0.31} <= {p["sense"] for p in DECISIONS["pairs"]} | {p["explains"] for p in DECISIONS["pairs"]}
    assert any(p["sense"] is None and p["explains"] is not None for p in DECISIONS["pairs"])
    assert any(p["explains"] is None and p["sense"] is not None for p in DECISIONS["pairs"])
    assert all((p["sense"] is None or 0 <= p["sense"] <= 1) and (p["explains"] is None or 0 <= p["explains"] <= 1) for p in DECISIONS["pairs"])
    off = {**CONFIG, "sense": {**CONFIG["sense"], "min_topic_overlap": 0, "min_key_context": 0}, "max_marks": 10 ** 6}
    judged = {(p["noteId"], p["key"], p["sourceNoteId"]) for p in DECISIONS["pairs"] if p["scenario"] != PAR.STALE and p["sense"] is not None and p["explains"] is not None}
    pairs = {(n["id"], m["key"], m["source"]["noteId"]) for n in NOTES for m in C.candidates(n, CORPUS, off)}
    assert pairs - judged and judged <= pairs                                       # 판정이 없는(또는 한 질문만 있는) 쌍도 있고, 판정은 모두 실제 후보 쌍이다


def test_a_pair_with_a_decision_is_judged_by_the_thresholds_and_not_by_the_sense_rule():
    dec = C.Decisions.from_json(DECISIONS)
    for p in DECISIONS["pairs"]:
        got = shown_without_cap(p["noteId"], dec)
        base = shown_without_cap(p["noteId"])
        pair = (p["key"], p["sourceNoteId"])
        s, e = p["sense"], p["explains"]
        if s is None or e is None or p["scenario"] == PAR.STALE:
            assert (pair in got) == (pair in base), p["scenario"]                    # 판정 없음: 6번 기준의 결과와 같다
        else:
            assert (pair in got) == (s >= 0.3 and e >= 0.3), p["scenario"]            # 6번 기준의 결과와 상관없이 문턱이 정한다


def test_decisions_remove_and_add_pairs_against_the_sense_rule_in_the_fixture():
    removed = revived = 0
    for p in DECISIONS["pairs"]:
        base = (p["key"], p["sourceNoteId"]) in shown_without_cap(p["noteId"])
        got = (p["key"], p["sourceNoteId"]) in shown_without_cap(p["noteId"], C.Decisions.from_json(DECISIONS))
        removed += base and not got
        revived += got and not base
    assert removed >= 15 and revived == 1                                            # 6번 기준이 거른 쌍 가운데 판정이 통과시킨 것이 있다


def test_stale_decision_with_a_changed_sentence_is_ignored():
    stale = next(p for p in DECISIONS["pairs"] if p["scenario"] == PAR.STALE)
    assert (stale["sense"], stale["explains"]) == (0.0, 0.0)
    pair = (stale["key"], stale["sourceNoteId"])
    assert pair in shown_without_cap(stale["noteId"])                                # 거르는 값이지만 쌍이 맞지 않아 쓰이지 않는다
    assert pair in shown_without_cap(stale["noteId"], C.Decisions.from_json(DECISIONS))
    fixed = copy.deepcopy(DECISIONS)
    next(p for p in fixed["pairs"] if p["scenario"] == PAR.STALE)["sourceSentence"] = stale["sourceSentence"].removesuffix(" (고치기 전)")
    assert pair not in shown_without_cap(stale["noteId"], C.Decisions.from_json(fixed))      # 문장이 맞으면 그 판정이 쓰인다


def test_a_removal_lets_a_lower_ranked_pair_into_the_five():
    moved = [(k, c) for k, c in EXPECTED.items() if keys_of(c) != keys_of(BASE[k]) and len(BASE[k]["marks"]) == 5]
    assert moved
    lifted = [k for k, c in moved if set(keys_of(c)) - set(keys_of(BASE[k]))]
    assert lifted                                                                    # 거른 자리를 6번째 이하의 쌍이 채운다


def test_dismissed_keys_still_apply_with_decisions():
    for k, c in EXPECTED.items():
        assert not {m["key"] for m in c["marks"]} & set(k[1])


def test_decision_reason_is_traced_only_for_decision_rejections():
    trace = []
    dec = C.Decisions.from_json(DECISIONS)
    for n in NOTES:
        C.marks(n, CORPUS, UNCAPPED, trace=trace, decisions=dec)
    rejected = {(e["noteId"], e["key"], e["sourceId"]) for e in trace if e["reason"] == "decision"}
    failing = {(p["noteId"], p["key"], p["sourceNoteId"]) for p in DECISIONS["pairs"]
               if p["sense"] is not None and p["explains"] is not None and not (p["sense"] >= 0.3 and p["explains"] >= 0.3) and p["scenario"] != PAR.STALE}
    assert rejected == failing


# ---------------------------------------------------------------- 작은 입력에서의 직접 확인

def small():
    cur = note("n1", "t1", 10, "지금", "스택은 쌓는 구조이다. 스택이란 말이 자주 나온다.", ["스택"])
    old = note("o1", "t2", 1, "스택", "스택은 후입선출 자료구조이다.", ["스택"])
    return cur, old


def test_small_case_judged_pair_overrides_a_failing_sense_rule_and_one_answer_falls_back_to_it():
    cur, old = small()
    cfg = config(sense={"min_key_context": 0.5})                                   # 6번 기준이 이 쌍을 거른다
    assert C.marks(cur, [cur, old], cfg) == []
    sentence = lambda n, k: C.marks(cur, [cur, old], config())[0]["current" if n else "source"]["sentence"]["text"]
    cur_text, old_text = sentence(True, 0), sentence(False, 0)
    both = C.Decisions(0.3, 0.3)
    both.add("n1", "스택", "o1", cur_text, old_text, 0.9, 0.9)
    assert [m["key"] for m in C.marks(cur, [cur, old], cfg, decisions=both)] == ["스택"]
    low = C.Decisions(0.3, 0.3)
    low.add("n1", "스택", "o1", cur_text, old_text, 0.9, 0.1)
    assert C.marks(cur, [cur, old], config(), decisions=low) == []                    # 6번 기준이 꺼져 있어도 판정이 거른다
    half = C.Decisions(0.3, 0.3)
    half.add("n1", "스택", "o1", cur_text, old_text, 0.9, None)
    assert C.marks(cur, [cur, old], cfg, decisions=half) == []                       # 한 질문만 답이 있으면 6번 기준을 따른다
    assert [m["key"] for m in C.marks(cur, [cur, old], config(), decisions=half)] == ["스택"]
