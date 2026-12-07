"""판정을 입력으로 받는 거르기 경로(criteria.Decisions, marks(..., decisions=)): 판정이 없거나 꺼져 있으면 6번 기준과 같은 결과, 키워드마다 6번 기준을 적용하지 않고 고른
가장 좋은 쌍의 판정으로 정하기, 쓸 수 있는 판정이 없으면 지금의 계산, 그리고 BE 대조용 고정 입력(decisions.json, expected-decisions.json)이 가려야 할 경우를 가리는지."""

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
ON = PAR.decision_config()                                        # config.json 에 decisions.json 의 decision 을 얹은 설정 (enabled)
PAIRS = C.Decisions.from_json(DECISIONS)
EXPECTED = {(c["noteId"], tuple(c["dismissed"])): c for c in json.loads((D / PAR.EXPECTED_DECISIONS).read_text(encoding="utf-8"))["cases"]}
BASE = {(c["noteId"], tuple(c["dismissed"])): c for c in json.loads((D / "expected.json").read_text(encoding="utf-8"))["cases"]}
STALES = (PAR.STALE, PAR.STALE_CURRENT)                 # 문장이 바뀐 뒤의 오래된 판정: 쌍이 맞지 않아 쓰이지 않는다



def keys_of(case):
    return [(m["key"], m["source"]["noteId"]) for m in case["marks"]]


def uncapped(cfg):
    return {**cfg, "max_marks": 10 ** 6}


def shown(note_id, cfg, decisions=None):
    return [(m["key"], m["source"]["noteId"]) for m in C.marks(BY[note_id], CORPUS, uncapped(cfg), decisions=decisions)]


def by_scenario(name):
    return [p for p in DECISIONS["pairs"] if p["scenario"] == name]


def usable(p):
    return p["promptVersion"] == PAR.PROMPT_VERSION and p["sense"] is not None and p["explains"] is not None


def passes(p):
    return p["sense"] >= 0.3 and p["explains"] >= 0.3


# ---------------------------------------------------------------- Decisions 값과 설정

def test_lookup_needs_the_same_pair_the_same_prompt_version_and_both_probabilities():
    d = C.Decisions()
    d.add("n", "k", "o", "지금", "예전", "v1", 0.3, 0.4)
    d.add("n", "k4", "o", "지금", "예전", "v1", 0.9, None)
    d.add("n", "k5", "o", "지금", "예전", "v1", None, 0.9)
    assert d.lookup("n", "k", "o", "지금", "예전", "v1") == (0.3, 0.4) and len(d) == 3
    assert d.lookup("n", "k4", "o", "지금", "예전", "v1") is None and d.lookup("n", "k5", "o", "지금", "예전", "v1") is None
    assert d.lookup("n", "k", "o", "지금", "예전", "v2") is None                                  # 다른 promptVersion 은 없는 것
    assert d.lookup("n", "k", "o", "지금", "예전 (고침)", "v1") is None and d.lookup("n", "k", "o", "다른 지금", "예전", "v1") is None   # 문장이 바뀌면 다른 쌍
    assert d.lookup("m", "k", "o", "지금", "예전", "v1") is None and d.lookup("n", "k", "p", "지금", "예전", "v1") is None


@pytest.mark.parametrize("bad", [-0.1, 1.1, True, "0.5", float("nan")])
def test_probabilities_must_be_numbers_between_zero_and_one(bad):
    with pytest.raises(ValueError):
        C.Decisions().add("n", "k", "o", "a", "b", "v", 0.5, bad)
    with pytest.raises(ValueError):
        C.resolve_config({"sense": {"decision": {"min_sense": bad}}})
    with pytest.raises(ValueError):
        C.resolve_config({"sense": {"decision": {"min_explains": bad}}})


def test_decision_config_defaults_and_validation():
    assert C.resolve_config({})["sense"]["decision"] == {"enabled": False, "prompt_version": "reminder-sense-1", "min_sense": 0.3, "min_explains": 0.3}
    assert CONFIG["sense"]["decision"] == {"enabled": False, "prompt_version": "reminder-sense-1", "min_sense": 0.3, "min_explains": 0.3}
    assert DECISIONS["decision"] == {"enabled": True, "prompt_version": "reminder-sense-1", "min_sense": 0.3, "min_explains": 0.3}
    assert ON["sense"]["decision"] == DECISIONS["decision"] and ON["sense"]["min_topic_overlap"] == CONFIG["sense"]["min_topic_overlap"]
    for bad in ({"enabled": "yes"}, {"prompt_version": ""}, {"prompt_version": 1}, {"nope": 1}):
        with pytest.raises(ValueError):
            C.resolve_config({"sense": {"decision": bad}})


def test_from_json_reads_the_fixture_shape_and_ignores_the_scenario_note():
    assert len(PAIRS) == len(DECISIONS["pairs"])
    p = DECISIONS["pairs"][0]
    assert PAIRS.pairs[(p["noteId"], p["key"], p["sourceNoteId"], p["currentSentence"], p["sourceSentence"], p["promptVersion"])] == (p["sense"], p["explains"])
    with pytest.raises(KeyError):
        C.Decisions.from_json({"pairs": [{k: v for k, v in p.items() if k != "promptVersion"}]})


# ---------------------------------------------------------------- 판정이 없거나 꺼져 있으면 지금과 같다

def test_no_empty_or_disabled_decisions_give_exactly_todays_marks_and_trace():
    on_empty = {**CONFIG, "sense": {**CONFIG["sense"], "decision": DECISIONS["decision"]}}
    for n in NOTES:
        trace_a, trace_b, trace_c, trace_d = [], [], [], []
        a = C.marks(n, CORPUS, CONFIG, trace=trace_a)
        b = C.marks(n, CORPUS, CONFIG, trace=trace_b, decisions=None)
        c = C.marks(n, CORPUS, on_empty, trace=trace_c, decisions=C.Decisions())          # 켜져 있어도 판정이 비었다
        d = C.marks(n, CORPUS, CONFIG, trace=trace_d, decisions=PAIRS)                     # 판정이 있어도 꺼져 있다 (enabled false)
        assert a == b == c == d
        assert trace_a == trace_b == trace_c == trace_d and "decision" not in {e["reason"] for e in trace_a}
    for case in BASE.values():
        got = C.marks(BY[case["noteId"]], CORPUS, ON, frozenset(case["dismissed"]), decisions=C.Decisions())
        assert [PAR.mark_view(m) for m in got] == case["marks"]


def test_disabled_ignores_decisions_even_when_the_thresholds_would_reject_everything():
    off = {**CONFIG, "sense": {**CONFIG["sense"], "decision": {**CONFIG["sense"]["decision"], "min_sense": 1.0, "min_explains": 1.0}}}
    for case in BASE.values():
        got = C.marks(BY[case["noteId"]], CORPUS, off, frozenset(case["dismissed"]), decisions=PAIRS)
        assert [PAR.mark_view(m) for m in got] == case["marks"]


def test_candidates_also_take_decisions():
    n = BY[next(iter(BASE))[0]]
    assert C.candidates(n, CORPUS, CONFIG, decisions=C.Decisions()) == C.candidates(n, CORPUS, CONFIG)


# ---------------------------------------------------------------- 쌍마다의 동작 (고정 입력)

def test_fixture_is_current_and_regenerates_identically():
    assert PAR.main(["--decisions"]) == 0
    assert PAR.make_decisions() == DECISIONS
    assert PAR.compute_decisions() == {"cases": [EXPECTED[k] for k in EXPECTED]}
    assert list(EXPECTED) == list(BASE)                                              # 경우의 순서와 입력은 expected.json 과 같다
    assert (D / "config.json").read_bytes() == PAR.DIR.joinpath("config.json").read_bytes()
    assert PAR.DECISIONS == "decisions.json" and PAR.EXPECTED_DECISIONS == "expected-decisions.json"


def test_fixture_covers_the_cases_that_the_server_must_get_right():
    names = {p["scenario"] for p in DECISIONS["pairs"]}
    assert len(names) == 18 and {PAR.STALE, PAR.STALE_CURRENT, PAR.OTHER_FAILS, PAR.OTHER_ONLY, PAR.BEST_PASSES} <= names
    assert {0.29, 0.3, 0.31} <= {p["sense"] for p in DECISIONS["pairs"]} | {p["explains"] for p in DECISIONS["pairs"]}
    assert any(p["sense"] is None and p["explains"] is not None for p in DECISIONS["pairs"])
    assert any(p["explains"] is None and p["sense"] is not None for p in DECISIONS["pairs"])
    assert {p["promptVersion"] for p in DECISIONS["pairs"]} == {PAR.PROMPT_VERSION, PAR.OLD_PROMPT_VERSION}
    assert all((p["sense"] is None or 0 <= p["sense"] <= 1) and (p["explains"] is None or 0 <= p["explains"] <= 1) for p in DECISIONS["pairs"])
    off = {**CONFIG, "sense": {**CONFIG["sense"], "min_topic_overlap": 0, "min_key_context": 0}}
    best = {(n["id"], m["key"], m["source"]["noteId"]) for n in NOTES for m in C.candidates(n, CORPUS, uncapped(off))}
    judged = {(p["noteId"], p["key"], p["sourceNoteId"]) for p in DECISIONS["pairs"] if usable(p) and p["scenario"] not in STALES}
    assert best - judged and judged - best                                          # 판정이 없는 가장 좋은 쌍도, 가장 좋은 쌍이 아닌 쌍에 단 판정도 있다


def test_a_pair_with_a_usable_decision_decides_its_keyword_and_other_pairs_follow_the_sense_rule():
    special = {PAR.OTHER_FAILS, PAR.OTHER_ONLY, PAR.BEST_PASSES}
    for p in DECISIONS["pairs"]:
        if p["scenario"] in special:
            continue
        got = shown(p["noteId"], ON, PAIRS)
        base = shown(p["noteId"], CONFIG)
        pair = (p["key"], p["sourceNoteId"])
        if usable(p) and p["scenario"] not in STALES:
            assert (pair in got) == passes(p), p["scenario"]                         # 6번 기준의 결과와 상관없이 문턱이 정한다
        else:
            assert (pair in got) == (pair in base), p["scenario"]                    # 쓸 수 있는 판정이 없다: 6번 기준의 결과와 같다


def test_decisions_remove_and_add_pairs_against_the_sense_rule_in_the_fixture():
    removed = revived = 0
    for p in DECISIONS["pairs"]:
        base = (p["key"], p["sourceNoteId"]) in shown(p["noteId"], CONFIG)
        got = (p["key"], p["sourceNoteId"]) in shown(p["noteId"], ON, PAIRS)
        removed += base and not got
        revived += got and not base
    assert removed >= 15 and revived == 1                                            # 6번 기준이 거른 쌍 가운데 판정이 통과시킨 것이 있다


def test_a_failed_best_pair_hides_the_keyword_even_when_another_old_note_passes_the_sense_rule():
    p = by_scenario(PAR.OTHER_FAILS)[0]
    assert not passes(p)
    note_ = BY[p["noteId"]]
    rest = C.Corpus([n for n in NOTES if n["id"] != p["sourceNoteId"]])
    alt = [m for m in C.marks(note_, rest, uncapped(CONFIG)) if m["key"] == p["key"]]
    assert alt and alt[0]["source"]["noteId"] != p["sourceNoteId"]                  # 다른 예전 노트는 6번 기준을 통과한다
    assert all(k != p["key"] for k, _ in shown(p["noteId"], ON, PAIRS))              # 그래도 표시하지 않는다
    assert any(k == p["key"] for k, _ in shown(p["noteId"], CONFIG))                 # 판정이 없으면 표시한다 (6번 기준)
    trace = []
    C.marks(note_, CORPUS, uncapped(ON), trace=trace, decisions=PAIRS)
    assert {"noteId": p["noteId"], "key": p["key"], "reason": "decision", "sourceId": p["sourceNoteId"]} in trace


def test_a_decision_on_a_pair_that_is_not_the_best_is_not_used():
    p = by_scenario(PAR.OTHER_ONLY)[0]
    assert usable(p) and not passes(p)
    best = next(m for m in C.candidates(BY[p["noteId"]], CORPUS, uncapped({**CONFIG, "sense": {**CONFIG["sense"], "min_topic_overlap": 0, "min_key_context": 0}}))
                if m["key"] == p["key"])
    assert best["source"]["noteId"] != p["sourceNoteId"]                             # 이 판정은 가장 좋은 쌍의 것이 아니다
    on, base = shown(p["noteId"], ON, PAIRS), shown(p["noteId"], CONFIG)
    assert [x for x in on if x[0] == p["key"]] == [x for x in base if x[0] == p["key"]] != []      # 그 키워드는 6번 기준의 결과와 같다


def test_the_best_pair_decides_when_other_pairs_have_a_failing_decision():
    best, other = by_scenario(PAR.BEST_PASSES)
    assert passes(best) and not passes(other)
    assert (best["key"], best["sourceNoteId"]) in shown(best["noteId"], ON, PAIRS)


def test_stale_and_old_prompt_version_decisions_are_ignored():
    stale = by_scenario(PAR.STALE)[0]
    pair = (stale["key"], stale["sourceNoteId"])
    assert (stale["sense"], stale["explains"]) == (0.0, 0.0)
    assert pair in shown(stale["noteId"], CONFIG) and pair in shown(stale["noteId"], ON, PAIRS)      # 거르는 값이지만 쌍이 맞지 않아 쓰이지 않는다
    fixed = copy.deepcopy(DECISIONS)
    next(p for p in fixed["pairs"] if p["scenario"] == PAR.STALE)["sourceSentence"] = stale["sourceSentence"].removesuffix(" (고치기 전)")
    assert pair not in shown(stale["noteId"], ON, C.Decisions.from_json(fixed))                    # 문장이 맞으면 그 판정이 쓰인다
    stale = by_scenario(PAR.STALE_CURRENT)[0]                                        # 지금 문장이 바뀐 경우도 같다
    pair = (stale["key"], stale["sourceNoteId"])
    assert (stale["sense"], stale["explains"]) == (0.0, 0.0) and stale["currentSentence"].endswith(" (고치기 전)")
    assert pair in shown(stale["noteId"], CONFIG) and pair in shown(stale["noteId"], ON, PAIRS)
    fixed = copy.deepcopy(DECISIONS)
    next(p for p in fixed["pairs"] if p["scenario"] == PAR.STALE_CURRENT)["currentSentence"] = stale["currentSentence"].removesuffix(" (고치기 전)")
    assert pair not in shown(stale["noteId"], ON, C.Decisions.from_json(fixed))
    old = [p for p in DECISIONS["pairs"] if p["promptVersion"] == PAR.OLD_PROMPT_VERSION]
    assert len(old) >= 2 and any(passes(p) for p in old) and any(not passes(p) for p in old)
    current = copy.deepcopy(DECISIONS)
    for p in current["pairs"]:
        if p["promptVersion"] == PAR.OLD_PROMPT_VERSION:
            p["promptVersion"] = PAR.PROMPT_VERSION
    now = C.Decisions.from_json(current)
    changed = [p for p in old if ((p["key"], p["sourceNoteId"]) in shown(p["noteId"], ON, now)) != ((p["key"], p["sourceNoteId"]) in shown(p["noteId"], ON, PAIRS))]
    assert len(changed) == len(old)                                                  # 버전이 같았다면 모두 달라졌을 판정이다
    other_version = {**ON, "sense": {**ON["sense"], "decision": {**ON["sense"]["decision"], "prompt_version": PAR.OLD_PROMPT_VERSION}}}
    assert shown(old[0]["noteId"], other_version, PAIRS) != shown(old[0]["noteId"], ON, PAIRS)      # 설정의 promptVersion 을 바꾸면 읽는 판정이 바뀐다


def test_a_removal_lets_a_lower_ranked_pair_into_the_five():
    moved = [(k, c) for k, c in EXPECTED.items() if keys_of(c) != keys_of(BASE[k]) and len(BASE[k]["marks"]) == 5]
    assert moved
    assert [k for k, c in moved if set(keys_of(c)) - set(keys_of(BASE[k]))]          # 거른 자리를 6번째 이하의 쌍이 채운다


def test_dismissed_keys_still_apply_with_decisions():
    for k, c in EXPECTED.items():
        assert not {m["key"] for m in c["marks"]} & set(k[1])


def test_decision_reason_is_traced_for_every_keyword_a_decision_removed():
    trace = []
    for n in NOTES:
        C.marks(n, CORPUS, uncapped(ON), trace=trace, decisions=PAIRS)
    rejected = {(e["noteId"], e["key"], e["sourceId"]) for e in trace if e["reason"] == "decision"}
    failing = {(p["noteId"], p["key"], p["sourceNoteId"]) for p in DECISIONS["pairs"] if usable(p) and not passes(p) and p["scenario"] not in (*STALES, PAR.OTHER_ONLY, PAR.BEST_PASSES)}
    assert rejected == failing


# ---------------------------------------------------------------- 작은 입력에서의 직접 확인

def small():
    cur = note("n1", "t1", 10, "지금", "스택은 쌓는 구조이다. 스택이란 말이 자주 나온다.", ["스택"])
    old = note("o1", "t2", 1, "스택", "스택은 후입선출 자료구조이다.", ["스택"])
    return cur, old


def test_small_case_usable_decision_overrides_the_sense_rule_and_the_rest_falls_back_to_it():
    cur, old = small()
    sense_cfg = {"min_key_context": 0.5}                                             # 6번 기준이 이 쌍을 거른다
    off = config(sense=sense_cfg)
    on = config(sense={**sense_cfg, "decision": {"enabled": True}})
    plain = config(sense={"decision": {"enabled": True}})
    assert C.marks(cur, [cur, old], off) == []
    first = C.marks(cur, [cur, old], plain)[0]
    cur_text, old_text = first["current"]["sentence"]["text"], first["source"]["sentence"]["text"]

    def decisions(sense, explains, version="reminder-sense-1"):
        d = C.Decisions()
        d.add("n1", "스택", "o1", cur_text, old_text, version, sense, explains)
        return d

    assert [m["key"] for m in C.marks(cur, [cur, old], on, decisions=decisions(0.9, 0.9))] == ["스택"]       # 6번 기준이 거른 쌍을 판정이 살린다
    assert C.marks(cur, [cur, old], plain, decisions=decisions(0.9, 0.1)) == []                              # 6번 기준이 통과시킬 쌍을 판정이 거른다
    for unusable in (decisions(0.9, None), decisions(None, 0.9), decisions(0.9, 0.9, "reminder-sense-0")):
        assert C.marks(cur, [cur, old], on, decisions=unusable) == []                                       # 판정이 없는 것으로 보고 6번 기준을 따른다
        assert [m["key"] for m in C.marks(cur, [cur, old], plain, decisions=unusable)] == ["스택"]
    assert C.marks(cur, [cur, old], config(sense={**sense_cfg, "decision": {"enabled": False}}), decisions=decisions(0.9, 0.9)) == []   # 꺼져 있으면 읽지 않는다


# ---------------------------------------------------------------- 팔 계산과의 대조 (sense_batch.path_vs_arm)

def experiment_inputs(values):
    """고정 입력의 노트에서 실험과 같게 6번 기준을 끄고 낸 후보(marks.json 모양)와, 후보마다 값이 정해진 판정 결과."""
    from experiments.reminder import sense as S
    off = {**CONFIG, "sense": {**CONFIG["sense"], "min_shared": 0, "min_topic_overlap": 0.0, "min_key_context": 0.0}, "max_marks": 1000}
    marks = {"run": "r", "split": "tune", "marks": {}}
    items = {}
    for n in NOTES:
        found = C.candidates(n, CORPUS, off)
        if found:
            marks["marks"][n["id"]] = found
            for i, m in enumerate(found):
                items[S.candidate_id(n["id"], m)] = values(n["id"], i, m)
    return marks, items


def test_the_decision_path_shows_what_the_experiments_arm_shows_when_every_pair_has_a_decision():
    from experiments.reminder import sense_batch as B
    pattern = [(0.9, 0.9), (0.1, 0.9), (0.9, 0.1), (0.3, 0.3), (0.29, 0.31), (0.31, 0.3), (0.0, 0.0)]
    marks, items = experiment_inputs(lambda nid, i, m: dict(zip(("sense", "explains"), pattern[(i + len(m["key"])) % len(pattern)])))
    res = B.path_vs_arm(CORPUS, [n["id"] for n in NOTES], marks, items, CONFIG)
    assert res["differ"] == 0 and res["same"] == res["notes"] == len(NOTES) and res["shown_arm"] == res["shown_path"] > 0
    allpass, allitems = experiment_inputs(lambda *a: {"sense": 1.0, "explains": 1.0})
    every = B.path_vs_arm(CORPUS, [n["id"] for n in NOTES], allpass, allitems, CONFIG)
    today = sum(len(c["marks"]) for (_, dismissed), c in BASE.items() if not dismissed)
    assert every["differ"] == 0 and every["shown_path"] > today                                            # 6번 기준이 거르던 쌍이 나온다
    with pytest.raises(SystemExit):
        B.path_vs_arm(CORPUS, [], marks, items, CONFIG, "rule6")
