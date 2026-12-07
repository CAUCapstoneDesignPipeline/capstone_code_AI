"""다른 뜻 거르기 실험(sense.py): 입력 글과 질문 모양, 캐시, 다시 부르기와 답 없음, 팔별 거르기와 "거른 뒤 앞에서 5개", 답 없음일 때 6번 기준으로 돌아가기,
고르는 규칙의 동률 처리, 출력 파일에 문장이 새지 않는지. 지어낸 후보와 가짜 Decisions 클라이언트만 쓴다."""

import json
import re
from types import SimpleNamespace

import pytest

from experiments.reminder import items as I
from experiments.reminder import judge as J
from experiments.reminder import prepare as P
from experiments.reminder import sense as S
from app.services.llm import LLMError

SECRET = "비밀문장"        # 출력에 새면 안 되는 낱말: 문장과 제목에 넣는다


def mark(key, old_id="o/1.md", start=0, label=None, cur_sentence=None, old_sentence=None):
    label = label or key
    return {"key": key, "label": label,
            "current": {"start": 3, "end": 5, "surface": label, "sentence": {"start": 0, "end": 9, "text": cur_sentence or f"지금 {SECRET} {label} 문장\n둘째 줄"}},
            "source": {"noteId": old_id, "topic": "o", "topicName": "예전과목", "title": f"예전 {SECRET}", "timing": "earlier",
                       "sentence": {"start": start, "end": start + 10, "text": old_sentence or f"예전 {SECRET} {label} 문장"}, "mentions": 1},
            "score": 0.0, "features": {}}


def marks_of(per_note: dict) -> dict:
    return {"run": "r", "split": "tune", "config": {"name": "x", "max_marks": 1000}, "stats": {"positive_denominator": 10},
            "marks": {nid: [mark(k, start=i * 100) for i, k in enumerate(keys)] for nid, keys in per_note.items()}}


NOTES = {"n/1.md": {"id": "n/1.md", "topic": "n", "topicName": "지금과목", "title": f"지금 {SECRET}", "body": "x"},
         "n/2.md": {"id": "n/2.md", "topic": "n", "topicName": "지금과목", "title": "둘째", "body": "x"}}


# ---------------------------------------------------------------- 가짜 Decisions

class Ans:
    def __init__(self, p=None, refusal=False):
        self.type = "refusal" if refusal else "predicate"
        self.probability = p


class FakeClient:
    """decisions.create(model, input, questions) -> .answers. script 는 호출마다 하나씩 꺼내는 동작 (값 | 예외)."""

    def __init__(self, script=None, probs=(0.8, 0.6), usage=None):
        self.calls, self.script, self.probs, self.usage = [], list(script or []), probs, usage
        self.decisions = SimpleNamespace(create=self._create)

    def _create(self, model, input, questions):
        self.calls.append({"model": model, "input": input, "questions": questions})
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            if step is not None:
                return step
        r = SimpleNamespace(answers=[Ans(p) for p in self.probs])
        if self.usage is not None:
            r.usage = self.usage
        return r


# ---------------------------------------------------------------- 입력 글과 질문

def test_input_text_shape_and_clipping():
    m = mark("스택", cur_sentence="줄1\n줄2", old_sentence="x" * 700)
    text = S.input_text(m, NOTES["n/1.md"])
    assert text == (f"KEYWORD: 스택\nCURRENT NOTE (지금과목 / 지금 {SECRET}): 줄1 줄2\n"
                    f"EARLIER NOTE (예전과목 / 예전 {SECRET}): {'x' * 600}")


def test_questions_are_two_predicates_with_keyword_filled():
    qs = S.questions_for("정규화")
    assert [q["type"] for q in qs] == ["predicate", "predicate"] and S.PROMPT_VERSION == "reminder-sense-1"
    assert qs[0]["instructions"].startswith('In the study-note excerpt above, decide whether the keyword "정규화" refers to the SAME concept in the CURRENT NOTE sentence and in the EARLIER NOTE sentence.')
    assert qs[1]["instructions"].startswith('In the study-note excerpt above, decide whether the EARLIER NOTE sentence itself explains the keyword "정규화".')
    assert all("{k}" not in q["instructions"] and "{" not in q["instructions"] for q in qs)
    assert "TRUE only if both use it as the same technical notion" in qs[0]["instructions"] and "FALSE if the sentence only names it" in qs[1]["instructions"]


def test_candidate_id_matches_item_id_of_items_module():
    m = mark("스택", "o/9.md", 42)
    assert S.candidate_id("n/1.md", m) == I.item_id("n/1.md", "스택", "o/9.md", 42)
    items = I.mark_items({"n/1.md": [m]}, {"n/1.md": {**NOTES["n/1.md"], "topicName": "지금과목"}}, 150)
    assert [i["id"] for i in items] == [S.candidate_id("n/1.md", m)]


def test_read_probability_refusal_is_zero_and_predicate_is_probability():
    assert S.read_probability(Ans(refusal=True)) == 0.0 and S.read_probability(Ans(0.37)) == 0.37


# ---------------------------------------------------------------- 요청, 캐시, 다시 부르기

def run_decide(tmp_path, client, marks=None, sleep=lambda s: None, model="m-test"):
    return S.run_decide(tmp_path, "r", marks or marks_of({"n/1.md": ["스택", "큐"]}), NOTES, client, model, workers=1, sleep=sleep)


def test_one_request_per_candidate_with_both_questions_and_result_file(tmp_path):
    client = FakeClient(usage={"input_tokens": 10, "output_tokens": 2})
    res = run_decide(tmp_path, client)
    assert len(client.calls) == 2 and all(len(c["questions"]) == 2 and c["model"] == "m-test" for c in client.calls)
    assert client.calls[0]["input"].startswith("KEYWORD: 스택\nCURRENT NOTE (")
    assert res["model"] == "m-test" and res["prompt_version"] == "reminder-sense-1"
    row = next(iter(res["items"].values()))
    assert row["sense"] == 0.8 and row["explains"] == 0.6 and row["cached"] is False and row["seconds"] >= 0 and row["tokens"] == {"input": 10, "output": 2}
    assert res["stats"]["requests"] == 2 and res["stats"]["no_answer"] == 0 and res["stats"]["tokens"] == {"input": 20, "output": 4, "requests": 2}
    assert json.loads((tmp_path / "rounds" / "r" / "sense-decisions.json").read_text(encoding="utf-8"))["items"].keys() == res["items"].keys()


def test_tokens_are_left_out_when_the_response_has_no_usage(tmp_path):
    res = run_decide(tmp_path, FakeClient())
    assert all("tokens" not in v for v in res["items"].values()) and "tokens" not in res["stats"]


def test_cache_is_reused_and_keyed_by_model_and_text(tmp_path):
    first = FakeClient()
    run_decide(tmp_path, first)
    again = FakeClient(probs=(0.1, 0.1))
    res = run_decide(tmp_path, again)
    assert again.calls == [] and all(v["cached"] and v["sense"] == 0.8 for v in res["items"].values()) and res["stats"]["cached"] == 2
    other_model = FakeClient()
    run_decide(tmp_path, other_model, model="m-other")
    assert len(other_model.calls) == 2                                      # 모델이 다르면 캐시를 쓰지 않는다
    changed = marks_of({"n/1.md": ["스택"]})
    changed["marks"]["n/1.md"][0]["current"]["sentence"]["text"] = "다른 문장"
    third = FakeClient()
    run_decide(tmp_path, third, changed)
    assert len(third.calls) == 1                                           # 입력 글이 다르면 캐시를 쓰지 않는다
    files = list((tmp_path / "sense" / "cache").glob("*.json"))
    assert len(files) == 5 and all(re.fullmatch(r"[0-9a-f]{64}", f.stem) for f in files)


def test_cache_key_depends_on_model_version_text_and_questions():
    q = S.questions_for("a")
    base = S.cache_key("m", "t", q)
    assert base == S.cache_key("m", "t", S.questions_for("a")) and len({base, S.cache_key("n", "t", q), S.cache_key("m", "u", q), S.cache_key("m", "t", S.questions_for("b"))}) == 4


def test_retries_up_to_three_with_growing_waits_then_succeeds(tmp_path):
    waits = []
    client = FakeClient(script=[LLMError("rate_limit"), LLMError("timeout"), LLMError("provider")])
    res = run_decide(tmp_path, client, marks_of({"n/1.md": ["스택"]}), sleep=waits.append)
    assert len(client.calls) == 4 and waits == list(S.BACKOFF_S) and waits == sorted(waits) and len(set(waits)) == 3
    assert next(iter(res["items"].values()))["sense"] == 0.8


def test_gives_up_after_three_retries_marks_no_answer_and_does_not_cache(tmp_path):
    client = FakeClient(script=[LLMError("timeout")] * 10)
    res = run_decide(tmp_path, client, marks_of({"n/1.md": ["스택"]}))
    row = next(iter(res["items"].values()))
    assert len(client.calls) == 4 and row["sense"] is None and row["explains"] is None and row["seconds"] is None
    assert res["stats"]["no_answer"] == 1 and res["stats"]["latency_median"] is None
    assert not (tmp_path / "sense" / "cache").exists() or list((tmp_path / "sense" / "cache").iterdir()) == []
    healthy = FakeClient()                                                  # 다음에 다시 돌리면 새로 부른다
    assert next(iter(run_decide(tmp_path, healthy, marks_of({"n/1.md": ["스택"]}))["items"].values()))["sense"] == 0.8 and len(healthy.calls) == 1


def test_invalid_output_is_not_retried_and_a_refusal_counts_as_zero(tmp_path):
    bad = FakeClient(script=[SimpleNamespace(answers=[Ans(0.5)])])           # 질문 둘에 답 하나
    res = run_decide(tmp_path, bad, marks_of({"n/1.md": ["스택"]}))
    assert next(iter(res["items"].values()))["sense"] is None


def test_auth_error_stops_the_run_but_keeps_what_was_cached(tmp_path):
    ok = FakeClient()
    run_decide(tmp_path, ok, marks_of({"n/1.md": ["스택"]}))
    client = FakeClient(script=[LLMError("auth")])
    with pytest.raises(SystemExit):
        run_decide(tmp_path, client, marks_of({"n/1.md": ["스택", "큐"]}))
    assert len(client.calls) == 1


def test_latency_stats_median_and_p90():
    items = {str(i): {"sense": 0.5, "explains": 0.5, "seconds": float(i + 1), "cached": False} for i in range(10)}
    items["x"] = {"sense": None, "explains": None, "seconds": None, "cached": False}
    s = S.decision_stats(items)
    assert s["latency_median"] == 5.5 and s["latency_p90"] == 9.0 and s["requests"] == 11 and s["no_answer"] == 1


def test_usage_of_reads_either_naming_and_ignores_missing():
    assert S.usage_of(SimpleNamespace(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1))) == {"input": 5, "output": 1}
    assert S.usage_of(SimpleNamespace(usage={"input_tokens": 7})) == {"input": 7}
    assert S.usage_of(SimpleNamespace()) is None and S.usage_of(SimpleNamespace(usage=None)) is None


# ---------------------------------------------------------------- 팔

def test_arm_names_parse_roundtrip_and_the_full_list():
    arms = S.all_arms()
    names = [a.name for a in arms]
    assert len(names) == len(set(names)) == 4 + 9 + 12 + 9 + 12
    assert all(S.parse_arm(n) == a for n, a in zip(names, arms))
    assert "dec(0.1)" in names and "dec2(0.3,0.7)" in names and "rule6+dec(0.9)" in names and "rule6+dec2(0.9,0.7)" in names
    a = S.parse_arm("dec2( 0.5 , 0.3 )")
    assert a.name == "dec2(0.5,0.3)" and (a.t, a.u, a.kind, a.rule6) == (0.5, 0.3, "dec2", False)
    with pytest.raises(SystemExit):
        S.parse_arm("dec3(1)")


def test_keep_function_per_arm_and_fallback_to_rule6():
    rule6 = {"a", "c"}
    rules = {i: {"strict": s, "loose": l} for i, (s, l) in {"a": ("same", "same"), "b": ("uncertain", "same"), "c": ("different", "uncertain"), "d": ("same", "same")}.items()}
    dec = {"a": {"sense": 0.9, "explains": 0.2}, "b": {"sense": 0.5, "explains": 0.8}, "c": {"sense": None, "explains": None}}   # d 는 답 자체가 없다
    keep = lambda name: S.keep_function(S.parse_arm(name), rule6, rules, dec)
    ids = "abcd"
    assert [keep("none")(i) for i in ids] == [True] * 4
    assert [keep("rule6")(i) for i in ids] == [True, False, True, False]
    assert [keep("identity-strict")(i) for i in ids] == [True, False, False, True]
    assert [keep("identity-loose")(i) for i in ids] == [True, True, False, True]
    assert [keep("dec(0.5)")(i) for i in ids] == [True, True, True, False]          # c, d 는 답이 없어 6번 기준을 따른다
    assert [keep("dec(0.6)")(i) for i in ids] == [True, False, True, False]
    assert [keep("dec2(0.5,0.5)")(i) for i in ids] == [False, True, True, False]
    assert [keep("rule6+dec(0.5)")(i) for i in ids] == [True, False, True, False]    # b 는 6번 기준에서 떨어진다
    assert [keep("rule6+dec(0.95)")(i) for i in ids] == [False, False, True, False]
    assert [keep("rule6+dec2(0.5,0.1)")(i) for i in ids] == [True, False, True, False]


def labels_of(passed: set, fails=None, independent=None):
    fails = fails or {}
    return lambda i: {"passed": i in passed, "fail_reason": None if i in passed else fails.get(i, "different_sense"),
                      "independent": (i in passed) if independent is None else (i in independent)}


def build_order(spec: dict):
    """{노트: [문항 id ...]} -> ordered_candidates 모양."""
    return [(nid, [(i, None) for i in ids]) for nid, ids in spec.items()]


def labels_for(order, fn):
    return {i: fn(i) for _, rows in order for i, _ in rows}


def test_filter_then_take_first_five_per_note():
    order = build_order({"n1": [f"a{i}" for i in range(8)], "n2": ["b0", "b1"]})
    labels = labels_for(order, labels_of({"a3", "a4", "a5", "a6", "a7", "b1"}))
    arm = S.parse_arm("rule6")
    keep = lambda i: i not in ("a0", "a1", "a2", "b0", "b1")                  # 앞의 셋을 거르면 뒤의 다섯이 올라온다
    r = S.score_arm(arm, order, keep, labels, 4, 5)
    assert (r["shown"], r["passed"], r["precision"], r["notes_with_marks"], r["quantity"]) == (5, 5, 1.0, 1, 0.25)
    assert (r["dropped_pass"], r["dropped_fail"], r["candidates_kept"]) == (1, 4, 5)       # b1 은 통과였는데 버렸다
    none = S.score_arm(S.parse_arm("none"), order, lambda i: True, labels, 4, 5)
    assert none["shown"] == 7 and none["passed"] == 2 + 1 and none["notes_with_marks"] == 2 and none["dropped_pass"] == 0
    assert none["precision"] == pytest.approx(3 / 7) and none["fail_reasons"]["different_sense"] == 4


def test_fail_reasons_independent_precision_and_unlabeled():
    order = build_order({"n1": ["a", "b", "c", "d"]})
    labels = {"a": {"passed": True, "fail_reason": None, "independent": False},
              "b": {"passed": False, "fail_reason": "generic", "independent": False},
              "c": {"passed": False, "fail_reason": "fragment", "independent": False}}          # d 는 라벨이 없다
    r = S.score_arm(S.parse_arm("none"), order, lambda i: True, labels, 1, 5)
    assert r["shown"] == 4 and r["labeled"] == 3 and r["precision"] == pytest.approx(1 / 3)
    assert r["independent_passed"] == 0 and r["independent_labeled"] == 3 and r["independent_precision"] == 0
    assert r["fail_reasons"]["generic"] == 1 and r["fail_reasons"]["fragment"] == 1 and sum(r["fail_reasons"].values()) == 2
    dropped = S.score_arm(S.parse_arm("rule6"), order, lambda i: False, labels, 1, 5)
    assert dropped["shown"] == 0 and dropped["precision"] is None and (dropped["dropped_pass"], dropped["dropped_fail"], dropped["dropped_unlabeled"]) == (1, 2, 1)


def result(arm, notes, passed, labeled):
    return {"arm": arm, "notes_with_marks": notes, "passed": passed, "labeled": labeled}


def test_selection_needs_precision_at_least_rule6_then_largest_quantity():
    rs = [result("none", 50, 20, 100), result("rule6", 10, 8, 10),
          result("dec(0.9)", 6, 6, 6),          # 정밀도는 높지만 양이 작다
          result("dec(0.5)", 9, 8, 10),         # 정밀도 같음, 양 9
          result("dec(0.1)", 20, 12, 20),       # 정밀도 0.6 < 0.8: 탈락
          result("identity-loose", 15, 12, 15)] # 0.8, 양 15
    assert S.select_arm(rs) == "identity-loose"
    assert S.select_arm([r for r in rs if r["arm"] != "identity-loose"]) == "dec(0.5)"
    assert S.select_arm([result("none", 5, 5, 5), result("rule6", 3, 1, 3), result("dec(0.1)", 1, 0, 1)]) is None
    assert S.select_arm([result("none", 5, 5, 5)]) is None


def test_selection_tiebreaks_precision_then_fewer_questions_then_lower_threshold():
    base = result("rule6", 10, 5, 10)
    # 양이 같으면 정밀도가 높은 쪽
    assert S.select_arm([base, result("dec(0.5)", 12, 9, 12), result("dec(0.6)", 12, 10, 12)]) == "dec(0.6)"
    # 양·정밀도가 같으면 질문이 적은 쪽: identity < dec < dec2
    tie = [result("dec2(0.5,0.3)", 12, 9, 12), result("dec(0.5)", 12, 9, 12), result("identity-strict", 12, 9, 12)]
    assert S.select_arm([base, *tie]) == "identity-strict"
    assert S.select_arm([base, *tie[:2]]) == "dec(0.5)"
    # 질문 수도 같으면 문턱이 낮은 쪽
    assert S.select_arm([base, result("dec(0.7)", 12, 9, 12), result("dec(0.4)", 12, 9, 12)]) == "dec(0.4)"
    assert S.select_arm([base, result("dec2(0.7,0.3)", 12, 9, 12), result("dec2(0.5,0.7)", 12, 9, 12), result("dec2(0.5,0.3)", 12, 9, 12)]) == "dec2(0.5,0.3)"
    # rule6+ 는 같은 질문 수로 세고 문턱이 같으면 없는 쪽이 먼저다
    assert S.select_arm([base, result("rule6+dec(0.5)", 12, 9, 12), result("dec(0.5)", 12, 9, 12)]) == "dec(0.5)"
    assert S.select_arm([base, result("rule6+dec(0.5)", 12, 9, 12), result("dec2(0.3,0.3)", 12, 9, 12)]) == "rule6+dec(0.5)"
    # 비교는 정확한 분수로 한다: 3/7 vs 6/14 는 같다
    assert S.select_arm([result("rule6", 1, 3, 7), result("dec(0.9)", 5, 6, 14), result("dec(0.2)", 5, 3, 7)]) == "dec(0.2)"


# ---------------------------------------------------------------- 규칙 (rules)

class FakeExtractor:
    def __init__(self, per_body):
        self.per_body = per_body

    def candidates(self, body):
        return [SimpleNamespace(key=k) for k in self.per_body.get(body, ())]


def concept(label, start=3, end=5):
    return {"label": label, "key": label.lower(), "mentions": [{"start": start, "end": end, "surface": label}]}


def test_identity_rules_values_and_context_per_note():
    shared = [f"공통{i}" for i in range(6)]
    cur = {"id": "n/1.md", "topic": "n", "topicName": "지금과목", "title": "t", "body": "BODY-N", "concepts": [concept("스택")]}
    same_ctx = {"id": "o/1.md", "topic": "o", "topicName": "예전과목", "title": "t", "body": "BODY-O", "concepts": [concept("스택")]}
    other_ctx = {"id": "o/2.md", "topic": "o", "topicName": "예전과목", "title": "t", "body": "BODY-P", "concepts": [concept("스택")]}
    notes = {n["id"]: n for n in (cur, same_ctx, other_ctx)}
    ctx = S.NoteContext(FakeExtractor({"BODY-N": ["스택"] + shared, "BODY-O": ["스택"] + shared, "BODY-P": ["스택", "무관1", "무관2", "무관3"]}), notes)
    marks = {"run": "r", "split": "tune", "marks": {"n/1.md": [mark("스택", "o/1.md", 0), mark("스택", "o/2.md", 50)]}}
    rules = S.identity_rules(marks, notes, ctx)
    ids = [S.candidate_id("n/1.md", m) for m in marks["marks"]["n/1.md"]]
    assert set(rules) == set(ids)
    assert rules[ids[0]] == {"strict": "same", "loose": "same"}                         # 문맥이 크게 겹친다
    assert rules[ids[1]] == {"strict": "uncertain", "loose": "uncertain"}               # 다른 과목이고 문맥이 겹치지 않는다
    dist = S.distribution(rules)
    assert dist["strict"] == {"same": 1, "uncertain": 1, "different": 0} and dist["loose"]["same"] == 1


def test_loose_keeps_a_weak_overlap_that_strict_does_not_when_topics_differ():
    cur = {"id": "n/1.md", "topic": "n", "topicName": "가", "title": "t", "body": "N", "concepts": [concept("스택")]}
    old = {"id": "o/1.md", "topic": "o", "topicName": "나", "title": "t", "body": "O", "concepts": [concept("스택")]}
    notes = {n["id"]: n for n in (cur, old)}
    left = [f"가{i}" for i in range(14)] + ["m1", "m2"]                  # 겹침 2개, 작은 쪽의 2/16 = 12.5% -> 약한 겹침 이상
    right = [f"나{i}" for i in range(14)] + ["m1", "m2"]
    ctx = S.NoteContext(FakeExtractor({"N": ["스택", *left], "O": ["스택", *right]}), notes)
    marks = {"run": "r", "split": "tune", "marks": {"n/1.md": [mark("스택", "o/1.md", 0)]}}
    (rule,) = S.identity_rules(marks, notes, ctx).values()
    assert rule["loose"] != "different" and rule["strict"] in ("uncertain", "same") and rule["loose"] in ("same", "uncertain")


# ---------------------------------------------------------------- 파일 흐름과 출력

def write_run(out, per_note, passed, answer_for=None):
    """OUT 에 marks.json, items.json, verdicts, summary.json 을 지어 쓴다. passed: 통과한 후보 키워드 집합."""
    marks = marks_of(per_note)
    run_dir = out / "rounds" / "r"
    P.write_json(run_dir / "marks.json", marks)
    cands = [(nid, i, m) for nid, rows in S.ordered_candidates(marks) for i, m in rows]
    items = [{"id": i, "text": f"문항 {SECRET}", "trap": False, "kind": None, "features": {}} for _, i, _ in cands]
    traps = [{"id": f"t{k:015x}", "text": "함정", "trap": True, "kind": "generic", "features": {}} for k in range(4)]
    P.write_json(run_dir / "items.json", items + traps)
    for p in J.PROVIDERS:
        rows = []
        for _, i, m in cands:
            show = m["key"] in passed
            rows.append({"id": i, "answer": {"verdict": "show", "reason": None} if show else {"verdict": "hide", "reason": "different_sense"}})
        rows += [{"id": t["id"], "answer": {"verdict": "hide", "reason": "generic"}} for t in traps]
        P.write_json(run_dir / f"verdicts-{p}.json", rows)
    P.write_json(run_dir / "summary.json", {"positive_denominator": 4})
    return marks, cands


def test_load_labels_follow_judge_rules_and_independent_flag(tmp_path):
    _, cands = write_run(tmp_path, {"n/1.md": ["가", "나", "다"]}, {"가", "나"})
    # 구글만 나를 hide 로 바꾼다: 세 모델 중 둘이 show 라 통과이지만 Claude·Gemini 둘 다 show 는 아니다
    rows = P.read_json(tmp_path / "rounds" / "r" / "verdicts-google.json")
    for r in rows:
        if r["id"] == cands[1][1]:
            r["answer"] = {"verdict": "hide", "reason": "generic"}
    P.write_json(tmp_path / "rounds" / "r" / "verdicts-google.json", rows)
    lab = S.load_labels(tmp_path, "r")
    L = lab["labels"]
    assert (L[cands[0][1]]["passed"], L[cands[0][1]]["independent"]) == (True, True)
    assert (L[cands[1][1]]["passed"], L[cands[1][1]]["independent"]) == (True, False)
    assert L[cands[2][1]]["passed"] is False and L[cands[2][1]]["fail_reason"] == "different_sense" and lab["independent_valid"] is True


def test_evaluate_end_to_end_files_carry_numbers_only(tmp_path, monkeypatch, capsys):
    per_note = {"n/1.md": ["가", "나", "다", "라", "마", "바", "사"], "n/2.md": ["아", "자"]}
    marks, cands = write_run(tmp_path, per_note, {"바", "사", "자"})
    run_dir = tmp_path / "rounds" / "r"
    id_of = {m["key"]: i for _, i, m in cands}
    P.write_json(run_dir / "sense-rules.json", {i: {"strict": "same" if m["key"] in ("바", "사", "자") else "uncertain", "loose": "same"} for _, i, m in cands})
    P.write_json(run_dir / "sense-decisions.json", {"model": "m-test", "prompt_version": S.PROMPT_VERSION, "stats": {"requests": len(cands)},
                                                    "items": {i: {"sense": 0.9 if m["key"] in ("바", "사", "자") else 0.1, "explains": 0.9, "seconds": 1.0, "cached": False}
                                                              for _, i, m in cands if m["key"] != "마"}})
    monkeypatch.setattr(S, "baseline_ids", lambda out, marks, path: ({id_of["마"], id_of["바"], id_of["사"], "다른-id"}, 5))
    assert S.main(["evaluate", "--out", str(tmp_path), "--run", "r"]) == 0
    rep = json.loads((run_dir / "sense-eval.json").read_text(encoding="utf-8"))
    by = {a["arm"]: a for a in rep["arms"]}
    assert rep["rule6_candidates"] == 3 and rep["rule6_unmatched"] == 1 and rep["shown_cap"] == 5 and rep["candidates"] == 9
    assert (by["none"]["shown"], by["none"]["passed"], by["none"]["notes_with_marks"]) == (7, 1, 2)     # 첫 노트는 가~마 다섯 개, 둘째 노트는 아·자
    assert (by["rule6"]["shown"], by["rule6"]["passed"], by["rule6"]["notes_with_marks"]) == (3, 2, 1)   # 마·바·사: 걸러서 앞으로 올라온다
    assert (by["rule6"]["dropped_pass"], by["rule6"]["dropped_fail"]) == (1, 5)
    assert (by["identity-strict"]["shown"], by["identity-strict"]["passed"], by["identity-strict"]["notes_with_marks"]) == (3, 3, 2)
    assert (by["dec(0.5)"]["shown"], by["dec(0.5)"]["passed"]) == (4, 3)               # 마는 답이 없어 6번 기준(남김)을 따른다
    assert by["dec(0.5)"]["quantity"] == by["dec(0.5)"]["notes_with_marks"] / 4
    assert by["rule6+dec(0.5)"]["shown"] == 3                                          # 자는 6번 기준에서 떨어진다
    assert rep["selected"] == "identity-strict"                                          # 정밀도 100%, 양 2/4 로 가장 크다 (dec(0.2)~ 는 정밀도 75%)
    for name in ("sense-rules.json", "sense-eval.json"):
        assert SECRET not in (run_dir / name).read_text(encoding="utf-8")
    assert SECRET not in capsys.readouterr().out


def test_arm_option_writes_a_separate_small_file(tmp_path, monkeypatch):
    marks, cands = write_run(tmp_path, {"n/1.md": ["가", "나"]}, {"가"})
    run_dir = tmp_path / "rounds" / "r"
    P.write_json(run_dir / "sense-decisions.json", {"model": "m", "prompt_version": S.PROMPT_VERSION, "stats": {},
                                                    "items": {i: {"sense": 0.6, "explains": 0.4, "seconds": 1.0, "cached": False} for _, i, _ in cands}})
    monkeypatch.setattr(S, "baseline_ids", lambda out, marks, path: (set(), 5))
    assert S.main(["evaluate", "--out", str(tmp_path), "--run", "r", "--arm", "dec2(0.5,0.3)"]) == 0
    rep = json.loads((run_dir / "sense-eval-arm.json").read_text(encoding="utf-8"))
    assert [a["arm"] for a in rep["arms"]] == ["none", "rule6", "dec2(0.5,0.3)"] and rep["selected"] is None
    assert not (run_dir / "sense-eval.json").exists()
    with pytest.raises(SystemExit):                                                    # 규칙 파일이 없으면 그 팔은 계산하지 못한다
        S.main(["evaluate", "--out", str(tmp_path), "--run", "r", "--arm", "identity-strict"])


def test_decide_dry_run_counts_requests_and_cache_without_calling(tmp_path, monkeypatch, capsys):
    marks = marks_of({"n/1.md": ["스택", "큐"], "n/2.md": ["힙"]})
    P.write_json(tmp_path / "rounds" / "r" / "marks.json", marks)
    monkeypatch.setattr(S.P, "load_notes", lambda out: list(NOTES.values()))
    monkeypatch.setenv(S.MODEL_ENV, "m-test")
    assert S.main(["decide", "--out", str(tmp_path), "--run", "r", "--dry-run"]) == 0
    assert "요청 3개" in capsys.readouterr().out
    reqs = S.requests_of(marks, NOTES, "m-test")
    first = next(iter(reqs.values()))
    P.write_json(S.cache_path(tmp_path, first["key"]), {"sense": 0.1, "explains": 0.2, "seconds": 1.0})
    S.main(["decide", "--out", str(tmp_path), "--run", "r", "--dry-run"])
    assert "캐시에 있는 것 1개" in capsys.readouterr().out
    assert not (tmp_path / "rounds" / "r" / "sense-decisions.json").exists()


def test_decisions_file_has_numbers_and_ids_only(tmp_path):
    run_decide(tmp_path, FakeClient(usage={"input_tokens": 3, "output_tokens": 1}))
    text = (tmp_path / "rounds" / "r" / "sense-decisions.json").read_text(encoding="utf-8")
    assert SECRET not in text and "스택" not in text
    assert all(re.fullmatch(r"[0-9a-f]{16}", k) for k in json.loads(text)["items"])
    assert not any(SECRET in p.read_text(encoding="utf-8") for p in (tmp_path / "sense" / "cache").glob("*.json"))     # 캐시에도 입력 글은 없다
