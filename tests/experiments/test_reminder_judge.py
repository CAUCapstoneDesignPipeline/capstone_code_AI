"""판정 집계(judge.py): 응답 읽기, 다시 부르기, 모델 제외, 통과 규칙, 실패 이유, fixer-input 에 문장이 새지 않는지. 가짜 LLM 만 쓴다."""

import json

import pytest

from experiments.analogy.llm import Result
from experiments.reminder import judge as J
from experiments.reminder import prepare as P

SHOW = {"whole_concept": True, "course_concept": True, "same_sense": True, "explains": True, "verdict": "show", "reason": None}


def hide(reason):
    return {"whole_concept": True, "course_concept": True, "same_sense": False, "explains": False, "verdict": "hide", "reason": reason}


def ans(verdict, reason=None):
    return {"verdict": "show", "reason": None} if verdict == "show" else {"verdict": "hide", "reason": reason}


def item(i, trap=False, **features):
    base = {"by": ["title"], "df": 4, "topics": 2, "tokens": 1, "script": "hangul", "definition": False, "key_chars": 3,
            "mentions": 2, "sentence_chars": 50, "timing": "earlier", "score": 1.0}
    return {"id": f"{i:016x}", "text": f"문항 {i}", "trap": trap, "kind": "generic" if trap else None, "features": {} if trap else {**base, **features}}


def build(n_marks=10, n_traps=10):
    return [item(i) for i in range(n_marks)] + [item(100 + i, trap=True) for i in range(n_traps)]


def answers_for(items, per_model):
    """per_model: {제공자: 함수(item) -> 답 | None}"""
    return {p: {i["id"]: per_model[p](i) for i in items} for p in J.PROVIDERS}


def always(a):
    return lambda it: a


def trap_hides(mark_answer):
    """함정은 모두 hide, 표시는 mark_answer(it)"""
    return lambda it: ans("hide", "generic") if it["trap"] else mark_answer(it)


# ---------------------------------------------------------------- 응답 읽기

@pytest.mark.parametrize("payload,ok", [
    (SHOW, True), (hide("fragment"), True), ({"verdict": "show", "reason": "fragment"}, True),
    ({"verdict": "hide", "reason": None}, False), ({"verdict": "hide", "reason": "other"}, False), ({"verdict": "maybe"}, False),
    ({"reason": "generic"}, False), ([1, 2], False), (None, False), ("hide", False)])
def test_parse_answer(payload, ok):
    got = J.parse_answer(Result(text="x", json=payload))
    assert (got is not None) == ok
    if ok:
        assert got["verdict"] == payload["verdict"] and (got["reason"] is None) == (payload["verdict"] == "show")


def test_parse_answer_error_and_missing():
    assert J.parse_answer(None) is None and J.parse_answer(Result(error="boom")) is None
    got = J.parse_answer(Result(json={"verdict": "show", "whole_concept": "예", "explains": True}))
    assert got["explains"] is True and got["whole_concept"] is None


def test_build_prompt():
    assert J.build_prompt("지시문\n", "문항") == "지시문\n\n문항"
    assert J.build_prompt("앞 {{ITEM}} 뒤", "문항") == "앞 문항 뒤"


# ---------------------------------------------------------------- 다시 부르기

class FakeLLM:
    def __init__(self, rule):
        self.rule, self.jobs = rule, []

    def map(self, jobs):
        self.jobs.extend(jobs)
        out = []
        for job in jobs:
            v = self.rule(job)
            out.append(Result(error="boom") if v is None else Result(text=json.dumps(v), json=v))
        return out

    def usage(self, run=None, tag=None, provider=None):
        return {"calls": 7, "input_tokens": 100, "output_tokens": 20}


def test_ask_all_retries_without_cache_up_to_three_times():
    calls = {}

    def rule(job):
        p, prompt, tag = job[:3]
        calls[(p, prompt)] = calls.get((p, prompt), 0) + 1
        if p == "openai" and prompt == "b":
            return None                                         # 끝까지 실패
        if p == "google" and prompt == "b":
            return {"verdict": "hide"} if calls[(p, prompt)] < 3 else SHOW   # 세 번째에 유효
        return SHOW
    llm = FakeLLM(rule)
    out = J.ask_all(llm, {"1": "a", "2": "b"})
    assert out["openai"]["1"]["answer"]["verdict"] == "show" and out["openai"]["1"]["attempts"] == 1
    assert out["openai"]["2"]["answer"] is None and out["openai"]["2"]["attempts"] == 1 + J.RETRIES and calls[("openai", "b")] == 4
    assert out["google"]["2"]["answer"]["verdict"] == "show" and out["google"]["2"]["attempts"] == 3
    first = [j for j in llm.jobs if len(j) == 3]
    again = [j for j in llm.jobs if len(j) == 4]
    assert len(first) == 6 and all(j[3] == {"cache": False} for j in again) and len(again) == 3 + 2
    assert {j[2] for j in llm.jobs} == {"reminder-judge"}
    assert out["anthropic"]["1"]["raw"] and out["openai"]["2"]["error"] == "boom"


# ---------------------------------------------------------------- 집계 규칙

def test_two_of_three_pass_and_fail_reason_majority():
    items = build()
    def per(p):
        def f(it):
            n = int(it["id"], 16)
            if n % 3 == 0:                                      # 셋 모두 show
                return ans("show")
            if n % 3 == 1:                                      # 둘 show, 하나 hide -> 통과
                return ans("hide", "generic") if p == "google" else ans("show")
            return {"anthropic": ans("show"), "openai": ans("hide", "fragment"), "google": ans("hide", "fragment")}[p]   # 하나 show -> 실패
        return trap_hides(f)
    agg = J.aggregate(items, answers_for(items, {p: per(p) for p in J.PROVIDERS}))
    assert agg["judgment"] == "valid" and agg["kept"] == list(J.PROVIDERS)
    ns = [n for n in range(10)]
    want_pass = sum(1 for n in ns if n % 3 in (0, 1))
    assert agg["passed"] == want_pass and agg["precision"] == want_pass / 10
    assert agg["fail_reasons"] == {"fragment": 10 - want_pass, "generic": 0, "different_sense": 0, "passing_mention": 0, "no_answer": 0}
    assert agg["all_same_rate"] == 4 / 10 and agg["disagree_rate"] == 6 / 10             # n%3==0 인 0,3,6,9 가 모두 같은 답


def test_fail_reason_tie_order_and_no_answer():
    items = build(4, 10)
    reasons = {"a": ("fragment", "generic"), "b": ("generic", "different_sense"), "c": ("different_sense", "passing_mention"),
               "d": ("passing_mention", "fragment")}
    table = {items[i]["id"]: pair for i, pair in enumerate(reasons.values())}
    def per(p):
        def f(it):
            r1, r2 = table[it["id"]]
            return {"anthropic": ans("hide", r1), "openai": ans("hide", r2), "google": ans("show")}[p]
        return trap_hides(f)
    agg = J.aggregate(items, answers_for(items, {p: per(p) for p in J.PROVIDERS}))
    # 동률이면 fragment, generic, different_sense, passing_mention 순으로 앞의 것
    assert agg["items"][items[0]["id"]]["fail_reason"] == "fragment"
    assert agg["items"][items[1]["id"]]["fail_reason"] == "generic"
    assert agg["items"][items[2]["id"]]["fail_reason"] == "different_sense"
    assert agg["items"][items[3]["id"]]["fail_reason"] == "fragment"
    assert agg["precision"] == 0.0 and sum(agg["fail_reasons"].values()) == 4


def test_no_answer_counts_as_hide_and_reason_when_nobody_hid():
    items = build(10, 10)
    marks = [i for i in items if not i["trap"]]
    def per(p):
        def f(it):
            if it["id"] == marks[0]["id"]:                       # 하나는 show, 둘은 답 없음
                return ans("show") if p == "anthropic" else None
            if it["id"] == marks[1]["id"]:                       # 둘 show, 하나는 답 없음 -> 통과
                return None if p == "google" else ans("show")
            return ans("show")
        return trap_hides(f)
    agg = J.aggregate(items, answers_for(items, {p: per(p) for p in J.PROVIDERS}))
    assert agg["items"][marks[0]["id"]] == {"passed": False, "fail_reason": "no_answer"}
    assert agg["items"][marks[1]["id"]]["passed"] is True
    assert agg["precision"] == 9 / 10
    assert agg["models"]["openai"]["no_answer"] == 0.1 and not agg["models"]["openai"]["excluded"]      # 0.1 은 넘지 않은 것
    assert agg["all_same_rate"] == 8 / 10                       # 답 없음이 있는 문항은 갈린 것


def test_model_with_low_trap_filter_is_dropped_and_two_left_need_both():
    items = build(10, 10)
    traps = [i for i in items if i["trap"]]
    leaky = {t["id"] for t in traps[:2]}                        # 함정 2개를 못 거름 -> 0.8
    def per(p):
        def f(it):
            if it["trap"]:
                return ans("show") if (p == "openai" and it["id"] in leaky) else ans("hide", "generic")
            n = int(it["id"], 16)
            return {"anthropic": ans("show"), "openai": ans("show"), "google": ans("show") if n < 5 else ans("hide", "generic")}[p]
        return f
    agg = J.aggregate(items, answers_for(items, {p: per(p) for p in J.PROVIDERS}))
    assert agg["models"]["openai"]["trap_filter"] == 0.8 and agg["models"]["openai"]["excluded_by"] == ["trap_filter"]
    assert agg["kept"] == ["anthropic", "google"] and agg["judgment"] == "valid"
    assert agg["precision"] == 5 / 10                           # 둘이면 둘 다 show 일 때만 (openai 가 show 여도 소용없다)
    assert agg["fail_reasons"]["generic"] == 5
    assert J.aggregate(items, answers_for(items, {p: per(p) for p in J.PROVIDERS}))["models"]["anthropic"]["trap_filter"] == 1.0


def test_trap_filter_boundary_and_unanswered_traps():
    items = build(10, 10)
    traps = [i for i in items if i["trap"]]
    def per(missed):
        return lambda it: (ans("show") if it["id"] in {t["id"] for t in traps[:missed]} else ans("hide", "generic")) if it["trap"] else ans("show")
    agg = J.aggregate(items, answers_for(items, {"anthropic": per(1), "openai": per(0), "google": per(0)}))
    assert agg["models"]["anthropic"]["trap_filter"] == 0.9 and not agg["models"]["anthropic"]["excluded"]
    gone = lambda it: None if it["trap"] and it["id"] == traps[0]["id"] else per(0)(it)           # 답 없는 함정은 거르지 못한 것
    agg = J.aggregate(items, answers_for(items, {"anthropic": per(0), "openai": per(0), "google": gone}))
    assert agg["models"]["google"]["trap_filter"] == 0.9 and not agg["models"]["google"]["excluded"]
    gone2 = lambda it: None if it["trap"] and it["id"] in {t["id"] for t in traps[:2]} else per(0)(it)
    agg = J.aggregate(items, answers_for(items, {"anthropic": per(0), "openai": per(0), "google": gone2}))
    assert agg["models"]["google"]["excluded"] and agg["kept"] == ["anthropic", "openai"]


def test_model_with_many_no_answers_is_dropped():
    items = build(10, 10)
    marks = [i for i in items if not i["trap"]]
    miss = {m["id"] for m in marks[:2]}                         # 0.2 > 0.1
    per = {"anthropic": trap_hides(always(ans("show"))), "openai": trap_hides(always(ans("show"))),
           "google": trap_hides(lambda it: None if it["id"] in miss else ans("show"))}
    agg = J.aggregate(items, answers_for(items, per))
    assert agg["models"]["google"]["excluded_by"] == ["no_answer"] and agg["kept"] == ["anthropic", "openai"] and agg["precision"] == 1.0


def test_one_model_left_means_no_judgment():
    items = build(10, 10)
    bad = lambda it: ans("show")                                  # 함정을 하나도 거르지 못한다
    good = trap_hides(always(ans("show")))
    agg = J.aggregate(items, answers_for(items, {"anthropic": good, "openai": bad, "google": bad}))
    assert agg["judgment"] == "invalid" and agg["precision"] is None and agg["passed"] is None and agg["fail_reasons"] is None
    assert agg["kept"] == ["anthropic"]
    assert all(r["passed"] is None for r in agg["items"].values())
    assert agg["all_same_rate"] is not None
    none = J.aggregate(items, answers_for(items, {p: bad for p in J.PROVIDERS}))
    assert none["kept"] == [] and none["judgment"] == "invalid"


def test_criteria_result():
    assert J.criteria_result(2 / 3, 1 / 3) == {"precision_min": 2 / 3, "quantity_min": 1 / 3, "precision_ok": True, "quantity_ok": True, "pass": True}
    assert J.criteria_result(0.66, 0.5)["pass"] is False and J.criteria_result(0.7, 0.3)["quantity_ok"] is False
    assert J.criteria_result(None, 0.5)["pass"] is None and J.criteria_result(0.7, None)["pass"] is None


def test_bins():
    assert [J._bins(v, J.DF_BINS) for v in (1, 2, 3, 5, 6, 10, 11, 20, 21, 99)] == ["1~2", "1~2", "3~5", "3~5", "6~10", "6~10", "11~20", "11~20", "21+", "21+"]
    assert [J._bins(v, J.MENTION_BINS) for v in (1, 2, 3, 4, 9, 10)] == ["1", "2~3", "2~3", "4~9", "4~9", "10+"]
    assert [J._bins(v, J.TOKEN_BINS) for v in (1, 2, 3, 4)] == ["1", "2", "3+", "3+"]


# ---------------------------------------------------------------- 실행과 fixer-input

SECRET_WORDS = ["비밀키워드", "비밀제목", "비밀현재문장", "비밀예전문장", "비밀지시문"]


def setup_round(tmp_path, n_marks=9, n_traps=10):
    items = []
    for i in range(n_marks):
        it = item(i, df=[1, 4, 8, 15, 30][i % 5], by=["title"] if i % 2 else ["title", "heading"], script=["hangul", "ascii", "mixed"][i % 3])
        it["text"] = f"- 키워드: 비밀키워드{i}\n- 지금 노트: 과목 / 비밀제목{i}\n  문장: 비밀현재문장{i}\n- 예전 노트: 과목 / 비밀제목\n  문장: 비밀예전문장{i}"
        items.append(it)
    for i in range(n_traps):
        t = item(100 + i, trap=True)
        t["text"] = f"- 키워드: 경우\n- 지금 노트: 과목 / 비밀제목\n  문장: 비밀현재문장 {i}\n- 예전 노트: 과목 / 비밀제목\n  문장: 비밀예전문장 t{i}"
        items.append(t)
    items.sort(key=lambda i: i["id"])
    run_dir = tmp_path / "rounds" / "r1"
    P.write_json(run_dir / "items.json", items)
    cfg = {"name": "r1", "description": "시험 기준", "max_marks": 5, "shape": {"deny": ["비밀키워드0"]}}
    P.write_json(run_dir / "marks.json", {"run": "r1", "split": "tune", "config": cfg,
                                          "stats": {"notes": 20, "positive_denominator": 18, "notes_with_marks": 9, "quantity": 0.5, "marks": 12}, "marks": {}})
    return items


def verdict_rule(job):
    provider, prompt = job[0], job[1]
    if "경우" in prompt:                                             # 함정
        return hide("generic")
    n = int(next(w for w in prompt.split() if w.startswith("비밀키워드"))[len("비밀키워드"):])
    if n % 3 == 0:
        return SHOW
    if n % 3 == 1:
        return SHOW if provider != "google" else hide("passing_mention")
    return hide("fragment") if provider != "anthropic" else SHOW


def test_run_judge_writes_summary_verdicts_and_a_clean_fixer_input(tmp_path):
    setup_round(tmp_path)
    llm = FakeLLM(verdict_rule)
    s = J.run_judge(tmp_path, "r1", "비밀지시문 내용", llm)
    run_dir = tmp_path / "rounds" / "r1"
    assert all((run_dir / f"verdicts-{p}.json").exists() for p in J.PROVIDERS)
    assert s["judgment"] == "valid" and s["judged_marks"] == 9 and s["traps"] == 10
    assert s["precision"] == pytest.approx(6 / 9) and s["quantity"] == 0.5 and s["positive_denominator"] == 18 and s["notes_with_marks"] == 9 and s["marks_total"] == 12
    assert s["criteria"]["precision_ok"] is True and s["criteria"]["quantity_ok"] is True and s["criteria"]["pass"] is True
    assert s["fail_reasons"]["fragment"] == 3 and set(s["models"]) == set(J.PROVIDERS)
    assert s["tokens"]["total"]["input_tokens"] == 100 and s["config"] == "r1" and s["split"] == "tune"
    assert all(m["model"] and m["effort"] for m in s["models"].values())
    prompts = {j[1] for j in llm.jobs}
    assert all(p.startswith("비밀지시문 내용\n\n- 키워드:") for p in prompts)

    v = json.loads((run_dir / "verdicts-openai.json").read_text(encoding="utf-8"))
    assert len(v) == 19 and {"id", "answer", "raw", "error", "attempts"} <= set(v[0])

    fixer_text = (run_dir / "fixer-input.json").read_text(encoding="utf-8")
    for w in SECRET_WORDS[1:4] + ["비밀지시문", "text", "경우"]:
        assert w not in fixer_text
    assert "passing_mention" in fixer_text and "positive_denominator" in fixer_text
    fx = json.loads(fixer_text)
    assert set(fx) == {"config", "split", "quantity", "marks_total", "judged_marks", "judgment", "precision", "fail_reasons", "tables"}
    assert fx["config"]["name"] == "r1" and fx["precision"] == s["precision"] and fx["split"] == "tune"
    assert set(fx["tables"]) == {"by", "df", "topics", "tokens", "script", "key_chars", "mentions", "definition", "sentence_chars", "timing"}
    for name, rows in fx["tables"].items():
        assert all(set(r) == {"bin", "items", "passed", "fail_reasons"} for r in rows)
    by_df = {r["bin"]: r for r in fx["tables"]["df"]}
    assert sum(r["items"] for r in by_df.values()) == 9 and sum(r["passed"] for r in by_df.values()) == 6
    assert sum(r["items"] for r in fx["tables"]["by"]) == 9 + 5                           # title 9 + heading 5 (짝수 번호 문항)
    assert all(sum(r["fail_reasons"].values()) == r["items"] - r["passed"] for r in by_df.values())
    for bad in ("비밀키워드0",):                                                         # 설정의 deny 목록은 설정이라 들어 있을 수 있다
        assert bad in json.dumps(fx["config"], ensure_ascii=False)


def test_run_judge_invalid_judgment_has_no_precision(tmp_path):
    setup_round(tmp_path)
    llm = FakeLLM(lambda job: SHOW)                                          # 모든 모델이 함정을 거르지 못한다
    s = J.run_judge(tmp_path, "r1", "지시문", llm)
    assert s["judgment"] == "invalid" and s["precision"] is None and s["criteria"]["pass"] is None
    assert all(m["excluded"] for m in s["models"].values())
    fx = json.loads((tmp_path / "rounds" / "r1" / "fixer-input.json").read_text(encoding="utf-8"))
    assert fx["precision"] is None and all(r["passed"] is None for r in fx["tables"]["df"])


def test_main_dry_run_makes_no_calls(tmp_path, capsys, monkeypatch):
    setup_round(tmp_path)
    monkeypatch.setattr(J, "LLM", lambda **kw: pytest.fail("호출하면 안 된다"))
    assert J.main(["--out", str(tmp_path), "--run", "r1", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "문항 19개 (표시 9개, 함정 10개)" in text and "57회" in text
    with pytest.raises(SystemExit):
        J.main(["--out", str(tmp_path), "--run", "r1"])


def test_main_builds_llm_with_budget_and_out_dir(tmp_path, capsys, monkeypatch):
    setup_round(tmp_path)
    seen = {}
    def fake_llm(**kw):
        seen.update(kw)
        return FakeLLM(verdict_rule)
    monkeypatch.setattr(J, "LLM", fake_llm)
    monkeypatch.setattr(J.E, "load_env", lambda: {})
    instr = tmp_path / "instr.md"
    instr.write_text("지시문", encoding="utf-8")
    assert J.main(["--out", str(tmp_path), "--run", "r1", "--instructions", str(instr)]) == 0
    assert seen == {"run": "r1", "budget": 8_000_000, "out_dir": tmp_path / "llm"}
    text = capsys.readouterr().out
    assert "정밀도 66.7%" in text and "양 50.0% (9/18)" in text and "종합 True" in text and "지시문" not in text
