"""중심 판정(central.py): 대상 고르기, 문항 글 모양, 함정, 응답 읽기와 다시 부르기, 집계 규칙, 파일 흐름. 지어낸 노트와 가짜 LLM 만 쓴다."""

import json
import re

import pytest

from experiments.analogy.llm import Result
from experiments.reminder import central as Z
from experiments.reminder import criteria as C
from experiments.reminder import prepare as P
from reminder_util import config, note

TOPICS = ["a", "b", "c", "d"]


def world(n=40, prefix=""):
    """과목 4개에 노트 n개. 노트마다 고유 낱말이 제목줄과 문장에 나온다."""
    notes = []
    for i in range(n):
        topic = TOPICS[i % 4]
        word = f"{prefix}키워드{i:02d}"
        body = f"# {word} 노트\n## 소제목 {i}\n{word}는 이 노트에서 다루는 개념이다. 둘째 문장에도 {word}가 나온다.\n"
        notes.append(note(f"{topic}/{prefix}{i:02d}.md", topic, i % 3, f"{i:02d} {word}", body, [word], topic_name=f"과목{topic}"))
    return notes


# ---------------------------------------------------------------- 문항 글

def test_central_id_is_stable_16_hex_and_depends_on_note_and_key():
    a = Z.central_id("n1", "스택")
    assert a == Z.central_id("n1", "스택") and re.fullmatch(r"[0-9a-f]{16}", a)
    assert len({a, Z.central_id("n2", "스택"), Z.central_id("n1", "큐")}) == 3


def test_render_shape():
    assert Z.render("운영체제", "03 가상 메모리", ["페이징", "TLB"], "TLB", ["TLB는 짝을 담는다.", "TLB 미스다."]) == (
        "- 노트: 운영체제 / 03 가상 메모리\n  소제목: 페이징 · TLB\n- 키워드: TLB\n- 키워드가 나오는 문장:\n  1. TLB는 짝을 담는다.\n  2. TLB 미스다.")
    assert "  소제목: (없음)\n" in Z.render("과목", "제목", [], "k", ["문장"])
    many = Z.render("과목", "제목", [f"h{i}" for i in range(40)], "k", ["문장"])
    sub = many.split("\n")[1]
    assert sub.count(" · ") == 29 and sub.endswith("h29") and "h30" not in sub


def test_key_sentences_order_limit_dedupe_and_clip():
    body = "처음 스택이다. 스택 스택 둘이다.\n" + "\n".join(f"{i}번째 스택이다." for i in range(3, 9)) + "\n스택" + "가" * 400 + "\n"
    n = note("n", "a", 1, "t", body, ["스택"])
    idx = C.NoteIndex(n)
    got = Z.key_sentences(idx, n["concepts"][0])
    assert got[:3] == ["처음 스택이다.", "스택 스택 둘이다.", "3번째 스택이다."] and len(got) == 5            # 한 문장에 언급이 둘이어도 한 번, 최대 5개
    n2 = note("n", "a", 1, "t", "스택" + "가" * 400 + "\n", ["스택"])
    assert len(Z.key_sentences(C.NoteIndex(n2), n2["concepts"][0])[0]) == 300
    n3 = note("n", "a", 1, "t", "- 스택은 같다.\n- 스택은 같다.\n  - 스택은 다르다.\n", ["스택"])
    assert Z.key_sentences(C.NoteIndex(n3), n3["concepts"][0]) == ["스택은 같다.", "스택은 다르다."]            # 같은 문장은 한 번만
    assert Z.clip("a\r\nb\nc\rd") == "a b c d"


def test_item_text_uses_the_current_note_and_its_heading_lines():
    n = note("n", "a", 1, "03 큐", "# 큐 개요\n본문이다.\n## 덱\n큐는 선입선출이다. 큐 둘.\n", ["큐"], topic_name="자료구조")
    corpus = C.Corpus([n])
    assert Z.item_text(corpus, "n", "n", "큐") == (
        "- 노트: 자료구조 / 03 큐\n  소제목: 큐 개요 · 덱\n- 키워드: 큐\n- 키워드가 나오는 문장:\n  1. 큐 개요\n  2. 큐는 선입선출이다.\n  3. 큐 둘.")
    plain = note("p", "a", 1, "제목", "큐가 있다.\n", ["큐"], topic_name="자료구조")
    assert "소제목: (없음)" in Z.item_text(C.Corpus([plain]), "p", "p", "큐")


# ---------------------------------------------------------------- 대상 고르기

def mark(key):
    return {"key": key, "label": key}


def tiny():
    """n1 은 후보 3개(상한 2 초과), n2 는 후보 1개."""
    n1 = note("n1", "a", 5, "글 하나", "가가 나나 다다.\n", ["가가", "나나", "다다"], topic_name="과목a")
    n2 = note("n2", "a", 5, "글 둘", "가가를 쓴다.\n", ["가가"], topic_name="과목a")
    return [n1, n2], C.Corpus([n1, n2])


def test_only_notes_over_the_cap_are_targets_and_runs_merge():
    notes, corpus = tiny()
    r1 = {"split": "tune", "config": {"max_marks": 2}, "candidates": {"n1": 3, "n2": 1}, "marks": {"n1": [mark("가가"), mark("나나")], "n2": [mark("가가")]}}
    r2 = {"split": "tune", "config": {"max_marks": 2}, "candidates": {"n1": 3, "n2": 1}, "marks": {"n1": [mark("나나"), mark("다다")], "n2": [mark("가가")]}}
    r3 = {"split": "tune", "config": {"max_marks": 3}, "candidates": {"n1": 3, "n2": 1}, "marks": {"n1": [mark("가가")], "n2": [mark("가가")]}}
    assert Z.over_cap_notes(r1) == ["n1"] and Z.over_cap_notes(r3) == []                          # 후보 수가 상한과 같으면 대상이 아니다
    items, per_run = Z.mark_items(corpus, {"r1": r1, "r2": r2, "r3": r3})
    assert [(i["noteId"], i["key"]) for i in items] == sorted(((i["noteId"], i["key"]) for i in items), key=lambda t: Z.central_id(*t))
    assert {(i["noteId"], i["key"]) for i in items} == {("n1", "가가"), ("n1", "나나"), ("n1", "다다")}      # n2 는 빠지고 나나는 한 번만
    by_key = {i["key"]: i for i in items}
    assert by_key["나나"]["runs"] == ["r1", "r2"] and by_key["가가"]["runs"] == ["r1"] and by_key["다다"]["runs"] == ["r2"]
    assert all(not i["trap"] and i["kind"] is None and i["id"] == Z.central_id("n1", i["key"]) for i in items)
    assert {r: (v["notes"], v["marks"]) for r, v in per_run.items()} == {"r1": (1, 2), "r2": (1, 2), "r3": (0, 0)}
    assert items[0]["text"].startswith("- 노트: 과목a / 글 하나\n  소제목: (없음)\n- 키워드: ")


def mini(tmp_path, monkeypatch=None):
    """criteria 를 두 회차(기본 순서, 언급 수 먼저)로 돌린 지어낸 결과 폴더. 지금 노트 a1 은 후보 5개, a2 는 1개다."""
    keys = ["알파", "베타", "감마", "델타", "엡실론"]
    b1 = note("b1", "b", 1, "알파 베타 감마 델타 엡실론", "# 알파 베타 감마 델타 엡실론\n알파는 첫째이다. 베타는 둘째이다. 감마. 델타. 엡실론.\n", keys, topic_name="과목b")
    a1 = note("a1", "a", 5, "새 글", "# 소제목 하나\n알파 알파 알파를 쓴다. 베타 **베타** 도 쓴다. 감마를 쓴다. 델타를 쓴다. 엡실론을 쓴다.\n", keys, topic_name="과목a")
    a2 = note("a2", "a", 5, "다른 글", "알파를 쓴다.\n", ["알파"], topic_name="과목a")
    c1 = note("c1", "c", 1, "끝 글", "# 끝\n오메가는 끝이다. 오메가 둘.\n", ["오메가"], topic_name="과목c")
    P.write_notes(tmp_path, [a1, a2, b1, c1])
    P.write_json(tmp_path / "split.json", {"seed": "s", "tune": ["a1", "a2", "b1", "c1"], "confirm": []})
    for run, rank in (("base", []), ("men", ["mentions"])):
        cfg = tmp_path / f"{run}.json"
        cfg.write_text(json.dumps(config(name=run, max_marks=2, rank={"current": rank})), encoding="utf-8")
        C.main(["--out", str(tmp_path), "--config", str(cfg), "--split", "tune", "--run", run])
    return a1, a2, b1


def test_build_items_from_real_criteria_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Z, "TRAP_COUNT", 2)
    mini(tmp_path)
    capsys.readouterr()
    base = P.read_json(tmp_path / "rounds" / "base" / "marks.json")
    assert base["candidates"] == {"a1": 5, "a2": 1} and base["stats"]["notes_over_cap"] == 1
    items, per_run, warnings = Z.build_items(tmp_path, "tune", ["base", "men"])
    assert warnings == [] and {r: (v["notes"], v["marks"]) for r, v in per_run.items()} == {"base": (1, 2), "men": (1, 2)}
    marks = [i for i in items if not i["trap"]]
    assert {i["key"] for i in marks} == {"감마", "델타", "알파", "베타"} and {i["noteId"] for i in marks} == {"a1"}        # 다른 키워드가 뽑히는 것만 둘이 다르다
    assert sum(i["trap"] for i in items) == 2 and [i["id"] for i in items] == sorted(i["id"] for i in items)
    assert (tmp_path / "central-traps-tune.json").exists()
    with pytest.raises(SystemExit):
        Z.build_items(tmp_path, "confirm", ["base"])                                           # 다른 분할의 표시


def test_missing_candidates_stop_with_a_hint(tmp_path):
    mini(tmp_path)
    old = P.read_json(tmp_path / "rounds" / "base" / "marks.json")
    old.pop("candidates")
    P.write_json(tmp_path / "rounds" / "r1" / "marks.json", old)
    with pytest.raises(SystemExit, match="candidates"):
        Z.build_items(tmp_path, "tune", ["r1"])


# ---------------------------------------------------------------- 함정

def test_trap_design():
    notes = world()
    by_id = {n["id"]: n for n in notes}
    warnings = []
    traps = Z.build_traps(notes, "tune", warnings)
    assert warnings == [] and len(traps) == 30 and Z.TRAP_COUNT == 30
    assert [t["id"] for t in traps] == sorted(t["id"] for t in traps) and len({t["id"] for t in traps}) == 30
    assert len({t["noteId"] for t in traps}) == 30                                              # 노트마다 하나
    for t in traps:
        cur, old = by_id[t["noteId"]], by_id[t["sourceNoteId"]]
        assert re.fullmatch(r"[0-9a-f]{16}", t["id"]) and t["id"] == Z.central_id(cur["id"], t["key"])
        assert cur["topic"] != old["topic"]
        assert t["key"] not in C.norm(cur["body"]) and t["key"] not in C.norm(cur["title"])      # 이 노트의 본문과 제목에 없다
        assert t["key"] in C.norm(old["body"])
        assert t["text"].startswith(f"- 노트: {cur['topicName']} / {cur['title']}\n  소제목: ")
        sentences = t["text"].split("- 키워드가 나오는 문장:\n")[1]
        assert "  1. " in sentences and all(t["key"] in s.lower() for s in re.findall(r"^  \d\. (.*)$", sentences, re.M))
        assert "소제목 " in t["text"]                                                           # 소제목은 지금 노트의 것


def test_traps_are_deterministic_and_depend_on_split_and_notes():
    notes = world()
    a = Z.build_traps(notes, "tune")
    assert a == Z.build_traps(list(reversed(notes)), "tune")
    assert a != Z.build_traps(notes, "confirm")
    assert a != Z.build_traps(world(prefix="다른"), "tune")


def test_trap_pool_too_small_warns_instead_of_failing():
    warnings = []
    traps = Z.build_traps(world(6)[:2], "tune", warnings)
    assert len(traps) < 30 and warnings
    assert Z.build_traps([], "tune", []) == []


def test_load_or_build_traps_fixes_the_file(tmp_path):
    notes = world()
    first = Z.load_or_build_traps(tmp_path, "tune", notes, [])
    assert (tmp_path / "central-traps-tune.json").exists() and len(first) == 30
    assert Z.load_or_build_traps(tmp_path, "tune", world(prefix="바뀜"), []) == first             # 이후에는 그 파일을 다시 쓴다
    assert Z.load_or_build_traps(tmp_path, "confirm", notes, [], write=False) and not (tmp_path / "central-traps-confirm.json").exists()
    P.write_json(tmp_path / "central-traps-confirm.json", {"split": "tune", "traps": []})
    with pytest.raises(SystemExit):
        Z.load_or_build_traps(tmp_path, "confirm", notes, [])


def test_trap_items_hide_their_origin():
    items = Z.trap_items(Z.build_traps(world(), "tune"))
    assert all(i["trap"] and i["kind"] == "foreign" and i["runs"] == [] for i in items) and {len(i["id"]) for i in items} == {16}


# ---------------------------------------------------------------- 응답 읽기와 다시 부르기

@pytest.mark.parametrize("payload,want", [
    ({"central": True}, {"central": True}), ({"central": False}, {"central": False}), ({"central": True, "x": 1}, {"central": True}),
    ({"central": "true"}, None), ({"central": 1}, None), ({"central": None}, None), ({"verdict": "show"}, None), ([True], None), (None, None)])
def test_parse_answer(payload, want):
    assert Z.parse_answer(Result(text="x", json=payload)) == want


def test_parse_answer_error():
    assert Z.parse_answer(None) is None and Z.parse_answer(Result(error="boom")) is None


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
            return None
        if p == "google" and prompt == "b":
            return {"central": "응"} if calls[(p, prompt)] < 3 else {"central": True}
        return {"central": False}
    llm = FakeLLM(rule)
    out = Z.ask_all(llm, {"1": "a", "2": "b"})
    assert out["openai"]["2"]["answer"] is None and out["openai"]["2"]["attempts"] == 4
    assert out["google"]["2"]["answer"] == {"central": True} and out["google"]["2"]["attempts"] == 3
    assert out["anthropic"]["1"]["answer"] == {"central": False} and out["anthropic"]["1"]["attempts"] == 1
    assert all(j[2] == "reminder-central" for j in llm.jobs)
    first, later = llm.jobs[:6], llm.jobs[6:]
    assert all(len(j) == 3 for j in first) and all(len(j) == 4 and j[3] == {"cache": False} for j in later)


# ---------------------------------------------------------------- 집계

def agg_items(n_marks=10, n_traps=10):
    marks = [{"id": f"m{i:02d}", "trap": False} for i in range(n_marks)]
    traps = [{"id": f"t{i:02d}", "trap": True} for i in range(n_traps)]
    return marks + traps


def answers_for(items, per_model):
    return {p: {i["id"]: per_model[p](i) for i in items} for p in Z.PROVIDERS}


def traps_false(mark_answer):
    return lambda it: False if it["trap"] else mark_answer(it)


PER_RUN = {"x": {"notes": 2, "marks": 6, "ids": [f"m{i:02d}" for i in range(6)]}, "y": {"notes": 1, "marks": 4, "ids": [f"m{i:02d}" for i in range(6, 10)]}}


def test_two_of_three_true_is_central_and_run_numbers():
    items = agg_items()
    n = lambda it: int(it["id"][1:])
    def rule_a(it): return n(it) % 2 == 0                         # 짝수 번호만 true
    def rule_b(it): return n(it) % 2 == 0 or n(it) == 1
    def rule_c(it): return n(it) == 0
    agg = Z.aggregate(items, PER_RUN, answers_for(items, {"anthropic": traps_false(rule_a), "openai": traps_false(rule_b), "google": traps_false(rule_c)}))
    assert agg["judgment"] == "valid" and agg["kept"] == list(Z.PROVIDERS) and agg["marks"] == 10 and agg["traps"] == 10
    central = {i for i, v in agg["items"].items() if v}
    assert central == {"m00", "m02", "m04", "m06", "m08"}                                  # 둘 이상이 true: m01 은 하나뿐이라 빠진다
    assert agg["runs"]["x"] == {"notes": 2, "marks": 6, "central": 3, "ratio": 0.5}
    assert agg["runs"]["y"] == {"notes": 1, "marks": 4, "central": 2, "ratio": 0.5}
    assert agg["all_same_rate"] == pytest.approx(5 / 10)                                    # 모두 같은 답: m00(셋 true)과 m03, m05, m07, m09(셋 false)


def test_model_with_low_trap_filter_is_dropped_and_two_left_need_both():
    items = agg_items()
    leaky = lambda it: True if it["id"] in ("t00", "t01") else (False if it["trap"] else True)       # 함정 8/10 = 0.8
    ok = traps_false(lambda it: it["id"] != "m03")
    agg = Z.aggregate(items, PER_RUN, answers_for(items, {"anthropic": ok, "openai": ok, "google": leaky}))
    assert agg["models"]["google"]["trap_filter"] == 0.8 and agg["models"]["google"]["excluded_by"] == ["trap_filter"]
    assert agg["kept"] == ["anthropic", "openai"] and agg["judgment"] == "valid"
    assert [i for i, v in agg["items"].items() if not v] == ["m03"]
    half = {"anthropic": ok, "openai": traps_false(lambda it: it["id"] not in ("m03", "m04")), "google": leaky}
    agg = Z.aggregate(items, PER_RUN, answers_for(items, half))
    assert sorted(i for i, v in agg["items"].items() if not v) == ["m03", "m04"]            # 둘이 남으면 둘 다 true 여야 한다


def test_trap_filter_boundary_and_unanswered_traps():
    items = agg_items(10, 10)
    ok = traps_false(lambda it: True)
    agg = Z.aggregate(items, PER_RUN, answers_for(items, {"anthropic": ok, "openai": ok, "google": lambda it: it["id"] == "t00" if it["trap"] else True}))
    assert agg["models"]["google"]["trap_filter"] == 0.9 and not agg["models"]["google"]["excluded"]
    none_trap = lambda it: None if it["id"] == "t00" else (False if it["trap"] else True)           # 답 없음은 거르지 못한 것
    agg = Z.aggregate(items, PER_RUN, answers_for(items, {"anthropic": ok, "openai": ok, "google": none_trap}))
    assert agg["models"]["google"]["trap_filter"] == 0.9 and not agg["models"]["google"]["excluded"]
    two_none = lambda it: None if it["id"] in ("t00", "t01") else (False if it["trap"] else True)
    agg = Z.aggregate(items, PER_RUN, answers_for(items, {"anthropic": ok, "openai": ok, "google": two_none}))
    assert agg["models"]["google"]["excluded"] and agg["kept"] == ["anthropic", "openai"]


def test_model_with_many_no_answers_is_dropped():
    items = agg_items(20, 10)
    per = {"x": {"notes": 1, "marks": 20, "ids": [f"m{i:02d}" for i in range(20)]}}
    ok = traps_false(lambda it: True)
    one = traps_false(lambda it: None if it["id"] == "m00" else True)                       # 5%: 남는다
    three = traps_false(lambda it: None if it["id"] in ("m00", "m01", "m02") else True)    # 15%: 빠진다
    agg = Z.aggregate(items, per, answers_for(items, {"anthropic": ok, "openai": one, "google": three}))
    assert agg["models"]["openai"]["no_answer"] == 0.05 and not agg["models"]["openai"]["excluded"]
    assert agg["models"]["google"]["excluded_by"] == ["no_answer"] and agg["kept"] == ["anthropic", "openai"]
    assert agg["items"]["m00"] is False                                                     # 답 없음은 true 가 아니라서 둘이 남으면 중심이 아니다


def test_one_model_left_means_no_judgment():
    items = agg_items()
    ok = traps_false(lambda it: True)
    leaky = lambda it: True
    agg = Z.aggregate(items, PER_RUN, answers_for(items, {"anthropic": ok, "openai": leaky, "google": leaky}))
    assert agg["judgment"] == "invalid" and agg["kept"] == ["anthropic"]
    assert all(v is None for v in agg["items"].values())
    assert all(r["central"] is None and r["ratio"] is None for r in agg["runs"].values()) and agg["runs"]["x"]["marks"] == 6
    agg = Z.aggregate(items, PER_RUN, answers_for(items, {p: leaky for p in Z.PROVIDERS}))
    assert agg["judgment"] == "invalid" and agg["kept"] == []


def test_no_marks_gives_no_rates():
    agg = Z.aggregate(agg_items(0, 10), {"x": {"notes": 0, "marks": 0, "ids": []}}, answers_for(agg_items(0, 10), {p: traps_false(lambda it: True) for p in Z.PROVIDERS}))
    assert agg["all_same_rate"] is None and agg["runs"]["x"]["ratio"] is None and agg["judgment"] == "valid"


# ---------------------------------------------------------------- 파일 흐름

def verdict_rule(job):
    """a1 노트의 알파·감마만 중심. 구글은 알파를 중심이 아니라고 답한다 (둘이면 아직 중심)."""
    p, prompt = job[:2]
    if "/ 새 글" not in prompt:
        return {"central": False}
    if "- 키워드: 알파" in prompt:
        return {"central": p != "google"}
    return {"central": "- 키워드: 감마" in prompt}


def test_run_central_writes_files_and_run_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(Z, "TRAP_COUNT", 2)
    mini(tmp_path)
    llm = FakeLLM(verdict_rule)
    s = Z.run_central(tmp_path, "tune", ["base", "men"], "비밀지시문", llm)
    run_dir = tmp_path / "rounds" / "central-tune"
    assert all((run_dir / f"verdicts-{p}.json").exists() for p in Z.PROVIDERS) and (run_dir / "items.json").exists() and (run_dir / "summary.json").exists()
    assert s["judgment"] == "valid" and s["marks"] == 4 and s["traps"] == 2 and s["items"] == 6
    assert s["runs"]["base"] == {"notes": 1, "marks": 2, "central": 1, "ratio": 0.5}            # 감마 중심, 델타 아님
    assert s["runs"]["men"] == {"notes": 1, "marks": 2, "central": 1, "ratio": 0.5}             # 알파 중심(둘이 true), 베타 아님
    assert all(m["model"] and m["effort"] for m in s["models"].values()) and s["tokens"]["total"]["input_tokens"] == 100
    assert all(j[1].startswith("비밀지시문\n\n- 노트: ") for j in llm.jobs) and len({j[1] for j in llm.jobs}) == 6
    v = json.loads((run_dir / "verdicts-openai.json").read_text(encoding="utf-8"))
    assert len(v) == 6 and {"id", "answer", "raw", "error", "attempts"} <= set(v[0])
    on_disk = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert on_disk["runs"] == s["runs"] and sum(1 for c in on_disk["central"].values() if c) == 2
    items = json.loads((run_dir / "items.json").read_text(encoding="utf-8"))
    assert [i["id"] for i in items] == sorted(i["id"] for i in items) and sum(i["trap"] for i in items) == 2


def test_run_central_with_unfiltering_models_is_invalid(tmp_path, monkeypatch):
    monkeypatch.setattr(Z, "TRAP_COUNT", 2)
    mini(tmp_path)
    s = Z.run_central(tmp_path, "tune", ["base"], "지시문", FakeLLM(lambda job: {"central": True}))
    assert s["judgment"] == "invalid" and all(m["excluded"] for m in s["models"].values())
    assert s["runs"]["base"]["central"] is None and s["runs"]["base"]["marks"] == 2


def test_main_dry_run_makes_no_calls_and_writes_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(Z, "TRAP_COUNT", 2)
    mini(tmp_path)
    before = sorted(p.name for p in tmp_path.rglob("*"))
    monkeypatch.setattr(Z, "LLM", lambda **kw: pytest.fail("호출하면 안 된다"))
    capsys.readouterr()
    assert Z.main(["--out", str(tmp_path), "--split", "tune", "--runs", "base", "men", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "문항 6개 (표시 4개, 함정 2개)" in text and "예상 호출 18회" in text
    assert sorted(p.name for p in tmp_path.rglob("*")) == before
    with pytest.raises(SystemExit):
        Z.main(["--out", str(tmp_path), "--split", "tune", "--runs", "base", "men"])                 # --instructions 없음
    with pytest.raises(SystemExit):
        Z.main(["--out", str(tmp_path), "--split", "tune", "--runs", "base", "base", "--dry-run"])


def test_main_builds_llm_with_budget_and_out_dir(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(Z, "TRAP_COUNT", 2)
    mini(tmp_path)
    seen = {}

    def fake_llm(**kw):
        seen.update(kw)
        return FakeLLM(verdict_rule)
    monkeypatch.setattr(Z, "LLM", fake_llm)
    monkeypatch.setattr(Z.E, "load_env", lambda: {})
    instr = tmp_path / "instr.md"
    instr.write_text("지시문", encoding="utf-8")
    capsys.readouterr()
    assert Z.main(["--out", str(tmp_path), "--split", "tune", "--runs", "base", "men", "--instructions", str(instr)]) == 0
    assert seen == {"run": "central-tune", "budget": 8_000_000, "out_dir": tmp_path / "llm"}
    text = capsys.readouterr().out
    assert "base: 대상 노트 1개, 표시 2개, 중심 1개 (50.0%)" in text and "지시문" not in text
