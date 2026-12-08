"""노트 단위 묶음 요청 측정(sense_batch.py): 요청 구성(낱개와 같은 글·같은 질문), 후보 수 나누기, 캐시와 다시 부르기, 답을 후보에 나누기,
낱개와의 차이 계산, 팔 다시 계산과 통과 기준, 출력 파일에 문장이 새지 않는지. 지어낸 후보와 가짜 Decisions 클라이언트만 쓴다 (외부 호출 없음)."""

import json
import re
from types import SimpleNamespace

import pytest

from app.services.llm import LLMError
from experiments.reminder import prepare as P
from experiments.reminder import sense as S
from experiments.reminder import sense_batch as B
from test_reminder_sense import NOTES, SECRET, Ans, FakeClient, mark, marks_of, write_run


class BatchClient(FakeClient):
    """질문 수만큼 답한다. table 은 {키워드: (sense, explains)} 이고 질문 문구에서 키워드를 읽는다 (없으면 default)."""

    def __init__(self, table=None, default=(0.8, 0.6), script=None, usage=None):
        super().__init__(script=script, usage=usage)
        self.table, self.default = table or {}, default

    def _create(self, model, input, questions):
        self.calls.append({"model": model, "input": input, "questions": questions})
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            if step is not None:
                return step
        answers = []
        for q in questions:
            k = re.search(r'keyword "(.*?)"', q["instructions"]).group(1)
            sense, explains = self.table.get(k, self.default)
            answers.append(Ans(sense if q["instructions"].startswith("In the study-note excerpt above, decide whether the keyword") else explains))
        r = SimpleNamespace(answers=answers)
        if self.usage is not None:
            r.usage = SimpleNamespace(**{k: v * len(questions) // 2 for k, v in self.usage.items()})
        return r


def run_batch(tmp_path, client, marks=None, sleep=lambda s: None, model="m-test"):
    return B.run_decide(tmp_path, "r", marks or marks_of({"n/1.md": ["스택", "큐", "힙"]}), NOTES, client, model, workers=1, sleep=sleep)


# ---------------------------------------------------------------- 요청 구성

def test_input_is_the_single_request_texts_joined_in_candidate_order_and_questions_are_the_single_ones():
    marks = marks_of({"n/1.md": ["스택", "큐"]})
    (req,) = B.requests_of(marks, NOTES, "m")
    rows = S.ordered_candidates(marks)[0][1]
    singles = [S.input_text(m, NOTES["n/1.md"]) for _, m in rows]
    assert req["text"] == singles[0] + "\n\n" + singles[1] and req["note"] == "n/1.md" and req["id"] == "n/1.md"
    assert req["ids"] == [i for i, _ in rows]
    assert req["questions"] == S.questions_for("스택") + S.questions_for("큐") and len(req["questions"]) == 4
    assert [q["instructions"] for q in req["questions"][:2]] == [q["instructions"] for q in S.questions_for("스택")]     # 문구가 글자 그대로 같다


def test_one_candidate_request_has_the_same_text_and_questions_as_the_single_request_but_its_own_cache_key():
    marks = marks_of({"n/1.md": ["스택"]})
    (req,) = B.requests_of(marks, NOTES, "m")
    (cid, m), = S.ordered_candidates(marks)[0][1]
    single = S.requests_of(marks, NOTES, "m")[cid]
    assert (req["text"], req["questions"]) == (single["text"], single["questions"]) and req["key"] != single["key"]


def test_one_request_per_note_and_large_notes_are_split_at_the_question_limit():
    assert B.MAX_QUESTIONS == 400 and B.MAX_PAIRS == 200
    big = marks_of({"n/1.md": [f"k{i}" for i in range(450)], "n/2.md": ["힙"]})
    reqs = B.requests_of(big, NOTES, "m")
    assert [r["id"] for r in reqs] == ["n/1.md#0", "n/1.md#1", "n/1.md#2", "n/2.md"]
    assert [len(r["ids"]) for r in reqs] == [200, 200, 50, 1] and [len(r["questions"]) for r in reqs] == [400, 400, 100, 2]
    assert all(len(r["questions"]) <= B.MAX_QUESTIONS for r in reqs)
    assert len({r["key"] for r in reqs}) == 4 and sum(len(r["ids"]) for r in reqs) == 451


# ---------------------------------------------------------------- 요청, 캐시, 다시 부르기

def test_one_request_per_note_and_answers_are_split_back_to_candidates(tmp_path):
    marks = marks_of({"n/1.md": ["스택", "큐", "힙"], "n/2.md": ["트리"]})
    client = BatchClient({"스택": (0.9, 0.1), "큐": (0.2, 0.7), "힙": (0.5, 0.5), "트리": (0.4, 0.6)}, usage={"input_tokens": 100, "output_tokens": 0})
    res = run_batch(tmp_path, client, marks)
    assert len(client.calls) == 2 and [len(c["questions"]) for c in client.calls] == [6, 2] and all(c["model"] == "m-test" for c in client.calls)
    ids = {m["key"]: i for _, rows in S.ordered_candidates(marks) for i, m in rows}
    got = {k: (res["items"][i]["sense"], res["items"][i]["explains"]) for k, i in ids.items()}
    assert got == {"스택": (0.9, 0.1), "큐": (0.2, 0.7), "힙": (0.5, 0.5), "트리": (0.4, 0.6)}
    assert res["batch"] is True and res["model"] == "m-test" and res["prompt_version"] == "reminder-sense-1"
    assert res["items"][ids["스택"]]["request"] == "n/1.md" and res["items"][ids["트리"]]["request"] == "n/2.md"
    s = res["stats"]
    assert (s["requests"], s["candidates"], s["no_answer"], s["cached"]) == (2, 4, 0, 0)
    assert s["pairs_per_request"]["max"] == 3 and s["questions_max"] == 6 and s["tokens"]["input_total"] == 300 + 100 and s["tokens"]["input_max"] == 300
    assert json.loads((tmp_path / "rounds" / "r" / "sense-decisions-batch.json").read_text(encoding="utf-8"))["items"].keys() == res["items"].keys()


def test_cache_is_reused_and_shares_the_directory_but_not_the_entries_of_single_requests(tmp_path):
    marks = marks_of({"n/1.md": ["스택"]})
    S.run_decide(tmp_path, "r", marks, NOTES, BatchClient(), "m-test", workers=1)            # 낱개 요청이 캐시에 먼저 있다
    first = BatchClient()
    res = run_batch(tmp_path, first, marks)
    assert len(first.calls) == 1 and res["stats"]["cached"] == 0                           # 낱개 캐시는 묶음의 것이 아니다
    again = BatchClient(default=(0.1, 0.1))
    res = run_batch(tmp_path, again, marks)
    assert again.calls == [] and res["stats"]["cached"] == 1 and next(iter(res["items"].values()))["sense"] == 0.8
    other = BatchClient()
    run_batch(tmp_path, other, marks, model="m-other")
    assert len(other.calls) == 1
    files = list((tmp_path / "sense" / "cache").glob("*.json"))
    assert len(files) == 3 and all(re.fullmatch(r"[0-9a-f]{64}", f.stem) for f in files)
    (single,) = S.requests_of(marks, NOTES, "m-test").values()
    assert [f for f in files if S.read_cache(f) is not None] == [S.cache_path(tmp_path, single["key"])]   # 낱개 항목만 낱개 읽기로 읽힌다 (glob 순서는 파일 시스템마다 다르다)
    assert B.read_batch_cache(S.cache_path(tmp_path, B.requests_of(marks, NOTES, "m-test")[0]["key"]), 2) is None   # 후보 수가 다르면 쓰지 않는다


def test_retries_up_to_three_then_succeeds_and_counts_attempts(tmp_path):
    waits = []
    client = BatchClient(script=[LLMError("rate_limit"), LLMError("timeout"), LLMError("provider")])
    res = run_batch(tmp_path, client, marks_of({"n/1.md": ["스택", "큐"]}), sleep=waits.append)
    assert len(client.calls) == 4 and waits == list(S.BACKOFF_S)
    assert res["requests"]["n/1.md"]["attempts"] == 4 and res["stats"]["retried"] == 1 and res["stats"]["no_answer"] == 0


def test_gives_up_marks_every_candidate_of_the_request_no_answer_and_does_not_cache(tmp_path):
    client = BatchClient(script=[LLMError("timeout")] * 10)
    res = run_batch(tmp_path, client, marks_of({"n/1.md": ["스택", "큐"]}))
    assert len(client.calls) == 4
    assert all(v["sense"] is None and v["explains"] is None for v in res["items"].values()) and len(res["items"]) == 2
    s = res["stats"]
    assert (s["no_answer"], s["candidates_no_answer"], s["latency_median"]) == (1, 2, None) and res["requests"]["n/1.md"]["error"] == "timeout"
    assert not (tmp_path / "sense" / "cache").exists() or list((tmp_path / "sense" / "cache").iterdir()) == []


def test_wrong_number_of_answers_is_an_invalid_output_and_is_not_retried(tmp_path):
    client = BatchClient(script=[SimpleNamespace(answers=[Ans(0.5)] * 3)])                    # 질문 넷에 답 셋
    res = run_batch(tmp_path, client, marks_of({"n/1.md": ["스택", "큐"]}))
    assert len(client.calls) == 1 and res["requests"]["n/1.md"]["error"] == "invalid_output" and res["stats"]["no_answer"] == 1


def test_a_refusal_counts_as_zero_for_that_question_only(tmp_path):
    answers = [Ans(0.9), Ans(0.8), Ans(refusal=True), Ans(0.7)]
    res = run_batch(tmp_path, BatchClient(script=[SimpleNamespace(answers=answers)]), marks_of({"n/1.md": ["스택", "큐"]}))
    assert sorted((v["sense"], v["explains"]) for v in res["items"].values()) == [(0.0, 0.7), (0.9, 0.8)]


def test_auth_error_stops_the_run_but_keeps_what_was_cached(tmp_path):
    run_batch(tmp_path, BatchClient(), marks_of({"n/1.md": ["스택"]}))
    client = BatchClient(script=[LLMError("auth")])
    with pytest.raises(SystemExit):
        run_batch(tmp_path, client, marks_of({"n/1.md": ["스택"], "n/2.md": ["힙"]}))
    assert len(client.calls) == 1


def test_requests_run_concurrently_up_to_the_worker_limit(tmp_path):
    import threading
    state = {"now": 0, "peak": 0}
    lock, gate = threading.Lock(), threading.Barrier(3, timeout=5)

    class Slow(BatchClient):
        def _create(self, model, input, questions):
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            try:
                gate.wait()
            except threading.BrokenBarrierError:
                pass
            with lock:
                state["now"] -= 1
            return super()._create(model, input, questions)

    marks = marks_of({f"n/{i}.md": ["스택"] for i in range(3)})
    notes = {f"n/{i}.md": {**NOTES["n/1.md"], "id": f"n/{i}.md", "title": f"노트 {i}"} for i in range(3)}      # 입력 글이 달라야 캐시 파일이 겹치지 않는다
    B.run_decide(tmp_path, "r", marks, notes, Slow(), "m", workers=3)
    assert state["peak"] == 3


def test_stats_count_candidates_sizes_latency_and_tokens():
    requests = {"a": {"pairs": 1, "questions": 2, "answered": True, "seconds": 0.2, "cached": False, "attempts": 1, "error": None, "tokens": {"input": 100, "output": 0}},
                "b": {"pairs": 5, "questions": 10, "answered": True, "seconds": 0.6, "cached": True, "attempts": 0, "error": None, "tokens": {"input": 300, "output": 0}},
                "c": {"pairs": 2, "questions": 4, "answered": False, "seconds": None, "cached": False, "attempts": 4, "error": "timeout"}}
    items = {str(i): {"sense": 0.5 if i < 6 else None, "explains": 0.5} for i in range(8)}
    s = B.stats_of(requests, items)
    assert (s["requests"], s["cached"], s["no_answer"], s["retried"], s["candidates"], s["candidates_no_answer"]) == (3, 1, 1, 1, 8, 2)
    assert s["pairs_per_request"] == {"min": 1, "median": 2, "mean": pytest.approx(2.667, abs=1e-3), "max": 5} and s["questions_max"] == 10
    assert (s["latency_median"], s["latency_max"]) == (0.4, 0.6) and s["tokens"]["input_total"] == 400 and s["tokens"]["input_max"] == 300


# ---------------------------------------------------------------- 낱개와의 차이

def rows(*triples):
    """(낱개 sense, 낱개 explains, 묶음 sense, 묶음 explains, 요청 id) -> (single, batch)"""
    single = {f"i{n}": {"sense": a, "explains": b} for n, (a, b, _, _, _) in enumerate(triples)}
    batch = {f"i{n}": {"sense": c, "explains": d, "request": r} for n, (_, _, c, d, r) in enumerate(triples)}
    return single, batch


def test_diff_distribution_crossings_and_pair_flips():
    single, batch = rows((0.9, 0.9, 0.9, 0.9, "x"),          # 같다
                         (0.35, 0.8, 0.25, 0.8, "x"),        # sense 가 0.3 을 아래로 넘는다 -> 탈락으로 바뀐다
                         (0.2, 0.8, 0.31, 0.8, "y"),         # 위로 넘는다 -> 통과로 바뀐다
                         (0.1, 0.2, 0.05, 0.28, "y"),        # 문턱을 넘지 않는다
                         (0.3, 0.3, 0.3, 0.3, "z"))          # 문턱과 같은 값은 통과다
    d = B.diff_report(single, batch, {"x": 2, "y": 2, "z": 1})
    c = d["compared"]
    assert c["candidates"] == 5 and c["crossing_sense"] == 2 and c["crossing_explains"] == 0
    assert (c["pair_flips"], c["pair_flip_to_pass"], c["pair_flip_to_fail"]) == (2, 1, 1) and (c["single_pass"], c["batch_pass"]) == (3, 3)
    assert c["sense"]["max"] == pytest.approx(0.11) and c["sense"]["median"] == pytest.approx(0.05) and c["explains"]["max"] == pytest.approx(0.08)
    assert c["both"]["n"] == 10 and c["both"]["over_0.1"] == 1 and c["both"]["over_0.05"] == 3
    assert d["same_request_as_single"]["candidates"] == 1 and d["grouped_requests"]["candidates"] == 4 and d["no_answer_either"] == 0


def test_candidates_without_an_answer_on_either_side_are_counted_and_left_out():
    single = {"a": {"sense": 0.5, "explains": 0.5}, "b": {"sense": None, "explains": None}, "c": {"sense": 0.5, "explains": None}}
    batch = {"a": {"sense": 0.5, "explains": 0.5, "request": "x"}, "b": {"sense": 0.5, "explains": 0.5, "request": "x"},
             "c": {"sense": 0.5, "explains": 0.5, "request": "x"}, "d": {"sense": None, "explains": None, "request": "x"}}
    d = B.diff_report(single, batch, {"x": 4})
    assert d["compared"]["candidates"] == 1 and d["no_answer_either"] == 3


def test_gate_needs_precision_at_least_rule6_and_larger_quantity():
    base = {"passed": 99, "labeled": 139, "notes_with_marks": 53}
    assert B.gate(base, {"passed": 132, "labeled": 171, "notes_with_marks": 66}) == {"precision_ok": True, "quantity_ok": True, "pass": True}
    assert B.gate(base, {"passed": 99, "labeled": 139, "notes_with_marks": 53})["pass"] is False             # 양이 같으면 통과하지 못한다
    assert B.gate(base, {"passed": 99, "labeled": 139, "notes_with_marks": 54})["pass"] is True              # 정밀도가 같고 양이 크다
    assert B.gate(base, {"passed": 120, "labeled": 171, "notes_with_marks": 70}) == {"precision_ok": False, "quantity_ok": True, "pass": False}
    assert B.gate(base, {"passed": 0, "labeled": 0, "notes_with_marks": 0})["pass"] is None


# ---------------------------------------------------------------- 파일 흐름

def compare_setup(tmp_path, monkeypatch, per_note, passed, single_table, batch_table, rule6_keys):
    marks, cands = write_run(tmp_path, per_note, passed)
    run_dir = tmp_path / "rounds" / "r"
    id_of = {m["key"]: i for _, i, m in cands}
    P.write_json(run_dir / "sense-decisions.json", {"model": "m-test", "prompt_version": S.PROMPT_VERSION, "stats": {"requests": len(cands)},
                                                    "items": {id_of[k]: {"sense": a, "explains": b, "seconds": 0.3, "cached": False} for k, (a, b) in single_table.items()}})
    requests = {n: {"note": n, "pairs": len(ks), "questions": 2 * len(ks), "answered": True, "seconds": 0.5, "cached": False, "attempts": 1, "error": None,
                    "tokens": {"input": 100 * len(ks), "output": 0}} for n, ks in per_note.items()}
    items = {id_of[k]: {"sense": a, "explains": b, "seconds": 0.5, "cached": False, "request": n} for n, ks in per_note.items() for k in ks for a, b in [batch_table[k]]}
    P.write_json(run_dir / "sense-decisions-batch.json", {"model": "m-test", "prompt_version": S.PROMPT_VERSION, "batch": True, "requests": requests,
                                                          "stats": B.stats_of(requests, items), "items": items})
    monkeypatch.setattr(S, "baseline_ids", lambda out, m, path: ({id_of[k] for k in rule6_keys}, 5))
    return run_dir, id_of


def test_compare_end_to_end_applies_the_same_thresholds_and_writes_numbers_only(tmp_path, monkeypatch, capsys):
    per_note = {"n/1.md": ["가", "나", "다", "라"], "n/2.md": ["마"]}
    single = {"가": (0.9, 0.9), "나": (0.9, 0.9), "다": (0.1, 0.9), "라": (0.9, 0.1), "마": (0.9, 0.9)}
    batch = {"가": (0.85, 0.9), "나": (0.2, 0.9), "다": (0.1, 0.9), "라": (0.9, 0.1), "마": (0.9, 0.9)}          # 나만 문턱 아래로 내려갔다
    run_dir, _ = compare_setup(tmp_path, monkeypatch, per_note, {"가", "나", "마"}, single, batch, ["가", "다"])
    assert B.main(["compare", "--out", str(tmp_path), "--run", "r"]) == 0
    rep = json.loads((run_dir / "sense-batch-eval.json").read_text(encoding="utf-8"))
    a = rep["arms"]
    assert rep["arm"] == "dec2(0.3,0.3)" and a["single"]["arm"] == a["batch"]["arm"] == "dec2(0.3,0.3)" and a["rule6"]["arm"] == "rule6"
    assert (a["single"]["shown"], a["single"]["passed"], a["single"]["notes_with_marks"]) == (3, 3, 2)           # 가·나·마
    assert (a["batch"]["shown"], a["batch"]["passed"], a["batch"]["notes_with_marks"]) == (2, 2, 2)             # 가·마
    assert (a["rule6"]["shown"], a["rule6"]["passed"]) == (2, 1) and a["batch"]["quantity"] == 2 / 4
    assert a["gate_batch"] == {"precision_ok": True, "quantity_ok": True, "pass": True}
    assert rep["diff"]["compared"]["crossing_sense"] == 1 and rep["diff"]["compared"]["pair_flips"] == 1 and rep["diff"]["compared"]["pair_flip_to_fail"] == 1
    text = (run_dir / "sense-batch-eval.json").read_text(encoding="utf-8")
    assert SECRET not in text and SECRET not in capsys.readouterr().out
    assert not (run_dir / "sense-eval.json").exists()


def test_compare_refuses_mismatched_model_or_missing_file(tmp_path, monkeypatch):
    per_note = {"n/1.md": ["가"]}
    run_dir, _ = compare_setup(tmp_path, monkeypatch, per_note, {"가"}, {"가": (0.9, 0.9)}, {"가": (0.9, 0.9)}, ["가"])
    b = P.read_json(run_dir / "sense-decisions-batch.json")
    P.write_json(run_dir / "sense-decisions-batch.json", {**b, "model": "m-other"})
    with pytest.raises(SystemExit):
        B.main(["compare", "--out", str(tmp_path), "--run", "r"])
    (run_dir / "sense-decisions-batch.json").unlink()
    with pytest.raises(SystemExit):
        B.main(["compare", "--out", str(tmp_path), "--run", "r"])


def test_compare_all_arms_reports_the_selected_arm_of_each(tmp_path, monkeypatch):
    per_note = {"n/1.md": ["가", "나"]}
    run_dir, _ = compare_setup(tmp_path, monkeypatch, per_note, {"가"}, {"가": (0.9, 0.9), "나": (0.1, 0.1)}, {"가": (0.9, 0.9), "나": (0.1, 0.1)}, ["가", "나"])
    assert B.main(["compare", "--out", str(tmp_path), "--run", "r", "--all-arms"]) == 0
    rep = json.loads((run_dir / "sense-batch-eval.json").read_text(encoding="utf-8"))
    assert rep["batch_all_arms"]["selected"] == rep["single_all_arms"]["selected"] is not None and len(rep["batch_all_arms"]["table"]) > 10


def test_decide_dry_run_counts_one_request_per_note(tmp_path, monkeypatch, capsys):
    marks = marks_of({"n/1.md": ["스택", "큐"], "n/2.md": ["힙"]})
    P.write_json(tmp_path / "rounds" / "r" / "marks.json", marks)
    monkeypatch.setattr(S.P, "load_notes", lambda out: list(NOTES.values()))
    monkeypatch.setenv(S.MODEL_ENV, "m-test")
    assert B.main(["decide", "--out", str(tmp_path), "--run", "r", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "요청 2개" in out and "후보 3개" in out and "질문 최대 4개" in out and "새로 부를 것 2개" in out
    assert not (tmp_path / "rounds" / "r" / "sense-decisions-batch.json").exists()


def test_batch_files_have_numbers_and_ids_only(tmp_path):
    run_batch(tmp_path, BatchClient(usage={"input_tokens": 6, "output_tokens": 0}), marks_of({"n/1.md": ["스택", "큐"]}))
    text = (tmp_path / "rounds" / "r" / "sense-decisions-batch.json").read_text(encoding="utf-8")
    assert SECRET not in text and "스택" not in text
    assert not any(SECRET in p.read_text(encoding="utf-8") for p in (tmp_path / "sense" / "cache").glob("*.json"))
