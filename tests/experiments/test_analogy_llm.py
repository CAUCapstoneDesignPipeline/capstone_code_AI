"""실험용 LLM 호출 모듈: 가짜 제공자 함수로 캐시·원장·상한·동시성·재시도·JSON 뽑기·비밀값을 확인한다. 네트워크는 쓰지 않는다."""

import json
import threading
import time

import pytest

from experiments.analogy import llm as L
from experiments.analogy.llm import LLM, BudgetExceeded, LLMCallError, extract_json

SECRET = "sk-test-SECRETVALUE1234567890"


def fake(text='{"ok": true}', inp=10, out=5, log=None):
    def fn(prompt, model, effort, max_out, timeout):
        if log is not None:
            log.append((prompt, model, effort, max_out))
        return {"text": text, "input_tokens": inp, "output_tokens": out}
    return fn


def make(tmp_path, **kw):
    clients = kw.pop("clients", {"anthropic": fake(), "openai": fake(), "google": fake()})
    return LLM(run="t", out_dir=tmp_path, clients=clients, sleep=lambda s: None, **kw)


def test_cache_hit_skips_call_and_ledger(tmp_path):
    log = []
    llm = make(tmp_path, clients={"anthropic": fake(log=log)})
    r1 = llm.call("anthropic", "hello", tag="gen")
    r2 = llm.call("anthropic", "hello", tag="gen")
    assert not r1.cached and r2.cached
    assert len(log) == 1
    assert r2.json == {"ok": True} and r2.text == r1.text
    assert llm.usage()["calls"] == 1 and llm.total() == 15


def test_cache_off_and_key_depends_on_prompt(tmp_path):
    log = []
    llm = make(tmp_path, clients={"anthropic": fake(log=log)})
    llm.call("anthropic", "a")
    llm.call("anthropic", "a", cache=False)
    llm.call("anthropic", "b")
    assert len(log) == 3


def test_errors_are_not_cached(tmp_path):
    state = {"n": 0}

    def fn(*a):
        state["n"] += 1
        if state["n"] == 1:
            raise ValueError("bad request")
        return {"text": "ok", "input_tokens": 1, "output_tokens": 1}
    llm = make(tmp_path, clients={"anthropic": fn})
    with pytest.raises(LLMCallError):
        llm.call("anthropic", "p")
    assert llm.call("anthropic", "p").text == "ok"


def test_empty_text_is_error_and_not_cached(tmp_path):
    llm = make(tmp_path, clients={"anthropic": fake(text="  ")})
    with pytest.raises(LLMCallError):
        llm.call("anthropic", "p")
    assert not list((tmp_path / "llm-cache").glob("*.json")) if (tmp_path / "llm-cache").exists() else True


def test_ledger_rows_and_usage_filters(tmp_path):
    llm = make(tmp_path)
    llm.call("anthropic", "1", tag="gen")
    llm.call("openai", "2", tag="judge-pair")
    llm.call("google", "3", tag="judge-pair")
    rows = [json.loads(x) for x in (tmp_path / "llm-ledger.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert set(rows[0]) == {"run", "tag", "provider", "model", "input_tokens", "output_tokens", "seconds"}
    assert llm.usage(tag="judge-pair") == {"calls": 2, "input_tokens": 20, "output_tokens": 10}
    assert llm.usage(provider="anthropic")["calls"] == 1
    assert llm.usage(run="other")["calls"] == 0
    other = LLM(run="u", out_dir=tmp_path, clients={})
    assert other.total() == 45                              # 다른 인스턴스(다른 회차)도 같은 원장을 본다


def test_budget_exceeded_on_next_call(tmp_path):
    llm = make(tmp_path, budget=20)
    llm.call("anthropic", "1")           # 15
    llm.call("anthropic", "2")           # 30 -> 상한 넘음
    with pytest.raises(BudgetExceeded):
        llm.call("anthropic", "3")
    assert llm.call("anthropic", "1").cached          # 캐시는 비용이 없으니 그대로 돌려준다


def test_map_budget_exceeded_keeps_finished_in_cache(tmp_path):
    llm = make(tmp_path, budget=20, max_inflight=1)
    items = [("anthropic", f"p{i}", "gen") for i in range(5)]
    with pytest.raises(BudgetExceeded):
        llm.map(items)
    assert llm.usage()["calls"] == 2                  # 둘을 하고 합계가 넘어 멈춘다
    assert len(list((tmp_path / "llm-cache").glob("*.json"))) == 2


def test_map_order_and_error_results(tmp_path):
    def fn(prompt, *a):
        if prompt == "bad":
            raise ValueError("nope")
        return {"text": f"echo {prompt}", "input_tokens": 1, "output_tokens": 1}
    llm = make(tmp_path, clients={"anthropic": fn, "openai": fn})
    rs = llm.map([("anthropic", "x", "t"), ("openai", "bad", "t"), ("anthropic", "y", "t")])
    assert [r.text for r in rs] == ["echo x", "", "echo y"]
    assert rs[1].error and "ValueError" in rs[1].error


def test_max_inflight_is_respected(tmp_path):
    lock, state = threading.Lock(), {"now": 0, "peak": 0}

    def fn(*a):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.03)
        with lock:
            state["now"] -= 1
        return {"text": "ok", "input_tokens": 1, "output_tokens": 1}
    llm = make(tmp_path, clients={"anthropic": fn, "openai": fn, "google": fn}, max_inflight=3)
    llm.map([(p, f"q{i}", "t") for i in range(12) for p in ("anthropic", "openai", "google")])
    assert 1 < state["peak"] <= 3


class Err(Exception):
    def __init__(self, status, msg="x"):
        super().__init__(msg)
        self.status_code = status


def test_retry_then_success(tmp_path):
    state, waits = {"n": 0}, []

    def fn(*a):
        state["n"] += 1
        if state["n"] < 3:
            raise Err(429 if state["n"] == 1 else 529)
        return {"text": "ok", "input_tokens": 1, "output_tokens": 1}
    llm = LLM(run="t", out_dir=tmp_path, clients={"anthropic": fn}, sleep=waits.append)
    assert llm.call("anthropic", "p").text == "ok"
    assert state["n"] == 3 and len(waits) == 2 and waits[1] > waits[0] * 0.9


def test_retry_gives_up_after_five_retries(tmp_path):
    state = {"n": 0}

    def fn(*a):
        state["n"] += 1
        raise Err(503)
    llm = make(tmp_path, clients={"anthropic": fn})
    with pytest.raises(LLMCallError):
        llm.call("anthropic", "p")
    assert state["n"] == 6


def test_non_retryable_fails_immediately(tmp_path):
    state = {"n": 0}

    def fn(*a):
        state["n"] += 1
        raise Err(400)
    llm = make(tmp_path, clients={"anthropic": fn})
    with pytest.raises(LLMCallError):
        llm.call("anthropic", "p")
    assert state["n"] == 1


def test_timeout_and_overloaded_message_are_retried(tmp_path):
    seq = [TimeoutError("t"), RuntimeError("Overloaded"), None]

    def fn(*a):
        e = seq.pop(0)
        if e:
            raise e
        return {"text": "ok", "input_tokens": 1, "output_tokens": 1}
    assert make(tmp_path, clients={"anthropic": fn}).call("anthropic", "p").text == "ok"


def test_extract_json():
    assert extract_json('앞 글 {"a": 1} 뒤 글') == {"a": 1}
    assert extract_json('```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert extract_json('설명 ```\n[1, {"b": 2}]\n``` 끝') == [1, {"b": 2}]
    assert extract_json('{"x": "a } b"} 그리고 {"y": 1}') == {"x": "a } b"}
    assert extract_json("{깨진 JSON") is None
    assert extract_json("") is None and extract_json("그냥 글") is None


def test_no_secret_in_ledger_cache_or_error(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)

    def fn(prompt, *a):
        if prompt == "boom":
            raise Err(401, f"invalid key {SECRET} for https://api.example.com/v1?key={SECRET}")
        return {"text": "fine", "input_tokens": 1, "output_tokens": 1}
    llm = make(tmp_path, clients={"anthropic": fn})
    llm.call("anthropic", "ok")
    with pytest.raises(LLMCallError) as ei:
        llm.call("anthropic", "boom")
    r = llm.map([("anthropic", "boom", "t")])[0]
    blob = str(ei.value) + (r.error or "")
    for p in tmp_path.rglob("*"):
        if p.is_file():
            blob += p.read_text()
    assert "SECRETVALUE" not in blob and "api.example.com" not in blob
    assert "401" in str(ei.value)


def test_scrub_key_shapes():
    assert "AIzaSyABCDEFGHIJKLMNOP" not in L.scrub("key AIzaSyABCDEFGHIJKLMNOP bad")
    assert "sk-abcdef123456" not in L.scrub("Incorrect API key provided: sk-abcdef123456")


def test_max_output_tokens_passed_with_room(tmp_path):
    log = []
    llm = make(tmp_path, clients={"anthropic": fake(log=log)})
    llm.call("anthropic", "p")
    llm.call("anthropic", "q", max_output_tokens=1000)
    assert log[0][3] == L.DEFAULT_MAX_OUTPUT + L.THINKING_ROOM and log[1][3] == 1000 + L.THINKING_ROOM


def test_model_and_effort_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("EXPERIMENT_GOOGLE_MODEL", "m-x")
    monkeypatch.setenv("EXPERIMENT_LLM_EFFORT", "high")
    log = []
    make(tmp_path, clients={"google": fake(log=log)}).call("google", "p")
    assert log[0][1:3] == ("m-x", "high")
