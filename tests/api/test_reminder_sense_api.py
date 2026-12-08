"""알림 후보 쌍의 다른 뜻 판정 POST /reminder/sense-decisions: 꺼져 있을 때(503, 기존 경로와 readiness 그대로), 준비(키, decisions_judge 와 따로),
켜졌을 때의 성공·실험과 같은 요청·순서·형식 오류·모델 출력 오류·제공자 오류·시간 초과·처리 자리·로그.

Decisions 는 가짜(FakeSense)로 바꾼다. 키워드·문장은 모두 지어낸 것이다.
"""

import asyncio
import hashlib
import json
import logging
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.api.v1.health import ready_profiles
from app.core.config import EXTRACT_PROFILES, Settings
from app.main import create_app
from app.services.reminder import sense as R
from experiments.reminder import sense_batch as B
from fake_decisions import FakeSense

TOKEN = "t"
PATH = "/internal/v1/reminder/sense-decisions"
PROFILE = "reminder-sense-decisions-1"
CTX = {"runId": "00000000-0000-4000-8000-000000000301", "attemptId": "00000000-0000-4000-8000-000000000302",
       "callId": "00000000-0000-4000-8000-000000000303"}
SECRET = "비밀 노트의 지어낸 문장"
CUR = {"topicName": "데이터베이스", "title": "트랜잭션과 잠금"}


def pid(i: int) -> str:
    return f"00000000-0000-4000-8000-{i:012d}"


def a_pair(i: int, keyword: str, sentence: str = "문장 하나.", earlier: str = "예전 문장 하나.", cur=CUR, old=("운영체제", "프로세스 동기화")):
    return {"pairId": pid(1000 + i), "keyword": keyword, "current": {"topicName": cur["topicName"], "title": cur["title"], "sentence": sentence},
            "earlier": {"topicName": old[0], "title": old[1], "sentence": earlier}}


PAIRS = [a_pair(0, "교착 상태", "교착 상태가 생기면 한쪽 트랜잭션을 되돌린다.", "교착 상태는 서로의 자원을 기다리며 멈춘 상태이다."),
         a_pair(1, "오류 검출", f"오류 검출 뒤에는 동기화 토큰까지 건너뛴다. {SECRET}", "오류 검출은 비트가 바뀌었는지 확인한다.", old=("컴퓨터통신", "데이터 링크 계층")),
         a_pair(2, "스택", "스택은 LIFO 다.", "스택은 나중에 넣은 것을 먼저 꺼낸다.", old=("자료구조", "선형 구조"))]


def body(pairs=None, context=None):
    return {"context": dict(context or CTX), "pairs": PAIRS if pairs is None else pairs}


def post(c, payload=None, **headers):
    raw = json.dumps(body() if payload is None else payload, ensure_ascii=False).encode()
    h = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4()),
         "X-Attempt-Id": CTX["attemptId"], "Idempotency-Key": CTX["callId"], "X-Input-SHA256": hashlib.sha256(raw).hexdigest()}
    for k, v in headers.items():
        if v is None:
            h.pop(k, None)
        else:
            h[k] = v
    return c.post(PATH, content=raw, headers=h)


def code(r):
    return r.json()["error"]["code"]


def make(client=None, on=True, model="gpt-6-luna", **settings):
    judge = R.SenseJudge(client, model) if client is not None else None
    return create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), reminder_sense_llm=on, **settings), reminder_sense=judge)


def env_settings() -> Settings:
    """환경 변수의 설정에 시험용 토큰만 넣는다 (IDF 는 없다)."""
    return replace(Settings.from_env(), service_token=TOKEN, concept_idf=Path("none.json"))


def clean_env(monkeypatch):
    for k in ("AI_REMINDER_SENSE_LLM", "OPENAI_API_KEY", "AI_DECISIONS_JUDGE", "AI_DECISIONS_MODEL"):
        monkeypatch.delenv(k, raising=False)


# ======================================================================== 꺼져 있을 때

def test_every_request_is_503_when_the_switch_is_off_even_with_a_judge_ready():
    client = FakeSense()
    with TestClient(make(client, on=False)) as c:
        r = post(c)
        assert r.status_code == 503 and code(r) == "SERVICE_UNAVAILABLE" and r.headers["Retry-After"] == "30"
        assert r.json()["error"]["retryable"] is True and r.json()["error"]["requestId"] == r.headers["X-Request-Id"]
        assert c.app.state.reminder_sense is None and not client.calls


def test_off_checks_the_service_token_and_request_id_first_and_then_reads_nothing_else():
    with TestClient(make(FakeSense(), on=False)) as c:
        assert post(c, Authorization="Bearer wrong").status_code == 401
        assert post(c, Authorization=None).status_code == 401
        assert post(c, **{"X-Request-Id": "nope"}).status_code == 400
        assert post(c, {"not": "valid"}).status_code == 503
        assert post(c, body([])).status_code == 503
        assert post(c, **{"X-Attempt-Id": None, "X-Input-SHA256": None, "Content-Type": "text/plain"}).status_code == 503


def test_the_switch_is_off_by_default_and_read_from_the_environment(monkeypatch):
    clean_env(monkeypatch)
    assert Settings.from_env().reminder_sense_llm is False and Settings(service_token=TOKEN, concept_idf=Path("none.json")).reminder_sense_llm is False
    for value, want in (("0", False), ("", False), ("true", False), ("1", True)):
        monkeypatch.setenv("AI_REMINDER_SENSE_LLM", value)
        assert Settings.from_env().reminder_sense_llm is want


def test_off_leaves_readiness_the_other_endpoints_and_the_startup_as_they_were(monkeypatch):
    from app.api.v1.pipeline import profile_ready
    from app.services.concepts import ConceptExtractor, ExtractConfig
    from app.services.reasoning import REASONING_PROFILES
    clean_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")                                 # 키가 있어도 스위치가 꺼져 있으면 아무것도 만들지 않는다
    monkeypatch.setenv("AI_DECISIONS_JUDGE", "0")
    called = []
    monkeypatch.setattr("app.services.reminder.sense.judge_from_env", lambda *a, **k: called.append(1))
    app = create_app(env_settings(),
                     extractor=ConceptExtractor(ExtractConfig()), reminder_sense=R.SenseJudge(FakeSense(), "m"))
    with TestClient(app) as c:
        r = c.get("/internal/v1/health/ready", headers={"Authorization": f"Bearer {TOKEN}", "X-Request-Id": str(uuid.uuid4())})
        assert r.status_code == 200
        listed = r.json()["profileVersions"]
        assert PROFILE not in listed and listed == sorted(listed) == ready_profiles(c.app.state)
        expected = sorted([p.id for p in EXTRACT_PROFILES.values() if profile_ready(c.app.state, p)]
                          + [p.id for p in REASONING_PROFILES.values() if p.id != PROFILE and p.ready(c.app.state)])
        assert listed == expected
    assert app.state.reminder_sense is None and not called


def test_off_the_other_paths_answer_as_before():
    with TestClient(make(FakeSense(), on=False)) as c:
        r = c.post("/internal/v1/conversions/pages", content=b"{}", headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json",
                                                                            "X-Request-Id": str(uuid.uuid4())})
        assert r.status_code == 503                                                    # 쪽 변환도 기본 꺼짐 그대로
        r = c.post("/internal/v1/merge-decisions", content=b"{}", headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json",
                                                                          "X-Request-Id": str(uuid.uuid4())})
        assert r.status_code == 400 and code(r) == "VALIDATION_FAILED"                 # 헤더 검사 그대로 (X-Attempt-Id 없음)


# ======================================================================== 준비: 키, decisions_judge 와 따로

def test_on_without_the_openai_key_the_path_is_503_and_unlisted(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("AI_REMINDER_SENSE_LLM", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-other")                              # 다른 제공자의 키로 물러나지 않는다
    with TestClient(create_app(env_settings())) as c:
        assert c.app.state.reminder_sense is None and PROFILE not in ready_profiles(c.app.state)
        r = post(c)
        assert r.status_code == 503 and code(r) == "SERVICE_UNAVAILABLE"


def test_on_with_the_key_the_path_is_ready_with_its_own_client(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("AI_REMINDER_SENSE_LLM", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_DECISIONS_JUDGE", "0")
    monkeypatch.setenv("AI_DECISIONS_MODEL", "gpt-pinned")
    with TestClient(create_app(env_settings())) as c:
        j = c.app.state.reminder_sense
        assert j.model == "gpt-pinned" and j.client.max_retries == 0 and j.client.timeout == 25.0
        assert PROFILE in ready_profiles(c.app.state)
        assert c.app.state.student_judge is None and c.app.state.pair_relations is None     # 개념 판정은 켜지지 않는다


@pytest.mark.parametrize("judge_env", [None, "0", "1"])
@pytest.mark.parametrize("sense_env", [None, "0", "1"])
def test_decisions_judge_does_not_depend_on_this_switch_and_this_switch_does_not_depend_on_it(monkeypatch, judge_env, sense_env):
    clean_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    if judge_env is not None:
        monkeypatch.setenv("AI_DECISIONS_JUDGE", judge_env)
    if sense_env is not None:
        monkeypatch.setenv("AI_REMINDER_SENSE_LLM", sense_env)
    s = Settings.from_env()
    assert s.decisions_judge is (judge_env != "0")                                    # 이 PR 전과 같다: 정하지 않으면 키가 있을 때 켜진다
    assert s.reminder_sense_llm is (sense_env == "1")


def test_both_on_use_separate_clients(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_REMINDER_SENSE_LLM", "1")
    assert Settings.from_env().decisions_judge is True
    with TestClient(create_app(env_settings())) as c:
        st = c.app.state
        assert st.reminder_sense is not None and st.student_judge is not None
        assert st.reminder_sense.client is not st.student_judge.judge.client
        assert st.student_judge.judge.client.max_retries == 1 and st.student_judge.judge.client.timeout == 30.0    # 개념 판정의 설정은 그대로


# ======================================================================== 성공

def test_a_request_is_judged_in_one_decisions_call_and_the_answer_has_the_contracts_shape():
    client = FakeSense({"교착 상태": (0.93, 0.88), "오류 검출": (0.04, 0.81), "스택": (0.123456789, 0.987654321)})
    with TestClient(make(client)) as c:
        r = post(c)
    assert r.status_code == 200, r.text
    out = r.json()
    assert set(out) == {"context", "meta", "decisions", "usage"} and out["context"] == CTX
    assert out["decisions"] == [{"pairId": PAIRS[0]["pairId"], "sense": 0.93, "explains": 0.88},
                                {"pairId": PAIRS[1]["pairId"], "sense": 0.04, "explains": 0.81},
                                {"pairId": PAIRS[2]["pairId"], "sense": 0.123456789, "explains": 0.987654321}]
    m = out["meta"]
    assert (m["profileVersion"], m["provider"], m["model"], m["promptVersion"], m["schemaVersion"], m["preprocessingVersion"]) == \
        (PROFILE, "openai", "gpt-6-luna", "reminder-sense-1", "1.0", "reminder-sense-input-1")
    assert m["modelRevision"].startswith("gpt-test-2026@") and len(m["modelRevision"]) <= 120 and 0 <= m["durationMs"] <= 120000
    assert out["usage"] == {"inputTokens": 1252, "outputTokens": 0}
    assert len(client.calls) == 1


def test_the_input_and_questions_sent_are_the_experiments_for_the_same_pairs_letter_for_letter():
    client = FakeSense()
    pairs = PAIRS + [a_pair(3, "  힙 ", "**힙**은 `완전 이진 트리`다 — {k} \"인용\" \\ 끝", "힙(Heap)은 우선순위 큐를 구현한다.", old=("자료구조", "미분류"))]
    with TestClient(make(client, model="m-x")) as c:
        assert post(c, body(pairs)).status_code == 200
    model, text, questions = client.calls[0]
    rows = [(p["pairId"], {"label": p["keyword"], "current": {"sentence": {"text": p["current"]["sentence"]}},
                           "source": {"topicName": p["earlier"]["topicName"], "title": p["earlier"]["title"], "sentence": {"text": p["earlier"]["sentence"]}}})
            for p in pairs]
    assert model == "m-x" and text == B.batch_input(rows, CUR) and questions == B.batch_questions(rows)
    assert len(questions) == 2 * len(pairs)
    for v in CTX.values():
        assert v not in text and v not in json.dumps(questions)                        # 추적 id 는 제공자에게 보내지 않는다
    for p in pairs:
        assert p["pairId"] not in text


def test_the_order_of_pairs_is_kept():
    pairs = [a_pair(i, f"키워드{i}") for i in range(7)][::-1]
    table = {f"키워드{i}": (i / 10, 1 - i / 10) for i in range(7)}
    client = FakeSense(table)
    with TestClient(make(client)) as c:
        out = post(c, body(pairs)).json()
    assert [d["pairId"] for d in out["decisions"]] == [p["pairId"] for p in pairs]
    assert [(d["sense"], d["explains"]) for d in out["decisions"]] == [table[p["keyword"]] for p in pairs]
    assert [line[len("KEYWORD: "):] for line in client.calls[0][1].split("\n") if line.startswith("KEYWORD: ")] == [p["keyword"] for p in pairs]


def test_40_pairs_are_one_request_of_80_questions():
    client = FakeSense()
    with TestClient(make(client)) as c:
        r = post(c, body([a_pair(i, f"k{i}") for i in range(40)]))
    assert r.status_code == 200 and len(r.json()["decisions"]) == 40
    assert len(client.calls) == 1 and len(client.calls[0][2]) == 80


def test_a_refused_question_is_0():
    with TestClient(make(FakeSense({"교착 상태": (0.9, 0.7)}, refuse={("교착 상태", "explains"), ("스택", "sense")}))) as c:
        d = post(c).json()["decisions"]
    assert (d[0]["sense"], d[0]["explains"]) == (0.9, 0.0) and (d[2]["sense"], d[2]["explains"]) == (0.0, 0.6)


def test_usage_is_left_out_when_the_tokens_cannot_be_counted():
    with TestClient(make(FakeSense(usage=None))) as c:
        out = post(c).json()
    assert "usage" not in out and len(out["decisions"]) == 3


def test_600_code_points_and_400_character_names_are_accepted():
    p = a_pair(0, "키" * 400, "😀" * 600, "가" * 600, cur={"topicName": "주" * 400, "title": "제" * 400}, old=("미분류", "t"))
    with TestClient(make(FakeSense())) as c:
        assert post(c, body([p])).status_code == 200


def test_a_second_call_asks_again():
    client = FakeSense()
    with TestClient(make(client)) as c:
        assert post(c).status_code == 200 and post(c).status_code == 200
    assert len(client.calls) == 2


# ======================================================================== 형식 오류 (400, 모델을 부르지 않는다)

def with_field(i, path, value):
    pairs = json.loads(json.dumps(PAIRS))
    target = pairs[i]
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] = value
    return body(pairs)


BAD = {
    "41 pairs": body([a_pair(i, f"k{i}") for i in range(41)]),
    "0 pairs": body([]),
    "sentence 601": with_field(0, ("current", "sentence"), "가" * 601),
    "earlier sentence 601 code points": with_field(0, ("earlier", "sentence"), "😀" * 601),
    "keyword 401": with_field(0, ("keyword",), "k" * 401),
    "title 401": with_field(0, ("current", "title"), "t" * 401),
    "LF in sentence": with_field(0, ("current", "sentence"), "가\n나"),
    "CR in earlier sentence": with_field(0, ("earlier", "sentence"), "가\r나"),
    "CRLF in keyword": with_field(0, ("keyword",), "교착\r\n상태"),
    "LF in topic": with_field(0, ("earlier", "topicName"), "운영\n체제"),
    "LF at the end of a title": with_field(0, ("current", "title"), "제목\n"),
    "empty keyword": with_field(0, ("keyword",), ""),
    "empty sentence": with_field(1, ("earlier", "sentence"), ""),
    "unknown pair field": with_field(0, ("noteId",), pid(9)),
    "unknown side field": with_field(0, ("current", "body"), "전문"),
    "not a uuid": with_field(0, ("pairId",), "p-1"),
    "missing earlier": {"context": CTX, "pairs": [{k: v for k, v in PAIRS[0].items() if k != "earlier"}]},
    "unknown top field": {**body(), "profileVersion": PROFILE},
    "user id in context": body(context={**CTX, "userId": pid(5)}),
}


@pytest.mark.parametrize("name", list(BAD))
def test_a_malformed_request_is_400_and_the_model_is_not_called(name):
    client = FakeSense()
    with TestClient(make(client)) as c:
        r = post(c, BAD[name])
    assert r.status_code == 400 and code(r) == "VALIDATION_FAILED", (name, r.text)
    assert not client.calls and SECRET not in r.text


def test_a_repeated_keyword_is_400_on_that_pair():
    client = FakeSense()
    pairs = PAIRS + [a_pair(7, "스택", "다른 문장.", "다른 예전 문장.", old=("자료구조", "다른 노트"))]
    with TestClient(make(client)) as c:
        r = post(c, body(pairs))
    assert r.status_code == 400 and code(r) == "VALIDATION_FAILED" and r.json()["error"]["details"] == [{"field": "pairs.3.keyword", "reason": "duplicate"}]
    assert not client.calls and "스택" not in r.text


@pytest.mark.parametrize("first, second", [("Stack", "stack"), ("스택", " 스택 "), ("call stack", "Call  Stack"), ("ß", "SS"), ("교착 상태", "교착\u3000상태")])
def test_keywords_that_are_the_same_after_folding_case_and_spaces_are_400(first, second):
    """질문이 keyword 표기로만 블록을 가리키므로 계약(완전 일치)보다 엄격하게 본다."""
    client = FakeSense()
    with TestClient(make(client)) as c:
        r = post(c, body([a_pair(0, first), a_pair(1, "큐"), a_pair(2, second)]))
    assert r.status_code == 400 and r.json()["error"]["details"] == [{"field": "pairs.2.keyword", "reason": "duplicate"}] and not client.calls


def test_a_keyword_inside_another_keyword_is_accepted():
    """한 표기가 다른 표기의 일부인 것은 막지 않는다 (한계: 질문이 어느 블록을 가리키는지 모델이 헷갈릴 수 있다)."""
    with TestClient(make(FakeSense())) as c:
        assert post(c, body([a_pair(0, "스택"), a_pair(1, "스택 프레임"), a_pair(2, "호출 스택")])).status_code == 200


CONTROLS = ["\x08", "\x0b", "\x0c", "\x00", "\x1b", "\x1f", "\x85", "\u2028", "\u2029"]
FIELDS = [("keyword",), ("current", "topicName"), ("current", "title"), ("current", "sentence"), ("earlier", "topicName"), ("earlier", "title"), ("earlier", "sentence")]


@pytest.mark.parametrize("char", CONTROLS)
@pytest.mark.parametrize("path", FIELDS)
def test_line_separators_and_control_characters_in_any_text_are_400(path, char):
    client = FakeSense()
    with TestClient(make(client)) as c:
        r = post(c, with_field(1, path, f"앞{char}뒤"))
    assert r.status_code == 400 and code(r) == "VALIDATION_FAILED" and not client.calls
    assert r.json()["error"]["details"] == [{"field": "pairs.1." + ".".join(path), "reason": "invalid"}]


@pytest.mark.parametrize("path", FIELDS)
def test_a_tab_in_any_text_is_accepted_and_sent_as_it_is(path):
    client = FakeSense()
    with TestClient(make(client)) as c:
        assert post(c, with_field(1, path, "앞\t뒤")).status_code == 200
    assert "앞\t뒤" in client.calls[0][1]


def test_a_straight_double_quote_in_a_keyword_is_400_but_curly_quotes_and_quotes_in_sentences_are_accepted():
    client = FakeSense()
    with TestClient(make(client)) as c:
        r = post(c, with_field(0, ("keyword",), '교착" 상태'))
        assert r.status_code == 400 and r.json()["error"]["details"] == [{"field": "pairs.0.keyword", "reason": "invalid"}] and not client.calls
        pairs = [a_pair(0, "“교착 상태”", '그는 "교착 상태"라고 썼다.', '"교착 상태"는 멈춘 상태이다.', cur={"topicName": '주제 "1"', "title": '제목 "a"'})]
        assert post(c, body(pairs)).status_code == 200


def test_a_repeated_pair_id_is_400_even_in_another_case():
    pairs = json.loads(json.dumps(PAIRS))
    pairs[0]["pairId"] = "0000000a-0000-4000-8000-00000000000b"
    pairs[1]["pairId"] = "0000000A-0000-4000-8000-00000000000B"
    with TestClient(make(FakeSense())) as c:
        r = post(c, body(pairs))
    assert r.status_code == 400 and {"field": "pairs.1.pairId", "reason": "duplicate"} in r.json()["error"]["details"]


def test_header_ids_must_match_the_context():
    client = FakeSense()
    with TestClient(make(client)) as c:
        r = post(c, **{"X-Attempt-Id": str(uuid.uuid4())})
        assert r.status_code == 409 and code(r) == "INPUT_IDENTITY_MISMATCH" and r.json()["error"]["details"] == [{"field": "header.X-Attempt-Id", "reason": "invalid"}]
        r = post(c, **{"Idempotency-Key": str(uuid.uuid4())})
        assert r.status_code == 409 and r.json()["error"]["details"] == [{"field": "header.Idempotency-Key", "reason": "invalid"}]
        assert post(c, **{"X-Attempt-Id": CTX["attemptId"].upper()}).status_code == 200
        assert post(c, **{"X-Input-SHA256": "0" * 64}).status_code == 409
        assert post(c, **{"X-Attempt-Id": None}).status_code == 400
        assert post(c, **{"Content-Type": "text/plain"}).status_code == 415
    assert len(client.calls) == 1


def test_a_body_over_2_mib_is_413():
    with TestClient(make(FakeSense())) as c:
        r = post(c, {**body(), "pad": "a" * (2 * 1024 * 1024)})
    assert r.status_code == 413 and code(r) == "INPUT_TOO_LARGE"


# ======================================================================== 모델·제공자 오류

def _status_error(cls, status):
    return cls("x", response=httpx.Response(status, request=httpx.Request("POST", "http://x")), body=None)


@pytest.mark.parametrize("client, status, name, retryable", [
    (FakeSense(answers=[]), 502, "INVALID_MODEL_OUTPUT", False),
    (FakeSense(answers=FakeSense.MISSING), 502, "INVALID_MODEL_OUTPUT", False),       # 응답에 answers 가 없다
    (FakeSense(answers=None), 502, "INVALID_MODEL_OUTPUT", False),
    (FakeSense(answers={"0": 0.5}), 502, "INVALID_MODEL_OUTPUT", False),             # 목록이 아니다
    (FakeSense(answers="answers"), 502, "INVALID_MODEL_OUTPUT", False),
    (FakeSense(answers=[None] * 6), 502, "INVALID_MODEL_OUTPUT", False),
    (FakeSense(answers=[SimpleNamespace(type="predicate", probability=0.5)] * 5), 502, "INVALID_MODEL_OUTPUT", False),
    (FakeSense(answers=[SimpleNamespace(type="predicate", probability=0.5)] * 7), 502, "INVALID_MODEL_OUTPUT", False),
    (FakeSense(answers=[SimpleNamespace(type="predicate", probability=1.2)] * 6), 502, "INVALID_MODEL_OUTPUT", False),
    (FakeSense(answers=[SimpleNamespace(type="predicate")] * 6), 502, "INVALID_MODEL_OUTPUT", False),
    (FakeSense(error=_status_error(openai.RateLimitError, 429)), 429, "AI_BUSY", True),
    (FakeSense(error=openai.APITimeoutError(request=httpx.Request("POST", "http://x"))), 504, "MODEL_TIMEOUT", True),
    (FakeSense(error=_status_error(openai.InternalServerError, 500)), 502, "MODEL_PROVIDER_ERROR", True),
    (FakeSense(error=openai.APIConnectionError(request=httpx.Request("POST", "http://x"))), 502, "MODEL_PROVIDER_ERROR", True),
    (FakeSense(error=_status_error(openai.BadRequestError, 400)), 502, "MODEL_PROVIDER_ERROR", True),
    (FakeSense(error=_status_error(openai.AuthenticationError, 401)), 503, "SERVICE_UNAVAILABLE", True),
])
def test_model_and_provider_errors_map_to_the_contracts_codes_and_the_model_is_called_once(client, status, name, retryable):
    with TestClient(make(client)) as c:
        r = post(c)
    assert r.status_code == status and code(r) == name and r.json()["error"]["retryable"] is retryable, r.text
    assert len(client.calls) == 1 and SECRET not in r.text and "decisions" not in r.json()


def test_the_provider_call_gets_the_time_left_until_30_seconds_after_the_request_arrived():
    client = FakeSense()
    with TestClient(make(client)) as c:
        assert post(c).status_code == 200
    t = client.timeouts[0]
    total = t.pool + t.connect + t.write + t.read
    assert 25 < total <= 30 and min(t.pool, t.connect, t.write, t.read) > 0


def test_an_unexpected_error_is_500_and_the_call_is_still_logged(caplog, plain_root_logging):
    with caplog.at_level(logging.INFO, logger="app.reminder"):
        with TestClient(make(FakeSense(error=RuntimeError(SECRET))), raise_server_exceptions=False) as c:
            r = post(c)
    assert r.status_code == 500 and code(r) == "INTERNAL" and SECRET not in r.text
    lines = [x.getMessage() for x in caplog.records if x.name == "app.reminder"]
    assert len(lines) == 1 and lines[0].endswith("result=INTERNAL") and "pairs=3" in lines[0] and SECRET not in lines[0]


def test_the_whole_request_is_cut_at_30_seconds_with_a_504(monkeypatch):
    monkeypatch.setattr("app.api.v1.reminder.REMINDER_SENSE_TIMEOUT_S", 0.3)
    with TestClient(make(FakeSense(delay=1.0))) as c:
        r = post(c)
    assert r.status_code == 504 and code(r) == "MODEL_TIMEOUT" and r.json()["error"]["retryable"] is True
    from app.core.config import REMINDER_SENSE_TIMEOUT_S, REQUEST_TIMEOUT_S
    assert REMINDER_SENSE_TIMEOUT_S == 30 and REQUEST_TIMEOUT_S == 115                # 다른 경로의 제한은 그대로


def test_a_request_is_429_when_no_slot_is_free_and_the_slot_is_given_back_after_every_outcome():
    client = FakeSense()
    app = make(client, max_inflight=1)
    with TestClient(app) as c:
        asyncio.run(app.state.inflight.acquire())
        r = post(c)
        assert r.status_code == 429 and code(r) == "AI_BUSY" and not client.calls
        app.state.inflight.release()
        assert post(c).status_code == 200
        client.error = _status_error(openai.InternalServerError, 500)
        assert post(c).status_code == 502
        client.error = None
        assert post(c).status_code == 200


# ======================================================================== 로그·openapi

@pytest.fixture
def plain_root_logging(monkeypatch):
    """다른 테스트가 운영 로깅(gcp_runtime)을 켰으면 루트 핸들러가 메시지를 고정 문구로 바꾼다. 기록 줄 자체를 봐야 하므로 그 핸들러를 걷어 둔다
    (tests/api/test_embeddings.py 의 lane_open 과 같다)."""
    from app.gcp_runtime import DiagnosticFilter
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [h for h in root.handlers if not any(isinstance(f, DiagnosticFilter) for f in h.filters)])


def test_keywords_sentences_titles_and_model_traffic_are_not_logged_but_the_trace_ids_are(caplog, plain_root_logging):
    client = FakeSense()
    with caplog.at_level(logging.DEBUG):
        with TestClient(make(client)) as c:
            assert post(c).status_code == 200
            assert post(c, body(PAIRS + [PAIRS[1] | {"pairId": pid(77)}])).status_code == 400
            assert post(c, **{"X-Attempt-Id": str(uuid.uuid4())}).status_code == 409
            client.error = _status_error(openai.InternalServerError, 500)
            assert post(c).status_code == 502
            client.error, client.answers = None, []
            assert post(c).status_code == 502
    text = "\n".join(f"{r.name} {r.getMessage()} {r.exc_text or ''}" for r in caplog.records)
    for p in PAIRS:
        for v in (p["keyword"], p["current"]["sentence"], p["earlier"]["sentence"], p["current"]["title"], p["earlier"]["title"], p["earlier"]["topicName"]):
            assert v not in text, v
    for secret in (SECRET, "KEYWORD:", "CURRENT NOTE", R.SENSE_QUESTION[:40]):
        assert secret not in text, secret
    lines = [r.getMessage() for r in caplog.records if r.name == "app.reminder"]
    assert lines[0].startswith("reminder sense ") and f"run={CTX['runId']}" in lines[0] and f"call={CTX['callId']}" in lines[0]
    assert "pairs=3" in lines[0] and "in=1252 out=0" in lines[0] and lines[0].endswith("result=ok")
    assert "result=MODEL_PROVIDER_ERROR" in text and "result=INVALID_MODEL_OUTPUT" in text


def test_the_profile_is_ready_only_with_a_judge_and_is_listed_then():
    with TestClient(make(FakeSense())) as c:
        assert PROFILE in ready_profiles(c.app.state)
    with TestClient(make(None)) as c:
        assert PROFILE not in ready_profiles(c.app.state) and post(c).status_code == 503


def test_the_openapi_document_lists_the_operation():
    paths = make(FakeSense()).openapi()["paths"]
    assert paths["/internal/v1/reminder/sense-decisions"]["post"]["operationId"] == "decideReminderSenses"
