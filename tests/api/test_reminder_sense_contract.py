"""알림 다른 뜻 판정의 실제 응답이 내부 계약(docs 저장소 api/ai-openapi.yaml 의 /reminder/sense-decisions, 설명은 api/ai-api.md "decideReminderSenses")과 같은가.

계약은 tests/contracts/ai-reminder-sense.json 사본으로 본다 (PyYAML 도 docs 저장소도 없는 CI 에서도 돈다). 사본이 docs 의 yaml 과 같은지는 yaml 과 docs 가 있을 때만 본다.
계약의 예시 요청이 받아들여지고, 예시 응답과 같은 값을 내는지(모델이 같은 확률을 냈다면), 오류 응답이 계약의 오류 형식·상태·코드를 따르는지,
제공자에게 가는 입력 글이 계약이 적은 세 줄 블록 그대로인지, 계약이 적은 시간이 코드의 시간과 맞는지 본다.
동작 자체(순서, 거절은 0, 로그, 스위치 따위)는 test_reminder_sense_api.py 가 본다.
"""

import asyncio
import copy
import hashlib
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.core.config import MAX_BODY_BYTES, REMINDER_SENSE_TIMEOUT_S, Settings
from app.main import create_app
from app.services.reminder import sense
from contract_util import conforms as _conforms, load, ref as _ref
from fake_decisions import FakeSense

SPEC = load("ai-reminder-sense.json")
PATH = "/reminder/sense-decisions"
OP = SPEC["paths"][PATH]["post"]
SCHEMAS = SPEC["components"]["schemas"]
TOKEN = "t"


def conforms(schema, value, where="$"):
    return _conforms(schema, value, where, SPEC)


def ref(r):
    return _ref(r, SPEC)


def example(kind="requestBody"):
    if kind == "requestBody":
        return copy.deepcopy(OP["requestBody"]["content"]["application/json"]["examples"]["normal"]["value"])
    return copy.deepcopy(OP["responses"]["200"]["content"]["application/json"]["examples"]["normal"]["value"])


def response_schema():
    return OP["responses"]["200"]["content"]["application/json"]["schema"]


def make(client=None, on=True, **settings):
    judge = sense.SenseJudge(client, "gpt-6-luna") if client is not None else None
    return create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), reminder_sense_llm=on, **settings), reminder_sense=judge)


def post(c, payload=None, **headers):
    payload = example() if payload is None else payload
    raw = json.dumps(payload, ensure_ascii=False).encode()
    ctx = payload.get("context", {}) if isinstance(payload, dict) else {}
    h = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4()),
         "X-Attempt-Id": ctx.get("attemptId", str(uuid.uuid4())), "Idempotency-Key": ctx.get("callId", str(uuid.uuid4())),
         "X-Input-SHA256": hashlib.sha256(raw).hexdigest()}
    for k, v in headers.items():
        if v is None:
            h.pop(k, None)
        else:
            h[k] = v
    return c.post("/internal/v1" + PATH, content=raw, headers=h)


def want_table():
    """계약의 예시 응답이 쌍마다 낸 확률을 키워드로 찾게 한 표 (예시 요청의 pairId 순서와 같다)."""
    req, res = example(), example("response")
    return {p["keyword"]: (d["sense"], d["explains"]) for p, d in zip(req["pairs"], res["decisions"])}


# ======================================================================== 경로·헤더·시간

def test_operation_id_path_headers_and_times_match_the_contract():
    paths = make(FakeSense()).openapi()["paths"]
    assert paths["/internal/v1" + PATH]["post"]["operationId"] == OP["operationId"] == "decideReminderSenses"
    assert {ref(p["$ref"])["name"] for p in OP["parameters"]} == {"X-Request-Id", "X-Attempt-Id", "Idempotency-Key", "X-Input-SHA256", "traceparent"}
    assert [ref(p["$ref"])["required"] for p in OP["parameters"] if ref(p["$ref"])["name"] == "traceparent"] == [False]
    assert OP["x-call-timeout-seconds"] == 35 and REMINDER_SENSE_TIMEOUT_S == 30 < OP["x-call-timeout-seconds"]    # 이 경로만 30초, BE 는 35초에서 끊는다
    assert "30초" in OP["description"] and "35초" in OP["description"]
    assert MAX_BODY_BYTES == 2 * 1024 * 1024 and "x-request-body-max-bytes" not in OP                               # 이 경로는 다른 경로와 같은 2 MiB


def test_the_contract_names_the_switch_and_the_503_when_it_is_off():
    assert "AI_REMINDER_SENSE_LLM" in OP["description"] and "503" in OP["description"] and "SERVICE_UNAVAILABLE" in OP["description"]
    with TestClient(make(FakeSense(), on=False)) as c:
        r = post(c)
    assert r.status_code == 503 and r.json()["error"]["code"] == "SERVICE_UNAVAILABLE"


# ======================================================================== 예시

def test_the_contracts_own_examples_conform_to_their_schemas():
    conforms(OP["requestBody"]["content"]["application/json"]["schema"], example())
    for name, ex in OP["responses"]["200"]["content"]["application/json"]["examples"].items():
        conforms(response_schema(), ex["value"], name)


def test_the_example_request_is_accepted_and_the_answer_has_the_example_responses_shape_and_values():
    want = example("response")
    client = FakeSense(want_table(), usage=SimpleNamespace(input_tokens=want["usage"]["inputTokens"], output_tokens=want["usage"]["outputTokens"]))
    with TestClient(make(client)) as c:
        r = post(c)
    assert r.status_code == 200, r.text
    d = r.json()
    conforms(response_schema(), d)
    assert set(d) == set(want) and set(d["meta"]) == set(want["meta"])
    assert d["context"] == want["context"] == example()["context"]
    assert d["decisions"] == want["decisions"]                                  # pairId, sense, explains 가 요청의 순서 그대로, 값은 그대로 (반올림하지 않는다)
    assert d["usage"] == want["usage"]
    keep = ("profileVersion", "promptVersion", "schemaVersion", "preprocessingVersion")      # provider·model·modelRevision·durationMs 는 예시가 가짜 값이다
    assert {k: d["meta"][k] for k in keep} == {k: want["meta"][k] for k in keep}
    assert d["meta"]["provider"] == "openai"
    assert len(client.calls) == 1                                               # 쌍 둘이 Decisions 요청 하나


def test_the_answer_without_usage_still_conforms_and_has_no_usage_field():
    with TestClient(make(FakeSense(want_table(), usage=None))) as c:
        d = post(c).json()
    conforms(response_schema(), d)
    assert "usage" not in d and len(d["decisions"]) == 2


def test_the_probabilities_are_carried_as_given_with_no_rounding():
    with TestClient(make(FakeSense({"교착 상태": (0.123456789012, 1.0), "오류 검출": (0.0, 0.987654321098)}))) as c:
        d = post(c).json()
    conforms(response_schema(), d)
    assert [(x["sense"], x["explains"]) for x in d["decisions"]] == [(0.123456789012, 1.0), (0.0, 0.987654321098)]


def test_the_input_text_is_the_three_line_blocks_the_contract_describes_joined_by_a_blank_line():
    pair_doc = SCHEMAS["AiReminderSensePair"]["description"]
    for template in ('"KEYWORD: {keyword}"', '"CURRENT NOTE ({current.topicName} / {current.title}): {current.sentence}"',
                     '"EARLIER NOTE ({earlier.topicName} / {earlier.title}): {earlier.sentence}"'):
        assert template in pair_doc
    assert "빈 줄 하나(LF 둘)" in pair_doc
    req = example()
    client = FakeSense()
    with TestClient(make(client)) as c:
        assert post(c, req).status_code == 200
    _, text, questions = client.calls[0]
    blocks = [f"KEYWORD: {p['keyword']}\n"
              f"CURRENT NOTE ({p['current']['topicName']} / {p['current']['title']}): {p['current']['sentence']}\n"
              f"EARLIER NOTE ({p['earlier']['topicName']} / {p['earlier']['title']}): {p['earlier']['sentence']}" for p in req["pairs"]]
    assert text == "\n\n".join(blocks)
    assert len(questions) == 2 * len(req["pairs"])                              # 쌍마다 sense, explains 차례로
    for i, p in enumerate(req["pairs"]):
        assert p["keyword"] in questions[2 * i]["instructions"] and "SAME concept" in questions[2 * i]["instructions"]
        assert p["keyword"] in questions[2 * i + 1]["instructions"] and "EARLIER NOTE sentence itself explains" in questions[2 * i + 1]["instructions"]
    for v in req["context"].values():
        assert v not in text                                                    # 추적 id 는 제공자에게 보내지 않는다
    for p in req["pairs"]:
        assert p["pairId"] not in text and p["pairId"] not in json.dumps(questions)


def test_the_response_meta_names_the_profile_and_prompt_the_contract_documents():
    want = example("response")["meta"]
    assert (sense.PROFILE_ID, sense.PROMPT_VERSION, sense.PREPROCESSING) == (want["profileVersion"], want["promptVersion"], want["preprocessingVersion"])
    assert (sense.PROFILE_ID, sense.PROMPT_VERSION) == ("reminder-sense-decisions-1", "reminder-sense-1")


# ======================================================================== 오류

def declared_codes(status):
    """계약이 그 상태에 적은 오류 코드들 (오류 응답 정의의 예시 이름)."""
    return set(ref(OP["responses"][str(status)]["$ref"])["content"]["application/json"]["examples"])


def conforms_to_the_declared_error(status, response, code):
    """계약이 그 상태에 적은 오류 형식(alternatives 가 있으면 그 가운데 하나)과 const(코드·문구·retryable)까지 같고, 코드가 그 상태의 표에 있는가."""
    error = ref(OP["responses"][str(status)]["$ref"])
    conforms(error["content"]["application/json"]["schema"], response.json())
    assert response.json()["error"]["code"] == code and code in declared_codes(status)
    assert response.json()["error"]["requestId"] == response.headers["X-Request-Id"]
    retry = response.headers.get("Retry-After")
    if retry is not None:
        bound = error["headers"]["Retry-After"]["schema"]
        assert bound["minimum"] <= int(retry) <= bound["maximum"]


def busy_response():
    app = make(FakeSense(), max_inflight=1)
    with TestClient(app) as c:
        asyncio.run(app.state.inflight.acquire())
        return post(c)


def timeout_response(monkeypatch):
    monkeypatch.setattr("app.api.v1.reminder.REMINDER_SENSE_TIMEOUT_S", 0.2)
    with TestClient(make(FakeSense(delay=1.0))) as c:
        return post(c)


def with_model(**kw):
    with TestClient(make(FakeSense(**kw))) as c:
        return post(c)


def plain(payload=None, on=True, client=None, **headers):
    with TestClient(make(client or FakeSense(), on=on)) as c:
        return post(c, payload, **headers)


def provider_error(cls, status):
    return cls("x", response=httpx.Response(status, request=httpx.Request("POST", "http://x")), body=None)


def request_with(**change):
    req = example()
    req.update(change)
    return req


def pairs_of_size(n):
    base = example()["pairs"][0]
    return [{**base, "pairId": f"00000000-0000-4000-8000-{i:012d}", "keyword": f"키워드{i}"} for i in range(n)]


def first_pair_with(**fields):
    req = example()
    req["pairs"][0].update(fields)
    return req


def duplicate(key):
    req = example()
    req["pairs"][1][key] = req["pairs"][0][key]
    return req


ERRORS = [
    # (계약의 오류 표 줄, 상태, 코드, 응답을 만드는 함수)
    ("pairs 0", 400, "VALIDATION_FAILED", lambda mp: plain(request_with(pairs=[]))),
    ("pairs 41", 400, "VALIDATION_FAILED", lambda mp: plain(request_with(pairs=pairs_of_size(41)))),
    ("sentence over 600", 400, "VALIDATION_FAILED", lambda mp: plain(first_pair_with(current={**example()["pairs"][0]["current"], "sentence": "가" * 601}))),
    ("newline in a value", 400, "VALIDATION_FAILED", lambda mp: plain(first_pair_with(keyword="교착\n상태"))),
    ("empty value", 400, "VALIDATION_FAILED", lambda mp: plain(first_pair_with(keyword=""))),
    ("repeated pairId", 400, "VALIDATION_FAILED", lambda mp: plain(duplicate("pairId"))),
    ("repeated keyword", 400, "VALIDATION_FAILED", lambda mp: plain(duplicate("keyword"))),
    ("unknown field", 400, "VALIDATION_FAILED", lambda mp: plain(first_pair_with(noteId="00000000-0000-4000-8000-000000000999"))),
    ("missing header", 400, "VALIDATION_FAILED", lambda mp: plain(**{"X-Attempt-Id": None})),
    ("token", 401, "SERVICE_UNAUTHENTICATED", lambda mp: plain(Authorization="Bearer wrong")),
    ("attempt header", 409, "INPUT_IDENTITY_MISMATCH", lambda mp: plain(**{"X-Attempt-Id": "00000000-0000-4000-8000-0000000000ff"})),
    ("call header", 409, "INPUT_IDENTITY_MISMATCH", lambda mp: plain(**{"Idempotency-Key": "00000000-0000-4000-8000-0000000000ff"})),
    ("body hash", 409, "INPUT_IDENTITY_MISMATCH", lambda mp: plain(**{"X-Input-SHA256": "0" * 64})),
    ("body over 2 MiB", 413, "INPUT_TOO_LARGE", lambda mp: plain({**example(), "pad": "a" * (2 * 1024 * 1024)})),
    ("content type", 415, "UNSUPPORTED_MEDIA_TYPE", lambda mp: plain(**{"Content-Type": "text/plain"})),
    ("no slot", 429, "AI_BUSY", lambda mp: busy_response()),
    ("provider rate limit", 429, "AI_BUSY", lambda mp: with_model(error=provider_error(openai.RateLimitError, 429))),
    ("answers fewer than questions", 502, "INVALID_MODEL_OUTPUT", lambda mp: with_model(answers=[])),
    ("answers more than questions", 502, "INVALID_MODEL_OUTPUT", lambda mp: with_model(answers=[SimpleNamespace(type="predicate", probability=0.5)] * 5)),
    ("provider error", 502, "MODEL_PROVIDER_ERROR", lambda mp: with_model(error=provider_error(openai.InternalServerError, 500))),
    ("switch off", 503, "SERVICE_UNAVAILABLE", lambda mp: plain(on=False)),
    ("no judge (no key)", 503, "SERVICE_UNAVAILABLE", lambda mp: _no_judge()),
    ("time limit", 504, "MODEL_TIMEOUT", lambda mp: timeout_response(mp)),
    ("provider timeout", 504, "MODEL_TIMEOUT", lambda mp: with_model(error=openai.APITimeoutError(request=httpx.Request("POST", "http://x")))),
]


def _no_judge():
    with TestClient(make(None)) as c:
        return post(c)


@pytest.mark.parametrize("name, status, code, make_response", ERRORS, ids=[e[0] for e in ERRORS])
def test_error_answers_use_the_contracts_error_shape_status_and_code(name, status, code, make_response, monkeypatch):
    r = make_response(monkeypatch)
    assert r.status_code == status, (name, r.text)
    conforms_to_the_declared_error(status, r, code)


def test_every_status_this_operation_answers_with_is_declared_in_the_contract():
    declared = {int(s) for s in OP["responses"]}
    produced = {status for _, status, _, _ in ERRORS} | {200}
    assert produced <= declared and {200, 400, 401, 409, 413, 415, 429, 502, 503, 504} == produced
    assert declared - produced == {403, 422, 500}                              # 계약은 공통 오류 응답을 모두 달았다. 이 경로는 이 셋을 내지 않는다


def test_an_answer_that_did_not_come_is_an_error_of_the_whole_request_with_no_decisions():
    """계약: 쌍마다의 실패 표시는 없다. 답이 오지 않으면 200 이 아니라 요청 전체의 오류다."""
    for kw in ({"answers": []}, {"error": provider_error(openai.InternalServerError, 500)}):
        r = with_model(**kw)
        assert r.status_code >= 500 and "decisions" not in r.json() and set(r.json()) == {"error"}


# ======================================================================== 사본

def test_the_contract_copy_is_the_docs_yaml_for_this_operation():
    """사본(tests/contracts/ai-reminder-sense.json)이 docs 저장소의 yaml 과 같다. yaml 이나 docs 가 없으면 건너뛴다. 다르면 extract_reminder_sense_contract.py 로 다시 뽑는다."""
    yaml = pytest.importorskip("yaml")
    import os
    import sys
    root = Path(__file__).resolve().parents[2]
    found = [Path(c) for c in (os.environ.get("AI_CONTRACT_YAML"), root.parent / "docs/api/ai-openapi.yaml", root.parent / "capstone_docs/api/ai-openapi.yaml") if c and Path(c).exists()]
    if not found:
        pytest.skip("계약 파일(api/ai-openapi.yaml)이 없다")
    spec = yaml.safe_load(found[0].read_text(encoding="utf-8"))
    if PATH not in spec["paths"]:
        pytest.skip(f"계약 파일에 {PATH} 가 없다")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contracts"))
    from extract_reminder_sense_contract import extract
    assert extract(spec) == SPEC
