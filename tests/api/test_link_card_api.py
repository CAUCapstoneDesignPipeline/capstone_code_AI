"""연결형 카드 만들기(POST /link-cards/cards, generateLinkCard, profile link-card-llm-1)가 계약(docs api/ai-openapi.yaml, api/examples/link-cards/)대로 답하는가.

계약은 tests/contracts/ai-link-card.json 사본과 tests/contracts/link-cards/ 의 예시 파일로 본다. 생성 LLM 은 complete_web 을 흉내 내는 가짜이고,
확인 LLM 은 실제 AnthropicLLM 어댑터에 가짜 SDK client 를 넣는다 (토큰 수를 세는 길까지 지나게). 돈이 드는 API 는 부르지 않는다.
"""

import copy
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api.v1 import link_cards
from app.core.config import API_PREFIX, Settings
from app.main import create_app
from app.services.links import check as check_service
from app.services.links import generate as generate_service
from app.services.llm import LLMConfig, LLMError
from app.services.llm.anthropic_llm import WEB_SEARCH_BASIC, AnthropicLLM, WebResult
from contract_util import conforms as _conforms, load, ref

SPEC = load("ai-link-card.json")
PATH = "/link-cards/cards"
OP = SPEC["paths"][PATH]["post"]
SCHEMAS = SPEC["components"]["schemas"]
EXAMPLES = Path(__file__).parents[1] / "contracts" / "link-cards"
TOKEN = "t"
GEN_MODEL, CHECK_MODEL = "claude-opus-5-5", "claude-sonnet-5-5"


def conforms(schema, value, where="$"):
    return _conforms(schema, value, where, SPEC)


def example(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))


REQUEST = example("card-request")
RFC = "https://www.rfc-editor.org/rfc/rfc9110"
KEYS = "https://example.com/idempotency-keys"
TITLES = {RFC: "RFC 9110: HTTP Semantics", KEYS: "Idempotent requests"}
READY = example("card-response-ready")


@pytest.fixture(autouse=True)
def no_real_models(monkeypatch):
    """비워 둔 역할을 시작할 때 환경 변수로 만들지 않게 한다 (개발자 컴퓨터의 키로 실제 API 를 부르지 않게)."""
    for k in list(os.environ):
        if k.startswith(("AI_LINK_", "AI_LLM_")) or k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
            monkeypatch.delenv(k)


# ======================================================================== 가짜 LLM

class FakeWeb:
    """생성 LLM. complete_web 의 결과를 정해 둔 값으로 낸다."""
    provider = "anthropic"

    def __init__(self, data=None, sources=(RFC, KEYS), usage=(4000, 1000), searches=1, error=None, model=GEN_MODEL):
        self.data, self.sources, self.searches, self.error, self.model = data, sources, searches, error, model
        self.usage = {"input_tokens": usage[0], "output_tokens": usage[1]} if usage else {}
        self.calls = []

    def complete_web(self, system, user, schema, name, max_searches=3, tool=None, on_event=None, submit=None, resume=True, timeout=None):
        self.calls.append({"system": system, "user": json.loads(user), "max_searches": max_searches, "tool": tool, "submit": submit,
                           "resume": resume, "timeout": timeout})
        if self.error:
            raise self.error
        return WebResult(self.data, "anthropic", self.model, [{"url": u, "title": TITLES.get(u, "")} for u in self.sources], self.searches, self.usage)


class FakeMessages:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kw):
        self.owner.requests.append(kw)
        if self.owner.error:
            raise self.owner.error
        return SimpleNamespace(stop_reason="end_turn", model=self.owner.model, content=[SimpleNamespace(type="text", text=json.dumps(self.owner.verdict))],
                               usage=SimpleNamespace(input_tokens=self.owner.tokens[0], output_tokens=self.owner.tokens[1]))


class FakeClient:
    """확인 LLM 의 SDK client (messages.create 만)."""

    def __init__(self, verdict=None, tokens=(1200, 300), error=None, model=CHECK_MODEL):
        self.verdict, self.tokens, self.error, self.model = verdict, tokens, error, model
        self.requests = []
        self.messages = FakeMessages(self)


def checker(client: FakeClient, model=CHECK_MODEL):
    return AnthropicLLM(LLMConfig("anthropic", model, effort="low"), client=client)


def generated(external=((RFC, "HTTP 명세는 PUT·DELETE를 멱등 메서드로 정하고, 멱등한 요청은 응답을 받기 전에 연결이 끊겨도 자동으로 다시 보내도 된다고 설명한다."),
                        (KEYS, "결제 API는 멱등 키를 받아 같은 키로 다시 온 요청을 한 번만 처리한다.")),
              conclusion=READY["conclusion"], status="ok", reason=""):
    return {"status": status, "newKeyword": READY["newKeyword"], "conclusion": conclusion, "fromA": READY["fromA"], "fromB": READY["fromB"],
            "external": [{"url": u, "quote": q} for u, q in external], "reason": reason}


def verdict(support=("yes", "partly"), reach="derived", reason="", **flags):
    v = {"onTopic": True, "bothUsed": True, "newInfo": True, "selfContained": True, "correct": True, "noteError": False, **flags}
    return {**v, "reach": reach, "sources": [{"id": f"S{i}", "support": s} for i, s in enumerate(support, 1)], "reason": reason}


def make(gen=None, chk=None, on=True, **settings):
    return create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), link_cards_llm=on, **settings),
                      link_generate_llm=gen, link_check_llm=chk)


def post(c, payload=None, **headers):
    payload = copy.deepcopy(REQUEST) if payload is None else payload
    raw = json.dumps(payload, ensure_ascii=False).encode()
    h = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4()),
         "X-Attempt-Id": str(uuid.uuid4()), "Idempotency-Key": payload["context"]["stageExecutionId"],
         "X-Input-SHA256": hashlib.sha256(raw).hexdigest()}
    h.update(headers)
    return c.post(API_PREFIX + PATH, content=raw, headers=h)


def card(gen, client, **settings):
    with TestClient(make(gen, checker(client) if client is not None else None, **settings)) as c:
        return post(c)


def same_as_example(got: dict, want: dict):
    """계약 스키마에 맞고, 예시와 같은 칸·같은 값이다. 예시가 가짜 값인 것(실제 모델 id·modelRevision·걸린 시간·검색 시각)만 따로 본다."""
    conforms(OP["responses"]["200"]["content"]["application/json"]["schema"], got)
    assert set(got) == set(want) and set(got["meta"]) == set(want["meta"])
    skip = {"meta", "sources", "check"}
    assert {k: v for k, v in got.items() if k not in skip} == {k: v for k, v in want.items() if k not in skip}
    keep = ("profileVersion", "provider", "model", "promptVersion", "schemaVersion", "preprocessingVersion")
    assert {k: got["meta"][k] for k in keep} == {k: want["meta"][k] for k in keep}
    assert got["meta"]["modelRevision"] == f"{GEN_MODEL}@{link_cards.LINK_CARD.revision}"
    assert [{k: v for k, v in s.items() if k != "retrievedAt"} for s in got["sources"]] == \
           [{k: v for k, v in s.items() if k != "retrievedAt"} for s in want["sources"]]
    if want["check"] is None:
        assert got["check"] is None
    else:
        assert {k: v for k, v in got["check"].items() if k != "modelRevision"} == {k: v for k, v in want["check"].items() if k != "modelRevision"}
        assert got["check"]["modelRevision"] == f"{CHECK_MODEL}@{link_cards.code_revision('links/check.py')}"


# ======================================================================== 계약의 경로·예시

def test_operation_id_path_and_headers_match_the_contract():
    paths = make(FakeWeb(), checker(FakeClient())).openapi()["paths"]
    assert paths[API_PREFIX + PATH]["post"]["operationId"] == OP["operationId"] == "generateLinkCard"
    assert {ref(p["$ref"], SPEC)["name"] for p in OP["parameters"]} == {"X-Request-Id", "X-Attempt-Id", "Idempotency-Key", "X-Input-SHA256", "traceparent"}
    assert "link-card-llm-1" in OP["description"] and "AI_LINK_CARDS_LLM" in OP["description"]


def test_the_contracts_examples_conform_to_their_schemas():
    manifest = example("manifest")
    for row in manifest["examples"]:
        if row["operationId"] != "generateLinkCard" or row["schema"] == "AiError":
            continue
        conforms(SCHEMAS[row["schema"]], example(row["file"][:-5]), row["file"])


def test_ready_matches_the_ready_example():
    gen, client = FakeWeb(generated()), FakeClient(verdict())
    r = card(gen, client)
    assert r.status_code == 200, r.text
    same_as_example(r.json(), READY)
    assert r.json()["usage"] == {"searches": 1, "inputTokens": 5200, "outputTokens": 1300}       # 생성 4000/1000 + 확인 1200/300


def test_warnings_match_the_warnings_example():
    want = example("card-response-warnings")
    gen = FakeWeb(generated(), usage=(4000, 1000))
    client = FakeClient(verdict(("yes", "no"), reach="hop", reason=want["reason"], correct=False, noteError=True), tokens=(1400, 350))
    r = card(gen, client)
    assert r.status_code == 200, r.text
    same_as_example(r.json(), want)


def test_no_sources_is_held_without_asking_the_checker_like_the_example():
    want = example("card-response-held-no-sources")
    gen = FakeWeb(generated(external=(("https://made-up.example.org/a", "지어낸 출처"), ("https://made-up.example.org/b", "지어낸 출처"))),
                  sources=("https://other.example.net/page",), usage=(4900, 1100))
    client = FakeClient(verdict())
    r = card(gen, client)
    assert r.status_code == 200, r.text
    same_as_example(r.json(), want)
    assert client.requests == []                                    # 코드 검사에서 막힌 카드는 확인 모델을 부르지 않는다


def test_held_by_the_check_matches_the_example():
    want = example("card-response-held-check")
    gen = FakeWeb(generated(external=((RFC, "HTTP 명세는 멱등 메서드를 정한다."),)), usage=(4000, 1000))
    client = FakeClient(verdict(("no",), reach="hop", reason=want["reason"], onTopic=False), tokens=(1300, 250))
    r = card(gen, client)
    assert r.status_code == 200, r.text
    same_as_example(r.json(), want)


def test_known_matches_the_example():
    want = example("card-response-known")
    gen = FakeWeb(generated(conclusion=want["conclusion"]), usage=(4800, 700))
    client = FakeClient(verdict())
    r = card(gen, client)
    assert r.status_code == 200, r.text
    same_as_example(r.json(), want)
    assert client.requests == []


def test_fingerprints_follow_the_contract_and_do_not_depend_on_the_order():
    swapped = copy.deepcopy(REQUEST)
    swapped["a"], swapped["b"] = swapped["b"], swapped["a"]
    a, b = (SimpleNamespace(**REQUEST[k]) for k in ("a", "b"))
    assert link_cards.fingerprints(a, b) == link_cards.fingerprints(b, a) == (READY["fingerprint"], READY["basisHash"])
    upper = [SimpleNamespace(**{**REQUEST[k], "sentenceId": REQUEST[k]["sentenceId"].upper()}) for k in ("a", "b")]
    assert link_cards.fingerprints(*upper) == link_cards.fingerprints(*upper[::-1]) == (READY["fingerprint"], READY["basisHash"])


def test_upper_case_sentence_ids_give_the_contracts_fingerprints():
    payload = copy.deepcopy(REQUEST)
    for k in ("a", "b"):
        payload[k]["sentenceId"] = payload[k]["sentenceId"].upper()
    with TestClient(make(FakeWeb(generated()), checker(FakeClient(verdict())))) as c:
        d = post(c, payload).json()
    assert (d["fingerprint"], d["basisHash"]) == (READY["fingerprint"], READY["basisHash"])


# ======================================================================== 오류

def error_like(r, name: str, status: int):
    want = example(name)["error"]
    assert r.status_code == status, r.text
    got = r.json()["error"]
    assert {k: got[k] for k in ("code", "message", "retryable")} == {k: want[k] for k in ("code", "message", "retryable")}


def test_feature_off_is_503_service_unavailable_before_any_other_check():
    gen = FakeWeb(generated())
    with TestClient(make(gen, checker(FakeClient(verdict())), on=False)) as c:
        r = post(c, {"not": "a request"} | {"context": REQUEST["context"]})
    error_like(r, "error-feature-off", 503)
    assert gen.calls == []


@pytest.mark.parametrize("how", ["switch", "provider"])
def test_web_search_unavailable_is_503_and_not_retryable(how):
    gen = FakeWeb(generated())
    if how == "provider":
        gen.provider = "openai"
    client = FakeClient(verdict())
    r = card(gen, client, link_web_search=(how != "switch"))
    error_like(r, "error-web-search-unavailable", 503)
    assert "Retry-After" not in r.headers and gen.calls == [] and client.requests == []


def test_a_check_model_equal_to_the_generator_is_422_before_any_call():
    gen, client = FakeWeb(generated()), FakeClient(verdict(), model=GEN_MODEL)
    with TestClient(make(gen, checker(client, model=GEN_MODEL))) as c:
        r = post(c)
    assert r.status_code == 422 and r.json()["error"]["code"] == "UNSUPPORTED_PROFILE"
    assert gen.calls == [] and client.requests == []


def test_the_actual_check_model_equal_to_the_generator_is_422():
    gen, client = FakeWeb(generated()), FakeClient(verdict(), model=GEN_MODEL)       # 설정은 달랐지만 제공자가 같은 모델로 답했다
    r = card(gen, client)
    assert r.status_code == 422 and r.json()["error"]["code"] == "UNSUPPORTED_PROFILE"


def test_two_sentences_of_the_same_note_are_400():
    payload = copy.deepcopy(REQUEST)
    payload["b"]["noteId"] = payload["a"]["noteId"]
    gen = FakeWeb(generated())
    with TestClient(make(gen, checker(FakeClient(verdict())))) as c:
        r = post(c, payload)
    assert r.status_code == 400 and r.json()["error"]["code"] == "VALIDATION_FAILED" and gen.calls == []


def test_no_llm_configured_is_503():
    with TestClient(make(None, None)) as c:
        r = post(c)
    assert r.status_code == 503 and r.json()["error"]["code"] == "SERVICE_UNAVAILABLE"


@pytest.mark.parametrize("kind", ["refusal", "invalid_output"])
def test_a_generation_without_an_answer_is_502_invalid_model_output(kind):
    client = FakeClient(verdict())
    r = card(FakeWeb(error=LLMError(kind)), client)
    assert r.status_code == 502 and r.json()["error"]["code"] == "INVALID_MODEL_OUTPUT"
    assert client.requests == []


def test_a_failed_check_is_held_check_unavailable_not_an_error():
    r = card(FakeWeb(generated()), FakeClient(error=LLMError("provider", "500")))
    assert r.status_code == 200, r.text
    d = r.json()
    conforms(OP["responses"]["200"]["content"]["application/json"]["schema"], d)
    assert (d["status"], d["reasons"], d["check"], d["reach"], d["sources"], d["warnings"]) == ("held", ["check_unavailable"], None, None, [], [])
    assert "usage" not in d                                         # 확인의 토큰을 셀 수 없다


# ======================================================================== 상한·저장하지 않음

def test_one_generation_with_one_search_and_one_check_per_request():
    gen, client = FakeWeb(generated()), FakeClient(verdict())
    assert card(gen, client).status_code == 200
    assert len(gen.calls) == 1 and len(client.requests) == 1
    call = gen.calls[0]
    assert call["max_searches"] == generate_service.MAX_SEARCHES == 1 and call["tool"] == WEB_SEARCH_BASIC
    assert call["system"] == generate_service.SYSTEM and call["submit"] == generate_service.SUBMIT
    assert call["resume"] is False and 1 <= call["timeout"] <= 115                 # pause_turn 을 이어 보내지 않고, 마감까지 남은 시간을 넘긴다
    assert call["user"] == {"A": {"keyword": "재전송", "note": "재시도 정책", "text": REQUEST["a"]["text"]},
                            "B": {"keyword": "멱등성", "note": "HTTP 메서드", "text": REQUEST["b"]["text"]}}
    assert client.requests[0]["model"] == CHECK_MODEL and client.requests[0]["output_config"]["effort"] == "low"


def test_calls_over_the_limit_are_refused():
    calls = link_cards.Calls(threading.BoundedSemaphore(2), time.monotonic() + 5)
    assert calls("generate", lambda left: left) <= 5
    with pytest.raises(RuntimeError):
        calls("generate", lambda left: 1)


def test_no_free_slot_before_the_deadline_is_a_timeout():
    slots = threading.BoundedSemaphore(1)
    slots.acquire()
    calls = link_cards.Calls(slots, time.monotonic() + 0.05)
    with pytest.raises(LLMError) as e:
        calls("generate", lambda left: 1)
    assert e.value.kind == "timeout" and calls.used["generate"] == 1


def test_the_process_wide_slots_come_from_the_setting():
    app = make(FakeWeb(), checker(FakeClient()), link_cards_llm_max_concurrency=2)
    link_cards.prepare_state(app)
    slots = app.state.link_card_slots
    assert slots.acquire(blocking=False) and slots.acquire(blocking=False) and not slots.acquire(blocking=False)


def test_unsafe_or_unsummarised_sources_are_dropped():
    gen = FakeWeb(generated(external=(("http://localhost/x", "내부 주소"), (KEYS, ""), (RFC, "HTTP 명세는 멱등 메서드를 정한다."))),
                  sources=("http://localhost/x", KEYS, RFC))
    r = card(gen, FakeClient(verdict(("yes",))))
    d = r.json()
    assert d["status"] == "ready" and [s["sourceUrl"] for s in d["sources"]] == [RFC] and d["droppedSources"] == 2


def test_nothing_is_written_to_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert card(FakeWeb(generated()), FakeClient(verdict())).status_code == 200
    assert list(tmp_path.iterdir()) == []


def test_settings_from_env(monkeypatch):
    for k in ("AI_LINK_CARDS_LLM", "AI_LINK_WEB_SEARCH", "AI_LINK_CARDS_LLM_MAX_CONCURRENCY"):
        monkeypatch.delenv(k, raising=False)
    s = Settings.from_env()
    assert (s.link_cards_llm, s.link_web_search, s.link_cards_llm_max_concurrency) == (False, True, 4)
    monkeypatch.setenv("AI_LINK_CARDS_LLM", "1")
    monkeypatch.setenv("AI_LINK_WEB_SEARCH", "0")
    monkeypatch.setenv("AI_LINK_CARDS_LLM_MAX_CONCURRENCY", "0")
    s = Settings.from_env()
    assert (s.link_cards_llm, s.link_web_search, s.link_cards_llm_max_concurrency) == (True, False, 1)


def test_role_models_come_from_their_own_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("AI_LINK_") or k in ("AI_LLM_PROVIDER", "AI_LLM_MODEL"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    app = make(None, None)
    link_cards.prepare_state(app)
    assert (app.state.link_generate.model, app.state.link_generate.effort) == (GEN_MODEL, "medium")
    assert (app.state.link_check.model, app.state.link_check.effort) == (CHECK_MODEL, "low")
    monkeypatch.setenv("AI_LINK_CHECK_LLM_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("AI_LINK_GENERATE_LLM_EFFORT", "high")
    app = make(None, None)
    link_cards.prepare_state(app)
    assert (app.state.link_generate.effort, app.state.link_check.model) == ("high", "claude-haiku-5-5")


def test_the_contract_copy_is_the_docs_yaml_for_this_operation():
    """사본(tests/contracts/ai-link-card.json)이 docs 저장소의 yaml 과 같다. yaml 이나 docs 가 없으면 건너뛴다. 다르면 extract_link_card_contract.py 로 다시 뽑는다."""
    yaml = pytest.importorskip("yaml")
    import sys
    root = Path(__file__).resolve().parents[2]
    found = [Path(c) for c in (os.environ.get("AI_CONTRACT_YAML"), root.parent / "docs/api/ai-openapi.yaml", root.parent / "capstone_docs/api/ai-openapi.yaml")
             if c and Path(c).exists()]
    if not found:
        pytest.skip("계약 파일(api/ai-openapi.yaml)이 없다")
    spec = yaml.safe_load(found[0].read_text(encoding="utf-8"))
    if PATH not in spec.get("paths", {}):
        pytest.skip(f"계약 파일에 {PATH} 가 없다")
    sys.path.insert(0, str(Path(__file__).parents[1] / "contracts"))
    from extract_link_card_contract import extract
    assert extract(spec) == SPEC
    assert check_service.PROMPT_VERSION == READY["check"]["promptVersion"] and generate_service.PROMPT_VERSION == READY["meta"]["promptVersion"]


# ======================================================================== 인용 검사 (계약: 이어진 공백 차이만 허용)

def ready_with(**over):
    return card(FakeWeb({**generated(), **over}), FakeClient(verdict())).json()


@pytest.mark.parametrize("field,quote", [
    ("fromA", "**클라이언트는 응답** 시간이"),                 # 마크다운 기호를 끼워 넣은 글은 원문에 없다
    ("fromB", "`멱등한` 연산은"),
    ("fromA", "서버는 응답을 재전송한다"),                     # 원문에 없는 글
    ("fromA", "는"), ("fromB", "같 다"),                       # 공백을 빼면 4글자 미만
])
def test_quotes_must_be_in_the_text_except_for_whitespace(field, quote):
    d = ready_with(**{field: quote})
    code = "quote_a_mismatch" if field == "fromA" else "quote_b_mismatch"
    assert d["status"] == "held" and code in d["reasons"] and d["sources"] == [] and d["check"] is None


def test_a_quote_differing_only_in_whitespace_passes():
    d = ready_with(fromA="응답  시간이\n초과되면")
    assert d["status"] == "ready" and d["fromA"] == "응답  시간이\n초과되면"


def test_the_dev_check_still_ignores_markdown_marks():
    res = WebResult({**generated(), "fromA": "**클라이언트는** 응답"}, "anthropic", GEN_MODEL, [{"url": RFC, "title": ""}], 1, {})
    assert generate_service.code_check(res, REQUEST["a"]["text"], REQUEST["b"]["text"])["status"] == "candidate"
    assert generate_service.code_check(res, REQUEST["a"]["text"], REQUEST["b"]["text"], strict=True)["codes"] == ["quote_a_mismatch"]


# ======================================================================== pause_turn · 검색 상한 (가짜 SDK)

class FakeStream:
    def __init__(self, final, events):
        self.final, self.events = final, events

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(self.events)

    def get_final_message(self):
        return self.final


class PausingMessages:
    """처음 pauses 번은 검색 한 번과 함께 pause_turn 으로, 그 뒤에는 제출 도구로 답한다."""

    def __init__(self, owner):
        self.owner = owner

    def stream(self, **kw):
        o = self.owner
        o.requests.append(kw)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0)
        search = [SimpleNamespace(type="server_tool_use", name="web_search"),
                  SimpleNamespace(type="web_search_tool_result", content=[SimpleNamespace(url=u, title=TITLES[u]) for u in (RFC, KEYS)])]
        if len(o.requests) <= o.pauses:
            return FakeStream(SimpleNamespace(stop_reason="pause_turn", model=GEN_MODEL, content=search, usage=usage), [])
        body = json.dumps(generated(), ensure_ascii=False)
        events = [SimpleNamespace(type="content_block_start", index=0, content_block=SimpleNamespace(type="tool_use", name=generate_service.SUBMIT)),
                  SimpleNamespace(type="content_block_delta", index=0, delta=SimpleNamespace(type="input_json_delta", partial_json=body)),
                  SimpleNamespace(type="content_block_stop", index=0)]
        content = (search if o.searches_in_answer else []) + [SimpleNamespace(type="tool_use", name=generate_service.SUBMIT)]
        return FakeStream(SimpleNamespace(stop_reason="tool_use", model=GEN_MODEL, usage=usage, content=content), events)


class PausingClient:
    def __init__(self, pauses=0, searches_in_answer=True):
        self.pauses, self.searches_in_answer, self.requests = pauses, searches_in_answer, []
        self.messages = PausingMessages(self)


def real_generator(client):
    return AnthropicLLM(LLMConfig("anthropic", GEN_MODEL, effort="medium"), client=client)


def test_the_real_adapter_path_makes_one_model_request_with_one_search_and_the_deadline():
    client = PausingClient(pauses=0)
    d = card(real_generator(client), FakeClient(verdict())).json()
    assert d["status"] == "ready" and d["usage"]["searches"] == 1
    assert len(client.requests) == 1 and client.requests[0]["tools"][0]["max_uses"] == 1 and 1 <= client.requests[0]["timeout"] <= 115


def test_pause_turn_is_not_resumed_and_is_502():
    client, chk = PausingClient(pauses=4), FakeClient(verdict())
    r = card(real_generator(client), chk)
    assert r.status_code == 502 and r.json()["error"]["code"] == "INVALID_MODEL_OUTPUT"
    assert len(client.requests) == 1 and chk.requests == []


def test_other_features_still_resume_pause_turn():
    client = PausingClient(pauses=2)
    res = real_generator(client).complete_web("s", "u", {"type": "object"}, "n", 1, WEB_SEARCH_BASIC, submit=generate_service.SUBMIT)
    assert len(client.requests) == 3 and res.searches == 3


def test_more_searches_than_allowed_are_not_a_card():
    gen, chk = FakeWeb(generated(), searches=2), FakeClient(verdict())
    r = card(gen, chk)
    assert r.status_code == 502 and r.json()["error"]["code"] == "INVALID_MODEL_OUTPUT" and chk.requests == []


# ======================================================================== 준비 · readiness

def test_readiness_lists_the_profile_only_when_it_can_answer():
    from app.api.v1.health import ready_profiles
    cases = [({}, True), ({"on": False}, False), ({"link_web_search": False}, False)]
    for settings, listed in cases:
        with TestClient(make(FakeWeb(), checker(FakeClient()), **settings)) as c:
            assert ("link-card-llm-1" in ready_profiles(c.app.state)) is listed, settings
    other = FakeWeb()
    other.provider = "openai"
    with TestClient(make(other, checker(FakeClient()))) as c:
        assert "link-card-llm-1" not in ready_profiles(c.app.state)
    with TestClient(make(FakeWeb(), None)) as c:
        assert "link-card-llm-1" not in ready_profiles(c.app.state)


def test_a_non_anthropic_generator_without_its_key_is_still_web_search_unavailable(monkeypatch):
    for k in list(os.environ):
        if k.startswith("AI_LINK_") or k in ("AI_LLM_PROVIDER", "AI_LLM_MODEL", "OPENAI_API_KEY"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("AI_LINK_GENERATE_LLM_PROVIDER", "openai")
    monkeypatch.setenv("AI_LINK_GENERATE_LLM_MODEL", "gpt-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    with TestClient(make(None, None)) as c:
        assert c.app.state.link_generate is None and c.app.state.link_generate_provider == "openai"
        r = post(c)
    error_like(r, "error-web-search-unavailable", 503)


def test_the_deploy_tool_reads_this_profile_offline():
    """배포 도구(capstone_deploy deploy/gcp/ai_attestation.py)와 같은 방식(소스를 ast 로 읽고 파일 hash)으로 profile 과 modelRevision 이 나온다.
    도구가 없으면 건너뛴다."""
    import importlib.util
    import sys
    root = Path(__file__).resolve().parents[2]
    found = [Path(c) for c in (os.environ.get("AI_DEPLOY_TOOL"), root.parent / "capstone_deploy/deploy/gcp/ai_attestation.py",
                               root.parents[1] / "capstone_deploy/deploy/gcp/ai_attestation.py") if c and Path(c).exists()]
    if not found:
        pytest.skip("배포 도구(ai_attestation.py)가 없다")
    sys.path.insert(0, str(found[0].parent))
    spec = importlib.util.spec_from_file_location("ai_attestation", found[0])
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    source = tool.Source(lambda path: (root / path).read_bytes())
    reasoning, _, _ = source.profiles()
    p = reasoning["link-card-llm-1"]
    assert (p["operation"], p["model"], p["prompt"]) == ("link-card", "llm", generate_service.PROMPT_VERSION)
    assert source.code_revision(p["files"]) == link_cards.LINK_CARD.revision
    d = card(FakeWeb(generated()), FakeClient(verdict())).json()
    stamp = tool.stamp("link-card-llm-1", "anthropic", GEN_MODEL, f"{GEN_MODEL}@{source.code_revision(p['files'])}", p["prompt"], "markdown-source-map-1")
    assert {k: d["meta"][k] for k in stamp} == stamp
