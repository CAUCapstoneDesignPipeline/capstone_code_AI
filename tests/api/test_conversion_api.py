"""쪽 이미지 변환 POST /conversions/pages: 꺼져 있을 때(503, 기존 경로와 readiness 그대로), 켜졌을 때의 성공·이미지 한도·형식 오류·모델 출력 오류·시간 초과·NFC·상한·로그.

LLM 은 가짜(FakeImageLLM)로 바꾼다. 쪽 이미지는 모두 지어낸 것이다.
"""

import asyncio
import hashlib
import json
import logging
import re
import unicodedata
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.v1.health import ready_profiles
from app.core.config import EXTRACT_PROFILES, Settings
from app.main import create_app
from app.services.conversion.handwriting import PageConverter
from app.services.conversion.prompts import HANDWRITING_PROMPT, HANDWRITING_PROMPT_VERSION, HANDWRITING_SCHEMA
from app.services.llm import LLMError
from conversion_util import IDS, JPEG_BASELINE, PATH, PROFILE, TOKEN, FakeImageLLM, b64, body, chunk, code, make, png, post

SECRET = "비밀 강의 쪽 문장 하나"
ANSWER = {"markdown": f"# 큐\n\n{SECRET}\n\n> 필기: 기말 범위 [읽지 못함]장까지", "unreadable": [{"reason": "흐림", "hint": "오른쪽 여백 필기의 첫 줄"}]}


# ======================================================================== 꺼져 있을 때

def test_every_request_is_503_when_the_switch_is_off_even_with_a_model_ready():
    llm = FakeImageLLM(ANSWER)
    with TestClient(make(llm, on=False)) as c:                                        # 주입한 것도 스위치가 꺼져 있으면 쓰지 않는다
        r = post(c)
        assert r.status_code == 503 and code(r) == "SERVICE_UNAVAILABLE"
        e = r.json()["error"]
        assert e["retryable"] is True and e["message"] == "AI 서비스를 일시적으로 사용할 수 없습니다." and e["requestId"] == r.headers["X-Request-Id"]
        assert r.headers["Retry-After"] == "30" and not llm.calls
        assert c.app.state.conversion_handwriting is None


def test_off_checks_the_service_token_and_request_id_first_and_then_does_not_read_the_body():
    with TestClient(make(on=False)) as c:
        assert post(c, Authorization="Bearer wrong").status_code == 401
        assert post(c, Authorization=None).status_code == 401
        assert post(c, **{"X-Request-Id": "nope"}).status_code == 400
        assert post(c, {"not": "valid"}).status_code == 503                           # 꺼져 있으면 본문과 헤더를 보지 않고 503
        assert post(c, **{"X-Attempt-Id": None, "X-Input-SHA256": None}).status_code == 503
        assert post(c, **{"Content-Type": "text/plain"}).status_code == 503


def test_the_switch_is_off_by_default_and_read_from_the_environment(monkeypatch):
    monkeypatch.delenv("AI_CONVERSION_LLM", raising=False)
    assert Settings.from_env().conversion_llm is False and Settings(service_token=TOKEN, concept_idf=Path("none.json")).conversion_llm is False
    for value, want in (("0", False), ("", False), ("true", False), ("1", True)):
        monkeypatch.setenv("AI_CONVERSION_LLM", value)
        assert Settings.from_env().conversion_llm is want


def test_off_leaves_readiness_the_other_endpoints_and_the_startup_as_they_were(monkeypatch):
    from app.api.v1.pipeline import profile_ready
    from app.services.concepts import ConceptExtractor, ExtractConfig
    from app.services.reasoning import REASONING_PROFILES
    for key in ("AI_CONVERSION_HANDWRITING_LLM_PROVIDER", "AI_CONVERSION_HANDWRITING_LLM_MODEL"):
        monkeypatch.setenv(key, "x")                                                   # 설정이 있어도 스위치가 꺼져 있으면 아무것도 만들지 않는다
    called = []
    monkeypatch.setattr("app.main.converter_from_env", lambda *a, **k: called.append(1))
    app = create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json")), extractor=ConceptExtractor(ExtractConfig()), conversion_llm=FakeImageLLM())
    with TestClient(app) as c:
        r = c.get("/internal/v1/health/ready", headers={"Authorization": f"Bearer {TOKEN}", "X-Request-Id": str(uuid.uuid4())})
        assert r.status_code == 200
        listed = r.json()["profileVersions"]
        assert PROFILE not in listed and listed == sorted(listed) == ready_profiles(c.app.state)
        expected = sorted([p.id for p in EXTRACT_PROFILES.values() if profile_ready(c.app.state, p)]
                          + [p.id for p in REASONING_PROFILES.values() if p.id != PROFILE and p.ready(c.app.state)])
        assert listed == expected                                                      # 기존 profile 만으로 만든 목록과 같다
        assert c.get("/internal/v1/health/live", headers={"Authorization": f"Bearer {TOKEN}", "X-Request-Id": str(uuid.uuid4())}).json() == {"status": "alive", "schemaVersion": "1.0"}
    assert app.state.conversion_handwriting is None and not called


def test_off_keeps_the_other_paths_body_limit_at_2_mib():
    raw = json.dumps({"x": "a" * (2 * 1024 * 1024 + 10)}).encode()
    with TestClient(make(on=False)) as c:
        r = c.post("/internal/v1/extract", content=raw, headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4()),
                                                                 "X-Attempt-Id": IDS["attemptId"], "Idempotency-Key": IDS["pageCallId"],
                                                                 "X-Input-SHA256": hashlib.sha256(raw).hexdigest()})
    assert r.status_code == 413 and code(r) == "INPUT_TOO_LARGE" and r.json()["error"]["details"] == [{"field": "body", "reason": "too_large"}]


# ======================================================================== 켜졌을 때: 준비

def test_on_without_a_model_or_a_key_the_path_is_503_and_unlisted_in_readiness(monkeypatch):
    for k in ("AI_CONVERSION_HANDWRITING_LLM_PROVIDER", "AI_CONVERSION_HANDWRITING_LLM_MODEL", "AI_CONVERSION_HANDWRITING_LLM_EFFORT", "AI_LLM_PROVIDER", "AI_LLM_MODEL",
              "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AI_CONVERSION_LLM", "1")
    with TestClient(create_app(Settings.from_env())) as c:                           # 설정도 키도 없다
        assert c.app.state.conversion_handwriting is None and PROFILE not in ready_profiles(c.app.state)
        r = post(c)
        assert r.status_code == 503 and code(r) == "SERVICE_UNAVAILABLE"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")                               # 다른 역할의 설정과 기본 모델로 물러나지 않는다
    monkeypatch.setenv("AI_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("AI_LLM_MODEL", "some-model")
    with TestClient(create_app(Settings.from_env())) as c:
        assert c.app.state.conversion_handwriting is None and post(c).status_code == 503
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_PROVIDER", "anthropic")        # 제공자만 있고 모델이 없다
    with TestClient(create_app(Settings.from_env())) as c:
        assert c.app.state.conversion_handwriting is None and post(c).status_code == 503
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_MODEL", "pinned-model-1")
    monkeypatch.delenv("ANTHROPIC_API_KEY")                                          # 모델은 있고 키가 없다
    with TestClient(create_app(Settings.from_env())) as c:
        assert c.app.state.conversion_handwriting is None and post(c).status_code == 503


@pytest.mark.parametrize("provider, key", [("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY"), ("google", "GEMINI_API_KEY"), ("google", "GOOGLE_API_KEY")])
def test_on_with_a_model_and_a_key_the_path_is_ready(monkeypatch, provider, key):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "AI_CONVERSION_HANDWRITING_LLM_EFFORT", "AI_LLM_TIMEOUT_SECONDS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(key, "sk-test")
    monkeypatch.setenv("AI_CONVERSION_LLM", "1")
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_PROVIDER", provider)
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_MODEL", "pinned-model-1")
    with TestClient(create_app(Settings.from_env())) as c:
        conv = c.app.state.conversion_handwriting
        assert (conv.llm.provider, conv.llm.model, conv.llm.config.effort, conv.llm.config.timeout) == (provider, "pinned-model-1", "medium", 90.0)
        assert PROFILE in ready_profiles(c.app.state)
        assert conv.engine_revision == "handwriting:pinned-model-1:medium:handwriting-2"


def test_the_effort_and_timeout_come_from_the_environment_and_a_bad_effort_leaves_the_path_unready(monkeypatch):
    monkeypatch.setenv("AI_CONVERSION_LLM", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_PROVIDER", "openai")
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_MODEL", "pinned-model-1")
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_EFFORT", "high")
    monkeypatch.setenv("AI_LLM_TIMEOUT_SECONDS", "45")
    with TestClient(create_app(Settings.from_env())) as c:
        llm = c.app.state.conversion_handwriting.llm
        assert (llm.config.effort, llm.config.timeout) == ("high", 45.0)
        assert c.app.state.conversion_handwriting.engine_revision == "handwriting:pinned-model-1:high:handwriting-2"
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_EFFORT", "max")
    with TestClient(create_app(Settings.from_env())) as c:
        assert c.app.state.conversion_handwriting is None
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_EFFORT", "medium")
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_PROVIDER", "mistral")
    with TestClient(create_app(Settings.from_env())) as c:
        assert c.app.state.conversion_handwriting is None


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_every_effort_the_manifest_accepts_has_a_google_thinking_level(monkeypatch, effort):
    monkeypatch.setenv("AI_CONVERSION_LLM", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_PROVIDER", "google")
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_MODEL", "pinned-model-1")
    monkeypatch.setenv("AI_CONVERSION_HANDWRITING_LLM_EFFORT", effort)
    with TestClient(create_app(Settings.from_env())) as c:
        assert c.app.state.conversion_handwriting.llm.config.effort == effort


# ======================================================================== 성공

def test_a_page_is_converted_and_the_answer_has_the_contracts_shape():
    llm = FakeImageLLM(ANSWER, reported_model="fake-model-0613")
    raw = png(64, 48)
    with TestClient(make(llm)) as c:
        r = post(c, body(raw))
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d) == {"context", "route", "meta", "engineRevision", "markdown", "unreadable", "usage"}
    assert d["context"] == {**IDS, "page": 3} and d["route"] == "handwriting"
    assert d["markdown"] == ANSWER["markdown"] and d["unreadable"] == ANSWER["unreadable"]
    assert d["usage"] == {"inputTokens": 3412, "outputTokens": 3431}
    m = d["meta"]
    assert (m["profileVersion"], m["provider"], m["model"], m["promptVersion"], m["schemaVersion"], m["preprocessingVersion"]) == \
        (PROFILE, "google", "fake-model-0613", "handwriting-2", "1.0", "page-image-1")
    assert re.fullmatch(r"fake-model-0613@[0-9a-f]{12}", m["modelRevision"]) and isinstance(m["durationMs"], int) and 0 <= m["durationMs"] <= 120000
    assert d["engineRevision"] == "handwriting:fake-model:medium:handwriting-2" and re.fullmatch(r"[A-Za-z0-9._:@+-]{1,120}", d["engineRevision"])
    assert r.headers["X-Request-Id"]


def test_the_model_gets_the_instruction_the_schema_and_the_image_and_nothing_from_the_request_context():
    llm = FakeImageLLM(ANSWER)
    raw = png(64, 48)
    with TestClient(make(llm)) as c:
        assert post(c, body(raw)).status_code == 200
    call, = llm.calls
    assert call["instruction"] == HANDWRITING_PROMPT and call["schema"] == HANDWRITING_SCHEMA and call["name"] == "conversion"
    assert call["image"] == raw and call["media_type"] == "image/png"
    seen = json.dumps({k: v for k, v in call.items() if k != "image"}, ensure_ascii=False)
    assert not [value for value in IDS.values() if value in seen]                       # 추적용 id 는 모델에 가지 않는다


def test_a_jpeg_is_sent_with_its_media_type():
    llm = FakeImageLLM(ANSWER)
    with TestClient(make(llm)) as c:
        assert post(c, body(JPEG_BASELINE, "image/jpeg")).status_code == 200
    assert llm.calls[0]["media_type"] == "image/jpeg" and llm.calls[0]["image"] == JPEG_BASELINE


def test_the_page_number_is_only_echoed_back_and_never_put_in_the_instruction():
    llm = FakeImageLLM(ANSWER)
    payload = body()
    payload["context"]["page"] = 60
    with TestClient(make(llm)) as c:
        r = post(c, payload)
    assert r.status_code == 200 and r.json()["context"]["page"] == 60
    assert llm.calls[0]["instruction"] == HANDWRITING_PROMPT                             # 쪽 번호가 달라도 지시문은 같다


def test_an_empty_page_is_a_200_with_an_empty_markdown():
    with TestClient(make(FakeImageLLM({"markdown": "", "unreadable": []}))) as c:
        r = post(c)
    assert r.status_code == 200 and r.json()["markdown"] == "" and r.json()["unreadable"] == []


def test_a_page_with_only_a_figure_is_the_figure_mark():
    with TestClient(make(FakeImageLLM({"markdown": "[그림]", "unreadable": []}))) as c:
        r = post(c)
    assert r.json()["markdown"] == "[그림]"


def test_usage_is_left_out_when_the_tokens_cannot_be_counted():
    with TestClient(make(FakeImageLLM(ANSWER, usage=None))) as c:
        r = post(c)
    assert r.status_code == 200 and "usage" not in r.json() and r.json()["markdown"] == ANSWER["markdown"]


def test_a_second_call_runs_the_model_again_because_the_server_keeps_no_result():
    llm = FakeImageLLM(ANSWER)
    with TestClient(make(llm)) as c:
        assert post(c).status_code == 200 and post(c).status_code == 200
    assert len(llm.calls) == 2


# ======================================================================== NFC · 상한 · 읽지 못한 곳

def test_the_markdown_is_returned_in_nfc():
    decomposed = unicodedata.normalize("NFD", "한글 큐는 FIFO") + "\né"
    assert decomposed != unicodedata.normalize("NFC", decomposed)
    with TestClient(make(FakeImageLLM({"markdown": decomposed, "unreadable": [{"reason": unicodedata.normalize("NFD", "흐림"), "hint": unicodedata.normalize("NFD", "가")}]}))) as c:
        d = post(c).json()
    assert d["markdown"] == unicodedata.normalize("NFC", decomposed) and d["unreadable"] == [{"reason": "흐림", "hint": "가"}]


def test_the_50000_character_limit_counts_code_points_after_nfc_and_never_cuts():
    exact = "가" * 50000
    with TestClient(make(FakeImageLLM({"markdown": exact, "unreadable": []}))) as c:
        assert post(c).json()["markdown"] == exact
    with TestClient(make(FakeImageLLM({"markdown": exact + "가", "unreadable": []}))) as c:
        r = post(c)
    assert r.status_code == 502 and code(r) == "OUTPUT_LIMIT_EXCEEDED" and r.json()["error"]["retryable"] is False
    assert "가" * 20 not in r.text
    composable = unicodedata.normalize("NFD", "가" * 30000)                                # 60,000 코드 포인트지만 NFC 로는 30,000
    assert len(composable) == 60000
    with TestClient(make(FakeImageLLM({"markdown": composable, "unreadable": []}))) as c:
        assert post(c).json()["markdown"] == "가" * 30000
    with TestClient(make(FakeImageLLM({"markdown": "😀" * 50000, "unreadable": []}))) as c:    # 한 글자가 UTF-16 으로 둘이어도 코드 포인트로 센다
        assert post(c).status_code == 200
    with TestClient(make(FakeImageLLM({"markdown": "😀" * 50001, "unreadable": []}))) as c:
        assert post(c).status_code == 502


def test_reason_and_hint_are_cut_at_40_and_200_characters_and_more_than_200_items_is_an_error():
    items = [{"reason": "가" * 41, "hint": "나" * 201}, {"reason": "다" * 40, "hint": ""}, {"reason": " ", "hint": "x"}]
    with TestClient(make(FakeImageLLM({"markdown": "[읽지 못함]", "unreadable": items}))) as c:
        d = post(c).json()
    assert d["unreadable"] == [{"reason": "가" * 40, "hint": "나" * 200}, {"reason": "다" * 40, "hint": ""}, {"reason": "이유 없음", "hint": "x"}]
    ok = [{"reason": "흐림", "hint": str(i)} for i in range(200)]
    with TestClient(make(FakeImageLLM({"markdown": "", "unreadable": ok}))) as c:
        assert len(post(c).json()["unreadable"]) == 200
    with TestClient(make(FakeImageLLM({"markdown": "", "unreadable": ok + ok[:1]}))) as c:
        r = post(c)
    assert r.status_code == 502 and code(r) == "OUTPUT_LIMIT_EXCEEDED"


def test_a_count_of_unreadable_that_differs_from_the_marks_is_not_an_error():
    with TestClient(make(FakeImageLLM({"markdown": "[읽지 못함] 그리고 [읽지 못함]", "unreadable": [{"reason": "흐림", "hint": ""}]}))) as c:
        r = post(c)
    assert r.status_code == 200 and len(r.json()["unreadable"]) == 1
    with TestClient(make(FakeImageLLM({"markdown": "읽었다", "unreadable": [{"reason": "흐림", "hint": ""}, {"reason": "가려짐", "hint": ""}]}))) as c:
        assert len(post(c).json()["unreadable"]) == 2


# ======================================================================== 모델 출력 · 제공자 오류

@pytest.mark.parametrize("answer", [
    {"markdown": "글"},                                                               # unreadable 이 없다
    {"unreadable": []},                                                               # markdown 이 없다
    {"markdown": "글", "unreadable": [], "extra": 1},                                 # 스키마에 없는 칸
    {"markdown": 1, "unreadable": []},
    {"markdown": None, "unreadable": []},
    {"markdown": "글", "unreadable": "흐림"},
    {"markdown": "글", "unreadable": ["흐림"]},                                       # 실험 초기 스키마의 문자열 목록
    {"markdown": "글", "unreadable": [{"reason": "흐림"}]},
    {"markdown": "글", "unreadable": [{"reason": "흐림", "hint": 1}]},
    {"markdown": "글", "unreadable": [{"reason": "흐림", "hint": "", "x": 1}]},
    {"markdown": "글\ud800", "unreadable": []},                                       # lone surrogate
    {"markdown": "글", "unreadable": [{"reason": "\udc00", "hint": ""}]},
    ["markdown"], "글", None,
])
def test_a_model_output_that_does_not_fit_the_schema_is_502_invalid_model_output(answer):
    llm = FakeImageLLM(answer)
    with TestClient(make(llm)) as c:
        r = post(c)
    assert r.status_code == 502 and code(r) == "INVALID_MODEL_OUTPUT" and r.json()["error"]["retryable"] is False
    assert len(llm.calls) == 1                                                        # 다시 부르지 않는다


@pytest.mark.parametrize("error, status, name, retryable", [
    (LLMError("refusal"), 502, "INVALID_MODEL_OUTPUT", False), (LLMError("invalid_output"), 502, "INVALID_MODEL_OUTPUT", False),
    (LLMError("provider"), 502, "MODEL_PROVIDER_ERROR", True), (LLMError("rate_limit"), 429, "AI_BUSY", True),
    (LLMError("timeout"), 504, "MODEL_TIMEOUT", True), (LLMError("auth"), 503, "SERVICE_UNAVAILABLE", True)])
def test_provider_errors_map_to_the_contracts_codes_and_the_model_is_called_once(error, status, name, retryable):
    llm = FakeImageLLM(error)
    with TestClient(make(llm)) as c:
        r = post(c)
    assert (r.status_code, code(r), r.json()["error"]["retryable"]) == (status, name, retryable) and len(llm.calls) == 1
    assert SECRET not in r.text


def test_the_whole_request_is_cut_at_the_time_limit_with_a_504(monkeypatch):
    monkeypatch.setattr("app.api.v1.reasoning.REQUEST_TIMEOUT_S", 0.3)               # 운영은 115초
    llm = FakeImageLLM(ANSWER, delay=1.5)
    with TestClient(make(llm)) as c:
        r = post(c)
    assert r.status_code == 504 and code(r) == "MODEL_TIMEOUT" and r.json()["error"]["retryable"] is True
    from app.core.config import REQUEST_TIMEOUT_S
    assert REQUEST_TIMEOUT_S == 115


def test_a_request_is_429_when_no_slot_is_free_and_it_shares_the_slot_with_the_other_operations():
    app = create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), conversion_llm=True, max_inflight=1), conversion_llm=FakeImageLLM(ANSWER))
    with TestClient(app) as c:
        asyncio.run(app.state.inflight.acquire())
        r = post(c)
    assert r.status_code == 429 and code(r) == "AI_BUSY" and r.json()["error"]["retryable"] is True and SECRET not in r.text


def test_the_slot_is_given_back_after_every_outcome():
    app = create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), conversion_llm=True, max_inflight=1),
                     conversion_llm=FakeImageLLM(lambda call: LLMError("provider") if call["image"] is None else ANSWER))
    with TestClient(app) as c:
        for _ in range(3):
            assert post(c).status_code == 200
        app.state.conversion_handwriting.llm.reply = LLMError("provider")
        assert post(c).status_code == 502
        app.state.conversion_handwriting.llm.reply = ANSWER
        assert post(c).status_code == 200


# ======================================================================== 이미지

def test_an_image_over_the_byte_limit_is_413_and_is_not_shrunk():
    llm = FakeImageLLM(ANSWER)
    base = png(64, 64)
    big = base + b"\x00" * (4 * 1024 * 1024 + 1 - len(base))
    with TestClient(make(llm)) as c:
        r = post(c, body(big))
    assert r.status_code == 413 and code(r) == "INPUT_TOO_LARGE" and r.json()["error"]["details"] == [{"field": "image.data", "reason": "too_large"}]
    assert r.json()["error"]["message"] == "분석 입력이 허용 크기를 넘었습니다." and not llm.calls


@pytest.mark.parametrize("size", [(8193, 16), (16, 8193), (2501, 2500), (4000, 4000)])
def test_an_image_over_the_edge_or_pixel_limit_is_413(size):
    llm = FakeImageLLM(ANSWER)
    with TestClient(make(llm)) as c:
        r = post(c, body(png(*size)))
    assert r.status_code == 413 and r.json()["error"]["details"] == [{"field": "image.data", "reason": "too_large"}] and not llm.calls


def test_the_limits_themselves_are_accepted():
    llm = FakeImageLLM(ANSWER)
    with TestClient(make(llm)) as c:
        for size in ((8192, 16), (2500, 2500), (16, 16)):
            assert post(c, body(png(*size))).status_code == 200, size


def test_the_header_size_is_read_before_the_image_is_opened():
    import struct
    head = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 9000, 9000, 8, 2, 0, 0, 0)) + b"not a real image"
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        r = post(c, body(head))
    assert r.status_code == 413 and r.json()["error"]["details"] == [{"field": "image.data", "reason": "too_large"}]


def test_a_request_body_between_2_and_6_mib_is_accepted_here_and_over_6_mib_is_413_on_the_body():
    llm = FakeImageLLM(ANSWER)
    base = png(64, 64)
    four_mib = base + b"\x00" * (4 * 1024 * 1024 - len(base))
    payload = body(four_mib)
    assert 5.3 * 1024 * 1024 < len(json.dumps(payload)) < 6 * 1024 * 1024
    with TestClient(make(llm)) as c:
        assert post(c, payload).status_code == 200
        raw = json.dumps({**payload, "padding": "x" * (1024 * 1024)}).encode()           # 6 MiB 를 넘는다 (스키마를 보기 전에 본문 상한에서 거절)
        assert len(raw) > 6 * 1024 * 1024
        r = post(c, raw=raw)
    assert r.status_code == 413 and r.json()["error"]["details"] == [{"field": "body", "reason": "too_large"}]
    assert len(llm.calls) == 1


def test_a_base64_string_over_the_schema_limit_is_413_on_the_data_field():
    payload = body()
    payload["image"]["data"] = "A" * 5592412
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        r = post(c, payload)
    assert r.status_code == 413 and r.json()["error"]["details"] == [{"field": "image.data", "reason": "too_large"}]


@pytest.mark.parametrize("name, data, field", [
    ("not base64", "this is not base64!", "image.data"), ("url", "https://example.com/page.png", "image.data"), ("data url", "data:image/png;base64,AAAA", "image.data"),
    ("bad padding", "AAAAA", "image.data"), ("newline", "AAAA\nAAAA", "image.data"), ("empty", "", "image.data"),
    ("not an image", b64(b"just some text, not an image at all"), "image.data"),
])
def test_data_that_is_not_an_image_is_400_on_the_data_field(name, data, field):
    llm = FakeImageLLM(ANSWER)
    payload = body()
    payload["image"]["data"] = data
    with TestClient(make(llm)) as c:
        r = post(c, payload)
    assert r.status_code == 400 and code(r) == "VALIDATION_FAILED" and r.json()["error"]["details"][0]["field"] == field and not llm.calls, name


def test_a_media_type_that_differs_from_the_real_format_is_400_on_the_media_type_field():
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        r = post(c, body(png(), "image/jpeg"))
        r2 = post(c, body(JPEG_BASELINE, "image/png"))
    for x in (r, r2):
        assert x.status_code == 400 and x.json()["error"]["details"] == [{"field": "image.mediaType", "reason": "invalid"}]


def test_a_media_type_outside_png_and_jpeg_is_400():
    payload = body()
    payload["image"]["mediaType"] = "image/gif"
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        r = post(c, payload)
    assert r.status_code == 400 and r.json()["error"]["details"] == [{"field": "image.mediaType", "reason": "invalid"}]


def test_an_image_that_cannot_be_opened_is_400():
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        for raw, media in ((png()[:50], "image/png"), (png(idat=b"junk"), "image/png"), (png(end=False), "image/png"), (JPEG_BASELINE[:-2], "image/jpeg")):
            r = post(c, body(raw, media))
            assert r.status_code == 400 and r.json()["error"]["details"] == [{"field": "image.data", "reason": "invalid"}]


def test_an_edge_under_16_pixels_is_400():
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        r = post(c, body(png(15, 40)))
    assert r.status_code == 400 and r.json()["error"]["details"] == [{"field": "image.data", "reason": "invalid"}]


def test_an_image_error_carries_neither_the_image_nor_its_text():
    payload = body(b"\x89PNG\r\n\x1a\n" + SECRET.encode() * 3)
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        r = post(c, payload)
    assert r.status_code == 400 and SECRET not in r.text and payload["image"]["data"][:40] not in r.text


@pytest.mark.parametrize("text", ["a\x00b", "a\x07b", "a\x1bb", "a\rb", "a\x1fb", "\x08", "\x0b", "\x0c"])
def test_a_control_character_other_than_newline_and_tab_in_the_output_is_502_invalid_model_output(text):
    for answer in ({"markdown": text, "unreadable": []}, {"markdown": "글", "unreadable": [{"reason": text, "hint": ""}]},
                   {"markdown": "글", "unreadable": [{"reason": "흐림", "hint": text}]}):
        with TestClient(make(FakeImageLLM(answer))) as c:
            r = post(c)
        assert r.status_code == 502 and code(r) == "INVALID_MODEL_OUTPUT", answer


def test_newline_tab_and_ordinary_text_in_the_output_are_kept():
    answer = {"markdown": "# 제목\n\n| a\tb |\n|---|\n\x7f 가\u2028 😀", "unreadable": [{"reason": "흐림\n", "hint": "\t위"}]}
    with TestClient(make(FakeImageLLM(answer))) as c:
        d = post(c).json()
    assert d["markdown"] == answer["markdown"] and d["unreadable"] == answer["unreadable"]


# ======================================================================== 이벤트 루프 · 처리 자리

def test_the_body_checks_run_off_the_event_loop(monkeypatch):
    """본문이 수 MiB 라 해시·JSON·스키마·base64·이미지 검사가 오래 걸린다. 이벤트 루프에서 돌면 같은 worker 의 다른 요청이 멈춘다."""
    import threading
    from app.api.v1 import conversion as route
    seen = {}

    def spy(name, fn, async_=False):
        if async_:
            async def wrapper(*a, **k):
                seen[name] = threading.get_ident()
                return await fn(*a, **k)
        else:
            def wrapper(*a, **k):
                seen[name] = threading.get_ident()
                return fn(*a, **k)
        monkeypatch.setattr(route, name, wrapper)

    spy("read_raw_body", route.read_raw_body, async_=True)
    spy("decode_json_body", route.decode_json_body)
    spy("parse_model", route.parse_model)
    spy("inspect_image", route.inspect_image)
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        assert post(c).status_code == 200
    loop = seen["read_raw_body"]
    assert all(seen[n] != loop for n in ("decode_json_body", "parse_model", "inspect_image")), seen


def test_a_busy_server_answers_429_before_it_reads_the_body(monkeypatch):
    from app.api.v1 import conversion as route

    async def refuse(*a, **k):
        raise AssertionError("본문을 읽으면 안 된다")

    monkeypatch.setattr(route, "read_raw_body", refuse)
    app = create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), conversion_llm=True, max_inflight=1), conversion_llm=FakeImageLLM(ANSWER))
    with TestClient(app) as c:
        asyncio.run(app.state.inflight.acquire())
        for kw in ({}, {"X-Input-SHA256": "0" * 64}):
            r = post(c, **kw)
            assert r.status_code == 429 and code(r) == "AI_BUSY"
        assert post(c, Authorization="Bearer wrong").status_code == 401           # 인증과 스위치가 먼저다


def test_the_other_operations_still_read_their_bodies_the_same_way():
    """기존 경로가 쓰는 read_json_body 는 그대로 읽고 같은 오류를 낸다."""
    with TestClient(make(on=False)) as c:
        raw = b'{"a": 1}'
        h = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4()), "X-Attempt-Id": IDS["attemptId"],
             "Idempotency-Key": IDS["pageCallId"], "X-Input-SHA256": "0" * 64}
        r = c.post("/internal/v1/extract", content=raw, headers=h)
        assert r.status_code == 409 and r.json()["error"]["details"] == [{"field": "header.X-Input-SHA256", "reason": "invalid"}]
        r = c.post("/internal/v1/extract", content="\ud800".encode("utf-8", "surrogatepass"), headers={**h, "X-Input-SHA256": hashlib.sha256("\ud800".encode("utf-8", "surrogatepass")).hexdigest()})
        assert r.status_code == 415                                              # UTF-8 이 아닌 본문 (원래 동작 그대로)
        sur = b'{"a": "\\ud800"}'
        r = c.post("/internal/v1/extract", content=sur, headers={**h, "X-Input-SHA256": hashlib.sha256(sur).hexdigest()})
        assert r.status_code == 400 and r.json()["error"]["details"] == [{"field": "body", "reason": "surrogate_boundary"}]


# ======================================================================== 요청 형식 · 헤더

def test_an_unknown_route_or_field_or_missing_field_is_400():
    cases = [body(route="scan"), body(route="Handwriting"), {**body(), "userId": IDS["jobId"]}, {**body(), "profileVersion": PROFILE},
             {k: v for k, v in body().items() if k != "image"}, {k: v for k, v in body().items() if k != "route"},
             {**body(), "context": {**IDS}},                                                       # page 가 없다
             {**body(), "context": {**IDS, "page": 0}}, {**body(), "context": {**IDS, "page": 61}}, {**body(), "context": {**IDS, "page": "3"}},
             {**body(), "context": {**IDS, "page": 3, "noteId": IDS["jobId"]}}, {**body(), "context": {**IDS, "page": 3, "jobId": "not-a-uuid"}},
             {**body(), "image": {"mediaType": "image/png", "data": b64(png()), "name": "page.png"}}, {**body(), "image": {"data": b64(png())}}]
    llm = FakeImageLLM(ANSWER)
    with TestClient(make(llm)) as c:
        for payload in cases:
            r = post(c, payload)
            assert r.status_code == 400 and code(r) == "VALIDATION_FAILED", payload.keys()
    assert not llm.calls


def test_header_ids_must_match_the_contexts():
    llm = FakeImageLLM(ANSWER)
    with TestClient(make(llm)) as c:
        r = post(c, **{"X-Attempt-Id": str(uuid.uuid4())})
        assert r.status_code == 409 and code(r) == "INPUT_IDENTITY_MISMATCH" and r.json()["error"]["details"] == [{"field": "header.X-Attempt-Id", "reason": "invalid"}]
        r = post(c, **{"Idempotency-Key": str(uuid.uuid4())})
        assert r.status_code == 409 and r.json()["error"]["details"] == [{"field": "header.Idempotency-Key", "reason": "invalid"}]
        assert post(c, **{"X-Attempt-Id": IDS["attemptId"].upper(), "Idempotency-Key": IDS["pageCallId"].upper()}).status_code == 200      # 대소문자는 가리지 않는다
        r = post(c, **{"X-Input-SHA256": "0" * 64})
        assert r.status_code == 409 and r.json()["error"]["details"] == [{"field": "header.X-Input-SHA256", "reason": "invalid"}]
    assert len(llm.calls) == 1


def test_headers_and_content_type_are_checked_like_the_other_operations():
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        assert post(c, **{"X-Attempt-Id": None}).status_code == 400
        assert post(c, **{"X-Attempt-Id": "nope"}).status_code == 400
        assert post(c, **{"Idempotency-Key": None}).status_code == 400
        assert post(c, **{"X-Input-SHA256": None}).status_code == 400
        assert post(c, **{"X-Input-SHA256": "xyz"}).status_code == 400
        assert post(c, **{"traceparent": "bad"}).status_code == 400
        assert post(c, **{"traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01"}).status_code == 200
        assert post(c, **{"Content-Type": "text/plain"}).status_code == 415
        assert post(c, **{"Content-Type": "application/json; charset=latin-1"}).status_code == 415
        assert post(c, **{"Content-Encoding": "gzip"}).status_code == 415
        assert post(c, raw=b"{not json").status_code == 400
        assert post(c, raw=b'{"route": "handwriting", "route": "handwriting"}').status_code == 400          # 중복 key
        assert post(c, **{"Authorization": "Bearer wrong"}).status_code == 401


def test_a_service_without_a_token_is_503():
    app = create_app(Settings(service_token=None, concept_idf=Path("none.json"), conversion_llm=True), conversion_llm=FakeImageLLM(ANSWER))
    with TestClient(app) as c:
        assert post(c).status_code == 503


# ======================================================================== 로그

def test_the_image_the_text_and_the_model_traffic_are_not_logged_but_the_trace_ids_are(caplog):
    llm = FakeImageLLM(ANSWER)
    raw = png(64, 48)
    payload = body(raw)
    with caplog.at_level(logging.DEBUG):
        with TestClient(make(llm)) as c:
            assert post(c, payload).status_code == 200
            assert post(c, body(raw, "image/jpeg")).status_code == 400
            assert post(c, body(b"\x89PNG\r\n\x1a\n" + SECRET.encode())).status_code == 400
            assert post(c, **{"X-Attempt-Id": str(uuid.uuid4())}).status_code == 409
            llm.reply = {"markdown": SECRET, "unreadable": "x"}
            assert post(c, payload).status_code == 502
            llm.reply = LLMError("provider")
            assert post(c, payload).status_code == 502
    text = "\n".join(f"{r.name} {r.getMessage()} {r.exc_text or ''}" for r in caplog.records)
    for secret in (SECRET, "큐는", "FIFO", payload["image"]["data"][:60], b64(raw)[:60], HANDWRITING_PROMPT[:30], "읽지 못함"):
        assert secret not in text, secret
    lines = [r.getMessage() for r in caplog.records if r.name == "app.conversion"]
    assert lines[0].startswith("conversion page ") and f"job={IDS['jobId']}" in lines[0] and "page=3" in lines[0] and "image=64x48" in lines[0]
    assert "in=3412 out=3431" in lines[0] and lines[0].endswith("result=ok") and "result=INVALID_MODEL_OUTPUT" in text and "result=MODEL_PROVIDER_ERROR" in text


def test_the_page_content_is_not_in_any_error_body_for_any_outcome():
    answers = [{"markdown": SECRET * 5000, "unreadable": []}, {"markdown": SECRET, "unreadable": [{"reason": SECRET}]}, LLMError("provider", SECRET), LLMError("refusal", SECRET)]
    with TestClient(make(FakeImageLLM())) as c:
        for a in answers:
            c.app.state.conversion_handwriting.llm.reply = a
            r = post(c)
            assert r.status_code >= 400 and SECRET not in r.text


# ======================================================================== engineRevision · profile

def test_engine_revision_changes_with_the_model_the_effort_and_the_prompt_version(monkeypatch):
    def rev(model="m-1", effort="medium"):
        return PageConverter(FakeImageLLM(model=model, effort=effort)).engine_revision

    assert rev() == "handwriting:m-1:medium:handwriting-2"
    assert len({rev(), rev("m-2"), rev(effort="high"), rev(effort="low")}) == 4
    monkeypatch.setattr("app.services.conversion.handwriting.HANDWRITING_PROMPT_VERSION", "handwriting-3")
    assert rev() == "handwriting:m-1:medium:handwriting-3"


@pytest.mark.parametrize("model", ["models/gemini x", "ü" * 300, "a/b\\c d", "x" * 200, "gpt-6.2-sol", "claude-opus-5-5"])
def test_engine_revision_always_fits_the_contracts_pattern_and_length(model):
    revision = PageConverter(FakeImageLLM(model=model)).engine_revision
    assert re.fullmatch(r"[A-Za-z0-9._:@+-]{1,120}", revision) and revision.endswith(":medium:" + HANDWRITING_PROMPT_VERSION) and revision.startswith("handwriting:")


def test_the_profile_is_ready_only_with_a_converter_and_is_listed_then():
    with TestClient(make(FakeImageLLM(ANSWER))) as c:
        assert PROFILE in ready_profiles(c.app.state)
    with TestClient(make(None)) as c:
        assert PROFILE not in ready_profiles(c.app.state) and post(c).status_code == 503


def test_the_openapi_document_lists_the_operation():
    paths = make(FakeImageLLM(ANSWER)).openapi()["paths"]
    assert paths["/internal/v1/conversions/pages"]["post"]["operationId"] == "convertPageImage"
