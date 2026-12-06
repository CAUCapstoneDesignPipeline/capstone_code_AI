"""세 제공자 어댑터의 이미지 한 장 호출(complete_json_image): 요청 모양, 토큰 수(usage), 오류 종류. 기존 complete_json 은 그대로다.

SDK 는 가짜 client 로 바꾼다. 이미지는 지어낸 바이트다.
"""

import base64
from types import SimpleNamespace as NS

import anthropic
import httpx
import openai
import pytest
from google.genai import errors as google_errors
from google.genai import types

from app.services.llm import LLMConfig, LLMError, LLMResult, make_llm
from app.services.llm.anthropic_llm import AnthropicLLM
from app.services.llm.google_llm import GoogleLLM
from app.services.llm.openai_llm import OpenAILLM
from conversion_util import TEXT, Client, anthropic_reply, google_reply, openai_reply

REQ = httpx.Request("POST", "https://x")
IMAGE = b"\x89PNG\r\n\x1a\nfake page bytes"
SCHEMA = {"type": "object", "properties": {"markdown": {"type": "string"}}, "required": ["markdown"], "additionalProperties": False}


PROVIDERS = {"anthropic": (AnthropicLLM, ("messages", "create"), anthropic_reply), "openai": (OpenAILLM, ("responses", "create"), openai_reply),
             "google": (GoogleLLM, ("models", "generate_content"), google_reply)}


def adapter(provider, response, effort="medium", model="pinned-model"):
    cls, path, _ = PROVIDERS[provider]
    client = Client(path, response)
    return cls(LLMConfig(provider, model, effort=effort), client), client


@pytest.mark.parametrize("provider", list(PROVIDERS))
def test_the_answer_and_the_provider_reported_token_counts_come_back(provider):
    llm, client = adapter(provider, PROVIDERS[provider][2]())
    r = llm.complete_json_image("지시문", IMAGE, "image/png", SCHEMA, "conversion")
    assert isinstance(r, LLMResult) and r.data == {"markdown": "글"} and r.provider == provider
    assert r.model == {"anthropic": "claude-x", "openai": "gpt-x", "google": "gemini-x"}[provider]
    assert r.usage == {"input_tokens": 3412, "output_tokens": 3431}              # google 은 출력 31 + 생각 3400
    assert len(client.calls) == 1


def test_the_anthropic_request_puts_the_image_first_and_has_no_system_prompt():
    llm, client = adapter("anthropic", anthropic_reply())
    llm.complete_json_image("지시문", IMAGE, "image/jpeg", SCHEMA, "conversion")
    kw, = client.calls
    assert kw == {"model": "pinned-model", "max_tokens": 16000,
                  "messages": [{"role": "user", "content": [
                      {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(IMAGE).decode()}},
                      {"type": "text", "text": "지시문"}]}],
                  "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}}}


def test_the_openai_request_puts_the_text_first_and_is_not_stored():
    llm, client = adapter("openai", openai_reply(), effort="high")
    llm.complete_json_image("지시문", IMAGE, "image/png", SCHEMA, "conversion")
    kw, = client.calls
    assert kw == {"model": "pinned-model", "max_output_tokens": 16000, "store": False, "reasoning": {"effort": "high"},
                  "input": [{"role": "user", "content": [{"type": "input_text", "text": "지시문"},
                                                         {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(IMAGE).decode()}]}],
                  "text": {"format": {"type": "json_schema", "name": "conversion", "schema": SCHEMA, "strict": True}}}


def test_the_google_request_sends_the_bytes_and_the_thinking_level():
    llm, client = adapter("google", google_reply(), effort="low")
    llm.complete_json_image("지시문", IMAGE, "image/png", SCHEMA, "conversion")
    kw, = client.calls
    assert kw["model"] == "pinned-model" and kw["contents"] == [types.Part.from_bytes(data=IMAGE, mime_type="image/png"), "지시문"]
    cfg = kw["config"]
    assert (cfg.response_mime_type, cfg.response_json_schema, cfg.max_output_tokens) == ("application/json", SCHEMA, 16000)
    assert cfg.thinking_config == types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW) and cfg.system_instruction is None
    assert cfg.automatic_function_calling.disable is True


@pytest.mark.parametrize("provider", list(PROVIDERS))
def test_without_a_configured_effort_none_is_sent(provider):
    llm, client = adapter(provider, PROVIDERS[provider][2](), effort=None)
    llm.complete_json_image("지시문", IMAGE, "image/png", SCHEMA, "conversion")
    kw = client.calls[0]
    if provider == "anthropic":
        assert "effort" not in kw["output_config"]
    elif provider == "openai":
        assert "reasoning" not in kw
    else:
        assert kw["config"].thinking_config is None


@pytest.mark.parametrize("provider, bad", [
    ("anthropic", NS(input_tokens=None, output_tokens=5)), ("anthropic", None), ("openai", NS(input_tokens=5, output_tokens=None)), ("openai", None),
    ("google", NS(prompt_token_count=None, candidates_token_count=5, thoughts_token_count=1)), ("google", NS(prompt_token_count=5, candidates_token_count=None)), ("google", None)])
def test_usage_is_none_when_the_tokens_cannot_be_counted(provider, bad):
    reply = PROVIDERS[provider][2](**({"meta": bad} if provider == "google" else {"usage": bad}))
    llm, _ = adapter(provider, reply)
    assert llm.complete_json_image("지시문", IMAGE, "image/png", SCHEMA, "conversion").usage is None


def test_google_counts_the_thinking_tokens_in_the_output_and_tolerates_a_missing_thought_count():
    llm, _ = adapter("google", google_reply(meta=NS(prompt_token_count=10, candidates_token_count=4, thoughts_token_count=None)))
    assert llm.complete_json_image("지시문", IMAGE, "image/png", SCHEMA, "conversion").usage == {"input_tokens": 10, "output_tokens": 4}
    llm, _ = adapter("google", google_reply(meta=NS(prompt_token_count=0, candidates_token_count=0, thoughts_token_count=7)))
    assert llm.complete_json_image("지시문", IMAGE, "image/png", SCHEMA, "conversion").usage == {"input_tokens": 0, "output_tokens": 7}


@pytest.mark.parametrize("provider, reply, kind", [
    ("anthropic", anthropic_reply(stop="refusal"), "refusal"), ("anthropic", anthropic_reply(stop="max_tokens"), "invalid_output"),
    ("anthropic", anthropic_reply(text="not json"), "invalid_output"), ("anthropic", anthropic_reply(text="[1]"), "invalid_output"),
    ("openai", openai_reply(status="incomplete"), "invalid_output"), ("openai", openai_reply(text=""), "invalid_output"), ("openai", openai_reply(text="{"), "invalid_output"),
    ("google", google_reply(finish="MAX_TOKENS"), "invalid_output"), ("google", google_reply(finish="SAFETY"), "invalid_output"),
    ("google", google_reply(text="oops"), "invalid_output"), ("google", google_reply(text=None), "invalid_output"),
    ("google", NS(candidates=[], text="", model_version="x", usage_metadata=None), "invalid_output")])
def test_a_refusal_a_cut_answer_or_a_broken_answer_is_an_llm_error(provider, reply, kind):
    llm, _ = adapter(provider, reply)
    with pytest.raises(LLMError) as e:
        llm.complete_json_image("지시문", IMAGE, "image/png", SCHEMA, "conversion")
    assert e.value.kind == kind


def google_error(code, status, message="x"):
    cls = google_errors.ClientError if code < 500 else google_errors.ServerError
    return cls(code, {"error": {"code": code, "message": message, "status": status}})


def sdk_error(provider, kind):
    r = lambda n: httpx.Response(n, request=REQ)
    mod = anthropic if provider == "anthropic" else openai
    if provider == "google":
        import httpx2
        return {"timeout": [httpx.ReadTimeout("t"), httpx2.ReadTimeout("t"), google_error(504, "DEADLINE_EXCEEDED"), google_error(408, "x")],
                "rate_limit": [google_error(429, "RESOURCE_EXHAUSTED")], "auth": [google_error(403, "PERMISSION_DENIED"), google_error(401, "x")],
                "provider": [google_error(500, "INTERNAL"), google_error(400, "INVALID_ARGUMENT"), httpx.ConnectError("c"), httpx2.ConnectError("c")]}[kind]
    return {"timeout": [mod.APITimeoutError(request=REQ), mod.APIStatusError("t", response=r(504), body=None), mod.APIStatusError("t", response=r(408), body=None)],
            "rate_limit": [mod.RateLimitError("l", response=r(429), body=None)],
            "auth": [mod.AuthenticationError("a", response=r(401), body=None), mod.PermissionDeniedError("a", response=r(403), body=None)],
            "provider": [mod.InternalServerError("s", response=r(500), body=None), mod.BadRequestError("b", response=r(400), body=None), mod.APIConnectionError(request=REQ)]}[kind]


@pytest.mark.parametrize("provider", list(PROVIDERS))
@pytest.mark.parametrize("kind", ["timeout", "rate_limit", "auth", "provider"])
def test_provider_errors_are_mapped_to_one_error_type_and_never_retried(provider, kind):
    for exc in sdk_error(provider, kind):
        llm, client = adapter(provider, exc)
        with pytest.raises(LLMError) as e:
            llm.complete_json_image("지시문", IMAGE, "image/png", SCHEMA, "conversion")
        assert e.value.kind == kind, (provider, exc)
        assert len(client.calls) == 1                                           # 추론량을 빼고 다시 보내지 않는다
        assert "fake page bytes" not in str(e.value) and base64.b64encode(IMAGE).decode() not in str(e.value)


@pytest.mark.parametrize("provider", list(PROVIDERS))
def test_complete_json_is_unchanged(provider):
    """이미지 호출을 더해도 기존 complete_json 의 요청과 결과(토큰 수 없음)는 그대로다."""
    cls, path, reply = PROVIDERS[provider]
    client = Client(path, reply())
    llm = cls(LLMConfig(provider, "pinned-model", effort="medium"), client)
    r = llm.complete_json("시스템", "사용자", SCHEMA, "x")
    assert r.data == {"markdown": "글"} and r.usage is None
    kw = client.calls[0]
    if provider == "anthropic":
        assert kw["system"][0]["text"] == "시스템" and kw["messages"] == [{"role": "user", "content": "사용자"}]
    elif provider == "openai":
        assert kw["instructions"] == "시스템" and kw["input"] == "사용자" and "reasoning" not in kw
    else:
        assert kw["contents"] == "사용자" and kw["config"].system_instruction == "시스템" and kw["config"].thinking_config is None


def test_make_llm_gives_adapters_that_have_the_image_call():
    for provider in PROVIDERS:
        llm = make_llm(LLMConfig(provider, "m", api_key="sk-test"))
        assert callable(llm.complete_json_image)
