"""비슷한 개념 추천의 글 → 글 호출: 세 제공자의 요청 모양·추론량·토큰 사용량·오류 종류(시간 초과 포함), 요청 안의 호출 세기와 동시 호출 자리(Meter), JSON 뽑기."""

import logging
import threading
import time
from types import SimpleNamespace as NS

import anthropic
import httpx
import openai
import pytest
from google.genai import errors as google_errors

from app.services.analogy.client import AnalogyLLM, Completion, Meter
from app.services.analogy.llm_json import extract_json, extract_object, has_lone_surrogate, render_prompt
from app.services.llm import LLMConfig, LLMError


class Recorder:
    """client.<a>.<b>(**kw) 호출을 기록하고 정해 둔 응답(또는 예외)을 돌려준다."""

    def __init__(self, path, response):
        self.calls, self._path, self._response = [], path, response

    def __getattr__(self, name):
        if name == self._path[0]:
            return Recorder(self._path[1:], self._response) if len(self._path) > 1 else self._call
        raise AttributeError(name)

    def _call(self, **kw):
        Recorder.last = kw
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def anthropic_reply(text, stop="end_turn", tokens=(120, 45)):
    return NS(stop_reason=stop, content=[NS(type="thinking", text="생각"), NS(type="text", text=text)], model="claude-sonnet-5-5",
              usage=NS(input_tokens=tokens[0], output_tokens=tokens[1]))


def openai_reply(text, status="completed"):
    return NS(status=status, output_text=text, incomplete_details=NS(reason="max_output_tokens"), model="gpt-x",
              usage=NS(input_tokens=30, output_tokens=12))


def google_reply(text, finish="STOP"):
    return NS(candidates=[NS(finish_reason=NS(value=finish))], text=text, model_version="gemini-x",
              usage_metadata=NS(prompt_token_count=40, candidates_token_count=10, thoughts_token_count=5))


CASES = {"anthropic": (("messages", "create"), anthropic_reply, (120, 45), "claude-sonnet-5-5"),
         "openai": (("responses", "create"), openai_reply, (30, 12), "gpt-x"),
         "google": (("models", "generate_content"), google_reply, (40, 15), "gemini-x")}


@pytest.mark.parametrize("provider", list(CASES))
def test_text_and_token_usage_and_the_models_own_id(provider):
    path, reply, tokens, model = CASES[provider]
    llm = AnalogyLLM(LLMConfig(provider, "configured-model"), client=Recorder(path, reply("답")))
    c = llm.complete("질문")
    assert c == Completion("답", tokens[0], tokens[1], model)
    assert (llm.provider, llm.model) == (provider, "configured-model")


@pytest.mark.parametrize("provider", list(CASES))
def test_a_refusal_or_truncation_is_an_llm_error(provider):
    path, reply, *_ = CASES[provider]
    bad = {"anthropic": anthropic_reply("", stop="refusal"), "openai": openai_reply("", status="incomplete"), "google": google_reply("", finish="SAFETY")}[provider]
    with pytest.raises(LLMError) as e:
        AnalogyLLM(LLMConfig(provider, "m"), client=Recorder(path, bad)).complete("q")
    assert e.value.kind == ("refusal" if provider == "anthropic" else "invalid_output")
    if provider == "anthropic":
        with pytest.raises(LLMError) as e:
            AnalogyLLM(LLMConfig(provider, "m"), client=Recorder(path, anthropic_reply("", stop="max_tokens"))).complete("q")
        assert e.value.kind == "invalid_output"


def test_request_shapes_have_no_fallback_and_carry_the_effort_to_every_provider():
    """추론량을 넘기지 않으면 제공자의 기본 생각량으로 돌아 호출 하나가 수십 초씩 걸린다. 세 제공자 모두 설정한 값을 받는다."""
    AnalogyLLM(LLMConfig("anthropic", "claude-sonnet-5-5", effort="high"), client=Recorder(("messages", "create"), anthropic_reply("x"))).complete("프롬프트")
    kw = Recorder.last
    assert kw["messages"] == [{"role": "user", "content": "프롬프트"}] and kw["output_config"] == {"effort": "high"} and kw["model"] == "claude-sonnet-5-5"
    assert "fallbacks" not in kw and "betas" not in kw and "system" not in kw and "tools" not in kw
    AnalogyLLM(LLMConfig("anthropic", "m"), client=Recorder(("messages", "create"), anthropic_reply("x"))).complete("q")
    assert Recorder.last["output_config"] == {"effort": "medium"}                          # 정하지 않으면 medium
    AnalogyLLM(LLMConfig("openai", "m", effort="low"), client=Recorder(("responses", "create"), openai_reply("x"))).complete("프롬프트")
    kw = Recorder.last
    assert kw["input"] == "프롬프트" and kw["store"] is False and kw["reasoning"] == {"effort": "low"} and kw["max_output_tokens"] == 16000
    AnalogyLLM(LLMConfig("openai", "m"), client=Recorder(("responses", "create"), openai_reply("x"))).complete("q")
    assert Recorder.last["reasoning"] == {"effort": "medium"}
    AnalogyLLM(LLMConfig("google", "m", effort="low"), client=Recorder(("models", "generate_content"), google_reply("x"))).complete("프롬프트")
    cfg = Recorder.last["config"]
    assert Recorder.last["contents"] == "프롬프트" and cfg.automatic_function_calling.disable is True and cfg.max_output_tokens == 16000
    assert cfg.thinking_config.thinking_level.value == "LOW" and cfg.thinking_config.thinking_budget is None
    AnalogyLLM(LLMConfig("google", "m"), client=Recorder(("models", "generate_content"), google_reply("x"))).complete("q")
    assert Recorder.last["config"].thinking_config.thinking_level.value == "MEDIUM"


REQ = httpx.Request("POST", "https://x")
BAD_REQUEST = {
    "anthropic": lambda: anthropic.BadRequestError("output_config.effort: not supported", response=httpx.Response(400, request=REQ), body=None),
    "openai": lambda: openai.BadRequestError("Unsupported parameter: 'reasoning.effort'", response=httpx.Response(400, request=REQ), body=None),
    "google": lambda: google_errors.ClientError(400, {"error": {"code": 400, "message": "thinking level is not supported", "status": "INVALID_ARGUMENT"}}),
}
EFFORT_KEY = {"anthropic": "output_config", "openai": "reasoning", "google": "config"}


class Script:
    """호출마다 정해 둔 응답(또는 예외)을 차례로 돌려주고 받은 인자를 모은다."""

    def __init__(self, path, *responses):
        self.calls, self._path, self._responses = [], path, list(responses)

    def __getattr__(self, name):
        if name == self._path[0]:
            return NS(**{self._path[1]: self._call})
        raise AttributeError(name)

    def _call(self, **kw):
        self.calls.append(kw)
        r = self._responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def sent_effort(provider, kw) -> bool:
    return kw["config"].thinking_config is not None if provider == "google" else EFFORT_KEY[provider] in kw


@pytest.mark.parametrize("provider", list(CASES))
def test_a_model_that_rejects_the_effort_is_called_again_without_it_and_then_never_sent_it(provider):
    """추론량을 받지 않는 모델에서 요청마다 502 로 죽지 않는다. 400 거절 뒤 추론량 없이 한 번 더 보내고, 되면 그 뒤로는 보내지 않는다."""
    path, reply, tokens, model = CASES[provider]
    client = Script(path, BAD_REQUEST[provider](), reply("답 1"), reply("답 2"))
    llm = AnalogyLLM(LLMConfig(provider, "old-model", effort="high"), client=client)
    warned = []

    class Collect(logging.Handler):                         # 운영 진입점의 필터가 기록을 고쳐 쓰기 전에, 낸 그대로 받는다
        def emit(self, record):
            warned.append(record.getMessage())

    logger, handler = logging.getLogger("app.analogy"), Collect(level=logging.WARNING)
    logger.addHandler(handler)
    try:
        assert llm.complete("비밀 프롬프트").text == "답 1" and llm.complete("둘째").text == "답 2"
    finally:
        logger.removeHandler(handler)
    assert [sent_effort(provider, kw) for kw in client.calls] == [True, False, False]
    assert len(warned) == 1 and provider in warned[0] and "old-model" in warned[0] and "비밀 프롬프트" not in warned[0] and "답 1" not in warned[0]


@pytest.mark.parametrize("provider", list(CASES))
def test_a_400_that_is_not_about_the_effort_is_a_provider_error_and_the_effort_stays(provider):
    path, reply, *_ = CASES[provider]
    client = Script(path, BAD_REQUEST[provider](), BAD_REQUEST[provider](), reply("답"))
    llm = AnalogyLLM(LLMConfig(provider, "m"), client=client)
    with pytest.raises(LLMError) as e:
        llm.complete("q")
    assert e.value.kind == "provider" and [sent_effort(provider, kw) for kw in client.calls] == [True, False]
    assert llm.complete("q").text == "답" and sent_effort(provider, client.calls[2])          # 추론량 없이도 400 이었으니 추론량 탓이 아니다


def test_an_effort_the_provider_does_not_know_is_sent_as_is_for_the_provider_to_judge():
    client = Script(("models", "generate_content"), google_reply("x"))
    with pytest.warns(UserWarning):
        AnalogyLLM(LLMConfig("google", "m", effort="extreme"), client=client).complete("q")
    assert client.calls[0]["config"].thinking_config.thinking_level.value == "EXTREME"


def google_error(code, status, message="x"):
    cls = google_errors.ClientError if code < 500 else google_errors.ServerError
    return cls(code, {"error": {"code": code, "message": message, "status": status}})


def test_provider_timeouts_are_timeouts_whatever_shape_they_come_in():
    """계약의 시간 초과는 504 MODEL_TIMEOUT 이다. google SDK 는 제한 시간을 넘기면 서버의 504 DEADLINE_EXCEEDED 를 ServerError 로 올린다."""
    import httpx2
    cases = [("google", google_error(504, "DEADLINE_EXCEEDED", "Deadline expired before operation could complete.")),
             ("google", google_error(504, "UNKNOWN")), ("google", google_error(408, "x")), ("google", google_error(499, "DEADLINE_EXCEEDED")),
             ("google", httpx.ReadTimeout("t")), ("google", httpx2.ReadTimeout("t")), ("google", httpx.ConnectTimeout("t")),
             ("openai", openai.APITimeoutError(request=REQ)),
             ("openai", openai.APIStatusError("gateway", response=httpx.Response(504, request=REQ), body=None)),
             ("anthropic", anthropic.APITimeoutError(request=REQ)),
             ("anthropic", anthropic.APIStatusError("gateway", response=httpx.Response(504, request=REQ), body=None)),
             ("anthropic", anthropic.APIStatusError("request timeout", response=httpx.Response(408, request=REQ), body=None))]
    for provider, exc in cases:
        with pytest.raises(LLMError) as e:
            AnalogyLLM(LLMConfig(provider, "m"), client=Recorder(CASES[provider][0], exc)).complete("q")
        assert e.value.kind == "timeout", (provider, exc)


def test_other_google_and_openai_errors_keep_their_kinds():
    import httpx2
    cases = [("google", google_error(429, "RESOURCE_EXHAUSTED"), "rate_limit"), ("google", google_error(403, "PERMISSION_DENIED"), "auth"),
             ("google", google_error(503, "UNAVAILABLE"), "provider"), ("google", google_error(500, "INTERNAL"), "provider"),
             ("google", httpx.ConnectError("c"), "provider"), ("google", httpx2.ConnectError("c"), "provider"),
             ("openai", openai.RateLimitError("한도", response=httpx.Response(429, request=REQ), body=None), "rate_limit"),
             ("openai", openai.AuthenticationError("인증", response=httpx.Response(401, request=REQ), body=None), "auth"),
             ("openai", openai.InternalServerError("서버", response=httpx.Response(500, request=REQ), body=None), "provider"),
             ("openai", openai.APIConnectionError(request=REQ), "provider")]
    for provider, exc, kind in cases:
        with pytest.raises(LLMError) as e:
            AnalogyLLM(LLMConfig(provider, "m"), client=Recorder(CASES[provider][0], exc)).complete("q")
        assert e.value.kind == kind, (provider, exc)


def test_provider_errors_are_mapped_to_one_error_type():
    req = httpx.Request("POST", "https://x")
    cases = [(anthropic.APITimeoutError(request=req), "timeout"),
             (anthropic.RateLimitError("한도", response=httpx.Response(429, request=req), body=None), "rate_limit"),
             (anthropic.AuthenticationError("인증", response=httpx.Response(401, request=req), body=None), "auth"),
             (anthropic.InternalServerError("서버", response=httpx.Response(500, request=req), body=None), "provider"),
             (anthropic.APIConnectionError(request=req), "provider")]
    for exc, kind in cases:
        with pytest.raises(LLMError) as e:
            AnalogyLLM(LLMConfig("anthropic", "m"), client=Recorder(("messages", "create"), exc)).complete("q")
        assert e.value.kind == kind


def test_a_provider_that_gives_no_usage_gives_none_tokens():
    reply = NS(stop_reason="end_turn", content=[NS(type="text", text="x")], model=None, usage=None)
    c = AnalogyLLM(LLMConfig("anthropic", "m"), client=Recorder(("messages", "create"), reply)).complete("q")
    assert (c.input_tokens, c.output_tokens, c.model) == (None, None, "m")


class Fake:
    provider, model = "fake", "fake-model"

    def __init__(self, *completions):
        self.completions = list(completions)

    def complete(self, prompt):
        return self.completions.pop(0)


def test_meter_sums_tokens_and_reports_the_models_id():
    m = Meter(Fake(Completion("a", 10, 4, "real-1"), Completion("b", 20, 6, "real-1")))
    assert (m.complete("x"), m.complete("y")) == ("a", "b")
    assert m.usage() == {"inputTokens": 30, "outputTokens": 10} and m.model == "real-1" and m.calls == 2


def test_meter_without_calls_or_with_an_uncounted_call_has_no_usage():
    assert Meter(Fake()).usage() is None and Meter(Fake()).model == "fake-model"
    m = Meter(Fake(Completion("a", 10, 4, "r"), Completion("b", None, None, "r")))
    m.complete("x"), m.complete("y")
    assert m.usage() is None


def test_meter_is_safe_from_several_threads():
    n = 40
    m = Meter(Fake(*[Completion("t", 1, 2, "r") for _ in range(n)]))
    ts = [threading.Thread(target=m.complete, args=("p",)) for _ in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert m.usage() == {"inputTokens": n, "outputTokens": 2 * n} and m.calls == n


def test_a_failed_call_leaves_the_usage_out():
    """오류로 끝난 호출(거절, 끊긴 답)이 쓴 토큰은 셀 수 없다. 나머지만 더한 값을 내지 않는다."""
    class Refuses(Fake):
        def complete(self, prompt):
            if prompt == "거절":
                raise LLMError("refusal", "x")
            return super().complete(prompt)

    m = Meter(Refuses(Completion("a", 10, 4, "r")))
    assert m.complete("x") == "a"
    with pytest.raises(LLMError):
        m.complete("거절")
    assert m.usage() is None and m.calls == 1


class Slow:
    """동시에 몇 개가 들어와 있는지 센다."""
    provider, model = "fake", "fake-model"

    def __init__(self, seconds=0.05):
        self.seconds, self.lock, self.now, self.peak, self.calls = seconds, threading.Lock(), 0, 0, 0

    def complete(self, prompt):
        with self.lock:
            self.now += 1
            self.calls += 1
            self.peak = max(self.peak, self.now)
        time.sleep(self.seconds)
        with self.lock:
            self.now -= 1
        return Completion("t", 1, 1, "r")


def test_the_shared_slots_bound_concurrent_calls_across_meters():
    """요청마다 Meter 가 따로여도 자리는 프로세스 전체가 함께 쓴다."""
    llm, slots = Slow(), threading.BoundedSemaphore(3)
    meters = [Meter(llm, slots, time.monotonic() + 30) for _ in range(4)]
    ts = [threading.Thread(target=m.complete, args=("p",)) for m in meters for _ in range(5)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert llm.calls == 20 and 1 < llm.peak <= 3
    assert all(m.usage() == {"inputTokens": 5, "outputTokens": 5} for m in meters)
    assert slots.acquire(blocking=False) and slots.acquire(blocking=False) and slots.acquire(blocking=False)      # 자리를 모두 돌려놓았다


def test_waiting_for_a_slot_past_the_deadline_is_a_timeout_and_the_model_is_not_called():
    llm, slots = Slow(), threading.BoundedSemaphore(1)
    assert slots.acquire()                                          # 다른 요청이 자리를 쥐고 있다
    m = Meter(llm, slots, time.monotonic() + 0.1)
    t0 = time.monotonic()
    with pytest.raises(LLMError) as e:
        m.complete("p")
    assert e.value.kind == "timeout" and 0.05 < time.monotonic() - t0 < 2 and llm.calls == 0 and m.usage() is None
    with pytest.raises(LLMError) as e:                              # 마감이 이미 지났으면 기다리지도 않는다
        Meter(llm, threading.BoundedSemaphore(1), time.monotonic() - 1).complete("p")
    assert e.value.kind == "timeout" and llm.calls == 0
    slots.release()
    assert Meter(llm, slots, time.monotonic() + 5).complete("p") == "t"


def test_a_failed_call_gives_its_slot_back():
    class Broken:
        provider, model = "fake", "fake-model"

        def complete(self, prompt):
            raise LLMError("provider", "x")

    slots = threading.BoundedSemaphore(1)
    for _ in range(3):
        with pytest.raises(LLMError):
            Meter(Broken(), slots, time.monotonic() + 5).complete("p")
    assert slots.acquire(blocking=False)


def test_extract_json_prefers_fenced_json_and_ignores_noise():
    assert extract_json('앞말 {"a": 1} 뒷말') == {"a": 1}
    assert extract_json('```json\n{"a": 2}\n```\n{"a": 3}') == {"a": 2}
    assert extract_json('{"broken": ') is None and extract_json("") is None and extract_json("글뿐") is None
    assert extract_json('[1, {"a": 4}]') == [1, {"a": 4}]


def test_extract_json_takes_the_whole_text_first_and_looks_past_a_broken_brace():
    whole = '{"a": "```json\\n{\\"b\\": 1}\\n```"}'
    assert extract_json(whole) == {"a": '```json\n{"b": 1}\n```'}                 # 글 전체가 JSON 이면 그 안의 코드 블록 글을 뒤지지 않는다
    assert extract_json('  \n{"a": 5}\n') == {"a": 5}
    assert extract_json('예: {a: 깨짐} 답: {"a": 6}') == {"a": 6}
    assert extract_json('"문자열"') is None and extract_json("3") is None and extract_json("null") is None


@pytest.mark.parametrize("deep", ["[" * 5000, "{\"a\": " * 5000, "[" * 5000 + "]" * 5000, "[1, " * 50000, '답: {"a": ' + "[" * 3000 + '} 뒤 {"b": 1}'])
def test_deeply_nested_output_is_broken_json_not_a_crash_or_a_stall(deep):
    """파이썬 3.11 의 json 은 깊은 중첩에서 RecursionError 를 내고, 열린 괄호마다 다시 읽으면 글 길이의 제곱만큼 걸린다. 읽지 못한 JSON 으로 바로 끝낸다."""
    t0 = time.perf_counter()
    assert extract_json(deep) is None
    with pytest.raises(ValueError):
        extract_object(deep)
    assert time.perf_counter() - t0 < 1.0


def test_ordinary_nesting_is_read_and_a_recursion_error_from_json_is_caught(monkeypatch):
    nested = "[" * 150 + "1" + "]" * 150
    assert extract_json(f'{{"a": {nested}}}')["a"][0][0] is not None

    def boom(*a, **k):
        raise RecursionError("maximum recursion depth exceeded")
    monkeypatch.setattr("app.services.analogy.llm_json.json.loads", boom)
    monkeypatch.setattr("app.services.analogy.llm_json.json.JSONDecoder.raw_decode", boom)
    assert extract_json('{"a": 1}') is None


def test_extract_object_wants_one_json_object():
    assert extract_object('결과: {"card": null}') == {"card": None}
    for bad in ('[{"card": null}]', '```json\n[{"card": null}]\n```', "글뿐", "", None, 3, b'{"a": 1}'):
        with pytest.raises(ValueError):
            extract_object(bad)


def test_lone_surrogates_are_noticed():
    import json
    assert has_lone_surrogate(json.loads('"\\ud83d"')) and has_lone_surrogate("앞\udc00뒤")
    assert not has_lone_surrogate(json.loads('"\\ud83d\\ude00"')) and not has_lone_surrogate("😀 한글")


def test_render_prompt_fills_the_last_placeholder_only_and_keeps_input_text_literal():
    out = render_prompt("앞 {{INPUT}} 중간 {{INPUT}}", {"text": "{{INPUT}} 와 \"따옴표\" 와 한글"})
    assert out == '앞 {{INPUT}} 중간 {"text": "{{INPUT}} 와 \\"따옴표\\" 와 한글"}'
