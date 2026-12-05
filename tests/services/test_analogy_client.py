"""비슷한 개념 추천의 글 → 글 호출: 세 제공자의 요청 모양·토큰 사용량·오류 종류, 요청 안의 호출 세기(Meter), JSON 뽑기."""

import threading
from types import SimpleNamespace as NS

import anthropic
import httpx
import pytest

from app.services.analogy.client import AnalogyLLM, Completion, Meter
from app.services.analogy.llm_json import extract_json, render_prompt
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


def test_request_shapes_have_no_fallback_and_effort_only_for_anthropic():
    AnalogyLLM(LLMConfig("anthropic", "claude-sonnet-5-5", effort="high"), client=Recorder(("messages", "create"), anthropic_reply("x"))).complete("프롬프트")
    kw = Recorder.last
    assert kw["messages"] == [{"role": "user", "content": "프롬프트"}] and kw["output_config"] == {"effort": "high"} and kw["model"] == "claude-sonnet-5-5"
    assert "fallbacks" not in kw and "betas" not in kw and "system" not in kw and "tools" not in kw
    AnalogyLLM(LLMConfig("anthropic", "m"), client=Recorder(("messages", "create"), anthropic_reply("x"))).complete("q")
    assert Recorder.last["output_config"] == {"effort": "medium"}                          # 정하지 않으면 medium
    AnalogyLLM(LLMConfig("openai", "m"), client=Recorder(("responses", "create"), openai_reply("x"))).complete("프롬프트")
    assert Recorder.last["input"] == "프롬프트" and Recorder.last["store"] is False and "reasoning" not in Recorder.last
    AnalogyLLM(LLMConfig("google", "m"), client=Recorder(("models", "generate_content"), google_reply("x"))).complete("프롬프트")
    assert Recorder.last["contents"] == "프롬프트" and Recorder.last["config"].automatic_function_calling.disable is True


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


def test_extract_json_prefers_fenced_json_and_ignores_noise():
    assert extract_json('앞말 {"a": 1} 뒷말') == {"a": 1}
    assert extract_json('```json\n{"a": 2}\n```\n{"a": 3}') == {"a": 2}
    assert extract_json('{"broken": ') is None and extract_json("") is None and extract_json("글뿐") is None
    assert extract_json('[1, {"a": 4}]') == [1, {"a": 4}]


def test_render_prompt_fills_the_last_placeholder_only_and_keeps_input_text_literal():
    out = render_prompt("앞 {{INPUT}} 중간 {{INPUT}}", {"text": "{{INPUT}} 와 \"따옴표\" 와 한글"})
    assert out == '앞 {{INPUT}} 중간 {"text": "{{INPUT}} 와 \\"따옴표\\" 와 한글"}'
