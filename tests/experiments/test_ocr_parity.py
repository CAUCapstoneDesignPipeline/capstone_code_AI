"""실험 도구(experiments/ocr/engines.py)와 서버(POST /conversions/pages)가 같은 쪽 이미지에서 같은 요청을 만드는가.

같은 지시문(handwriting-2.md)·같은 응답 스키마(response.schema.json)·같은 모델 설정(모델, 추론량 medium)·같은 이미지로 두 쪽이 제공자 SDK 에 넘기는 인자를 가짜 SDK 로 받아 견준다.
서버의 지시문과 스키마 모듈이 실험 파일과 글자 그대로 같은지도 본다. 쪽 이미지는 지어낸 것이다. 외부 호출은 하지 않는다.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.services.conversion.prompts import HANDWRITING_PROMPT, HANDWRITING_PROMPT_VERSION, HANDWRITING_SCHEMA
from app.services.llm import LLMConfig
from app.services.llm.anthropic_llm import AnthropicLLM
from app.services.llm.google_llm import GoogleLLM
from app.services.llm.openai_llm import OpenAILLM
from conversion_util import Client, anthropic_reply, body, google_reply, make, openai_reply, page_png, post
from experiments import env
from experiments.ocr import engines

PROMPTS = Path(__file__).resolve().parents[2] / "experiments/ocr/prompts"
PNG = page_png(96, 64)
MODEL = "pinned-model-1"
ADAPTERS = {"anthropic": (AnthropicLLM, ("messages", "create"), anthropic_reply, "anthropic.Anthropic"),
            "openai": (OpenAILLM, ("responses", "create"), openai_reply, "openai.OpenAI"),
            "google": (GoogleLLM, ("models", "generate_content"), google_reply, "google.genai.Client")}


def test_the_servers_instruction_and_schema_are_the_experiments_files_to_the_letter():
    assert HANDWRITING_PROMPT == (PROMPTS / "handwriting-2.md").read_text(encoding="utf-8")
    assert HANDWRITING_SCHEMA == json.loads((PROMPTS / "response.schema.json").read_text(encoding="utf-8"))
    assert HANDWRITING_PROMPT_VERSION == "handwriting-2"
    prompt, _ = engines.load_prompt(PROMPTS / "handwriting-2.md")
    assert prompt == HANDWRITING_PROMPT and engines.load_schema(PROMPTS / "response.schema.json") == HANDWRITING_SCHEMA


def experiment_kwargs(provider, monkeypatch, effort):
    """실험 도구가 제공자 SDK 에 넘긴 인자. engines 의 호출 함수를 그대로 부르고 SDK 는 가짜로 바꾼다."""
    _, path, reply, target = ADAPTERS[provider]
    client = Client(path, reply())
    monkeypatch.setattr(target, lambda *a, **k: client)
    monkeypatch.setenv(env.KEY_NAMES[provider], "sk-test")
    prompt, _ = engines.load_prompt(PROMPTS / "handwriting-2.md")
    schema = engines.load_schema(PROMPTS / "response.schema.json")
    engines._CALLERS[provider](MODEL, prompt, PNG, effort, schema)
    assert len(client.calls) == 1
    return client.calls[0]


def server_kwargs(provider, effort="medium"):
    """같은 이미지를 서버 경로(요청 → 검사 → 어댑터)로 보냈을 때 제공자 SDK 에 넘어간 인자."""
    cls, path, reply, _ = ADAPTERS[provider]
    client = Client(path, reply(text=json.dumps({"markdown": "", "unreadable": []})))
    llm = cls(LLMConfig(provider, MODEL, effort=effort), client)
    with TestClient(make(llm)) as c:
        r = post(c, body(PNG))
    assert r.status_code == 200, r.text
    assert len(client.calls) == 1
    return client.calls[0]


@pytest.mark.parametrize("provider", list(ADAPTERS))
def test_the_server_sends_the_provider_the_same_request_as_the_experiment_tool(provider, monkeypatch):
    assert server_kwargs(provider) == experiment_kwargs(provider, monkeypatch, "medium")


@pytest.mark.parametrize("provider", list(ADAPTERS))
@pytest.mark.parametrize("effort", ["low", "high"])
def test_the_effort_is_carried_the_same_way_for_the_other_levels(provider, monkeypatch, effort):
    assert server_kwargs(provider, effort) == experiment_kwargs(provider, monkeypatch, effort)


def test_the_decided_effort_is_the_experiments_default_and_the_servers_default(monkeypatch):
    monkeypatch.delenv("EXPERIMENT_LLM_EFFORT", raising=False)
    for key, value in (("AI_CONVERSION_HANDWRITING_LLM_PROVIDER", "google"), ("AI_CONVERSION_HANDWRITING_LLM_MODEL", MODEL), ("GEMINI_API_KEY", "sk-test")):
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("AI_CONVERSION_HANDWRITING_LLM_EFFORT", raising=False)
    from app.services.conversion.handwriting import converter_from_env
    assert converter_from_env().llm.config.effort == env.effort() == "medium"


def test_the_output_limit_and_the_client_settings_match_the_experiment_tool():
    assert LLMConfig("google", "m").max_output_tokens == engines.MAX_OUTPUT == 16000


@pytest.mark.parametrize("provider", list(ADAPTERS))
def test_the_comparison_notices_a_different_effort_or_instruction(provider, monkeypatch):
    assert server_kwargs(provider, "low") != experiment_kwargs(provider, monkeypatch, "high")
    monkeypatch.setattr("app.services.conversion.handwriting.HANDWRITING_PROMPT", HANDWRITING_PROMPT + "\n한 줄 더")
    assert server_kwargs(provider) != experiment_kwargs(provider, monkeypatch, "medium")
