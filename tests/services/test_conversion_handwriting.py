"""쪽 이미지 변환 handwriting 길: profile 등록, 모델 출력 검사, 설정 읽기."""

import hashlib
from pathlib import Path

import pytest

from app.core.errors import AiError
from app.services.conversion import handwriting
from app.services.conversion.handwriting import PROFILE_ID, converter_from_env, read_output
from app.services.reasoning import REASONING_PROFILES, code_revision

APP = Path(__file__).resolve().parents[2] / "app"


def test_the_profile_is_registered_with_its_operation_prompt_version_and_requirement():
    p = REASONING_PROFILES[PROFILE_ID]
    assert (p.id, p.operation, p.model, p.prompt, p.requires) == ("conversion-handwriting-llm-1", "conversion-handwriting", "llm", "handwriting-2", ("conversion_handwriting",))
    assert p.files == ("conversion/handwriting.py", "conversion/prompts.py")
    assert not p.ready(type("Off", (), {})()) and p.ready(type("On", (), {"conversion_handwriting": object()})())


def test_the_code_hash_follows_the_instruction_and_the_method_code():
    p = REASONING_PROFILES[PROFILE_ID]
    want = hashlib.sha256()
    for f in p.files:
        want.update((APP / "services" / f).read_bytes())
    assert p.revision == want.hexdigest()[:12] == code_revision(*p.files)
    assert (APP / "services/conversion/prompts.py").read_bytes() in b"".join((APP / "services" / f).read_bytes() for f in p.files)


def test_the_existing_profiles_hash_nothing_this_feature_changed():
    """BE 는 운영 profile 의 modelRevision(파일 hash)을 고정해 둔다. 이 기능이 그 파일들을 건드리지 않는다."""
    touched = {"conversion/handwriting.py", "conversion/prompts.py", "conversion/image.py", "llm/__init__.py", "llm/anthropic_llm.py", "llm/openai_llm.py", "llm/google_llm.py"}
    for pid, p in REASONING_PROFILES.items():
        if pid != PROFILE_ID:
            assert not touched & set(p.files), pid


def test_read_output_returns_the_markdown_in_nfc_and_the_items_in_order():
    md, items = read_output({"markdown": "á", "unreadable": [{"reason": "흐림", "hint": "위"}, {"reason": "잘림", "hint": ""}]})
    assert md == "á" and items == (("흐림", "위"), ("잘림", ""))


@pytest.mark.parametrize("data", [None, [], {}, {"markdown": ""}, {"markdown": "", "unreadable": [], "x": 1}, {"markdown": b"x", "unreadable": []},
                                  {"markdown": "", "unreadable": [None]}, {"markdown": "", "unreadable": [{"reason": "a"}]}, {"markdown": "", "unreadable": [{"reason": "a", "hint": None}]}])
def test_read_output_refuses_what_is_not_the_response_schema(data):
    with pytest.raises(AiError) as e:
        read_output(data)
    assert e.value.code == "INVALID_MODEL_OUTPUT"


def test_read_output_refuses_to_cut():
    with pytest.raises(AiError) as e:
        read_output({"markdown": "x" * 50001, "unreadable": []})
    assert e.value.code == "OUTPUT_LIMIT_EXCEEDED"
    assert read_output({"markdown": "x" * 50000, "unreadable": []})[0] == "x" * 50000


def env(**kw):
    return {"GEMINI_API_KEY": "k", "AI_CONVERSION_HANDWRITING_LLM_PROVIDER": "google", "AI_CONVERSION_HANDWRITING_LLM_MODEL": "m-1", **kw}


def test_the_settings_need_a_provider_a_model_and_a_key_and_do_not_fall_back():
    ok = converter_from_env(env())
    assert (ok.llm.provider, ok.llm.model, ok.llm.config.effort, ok.llm.config.timeout, ok.llm.config.max_output_tokens) == ("google", "m-1", "medium", 90.0, 16000)
    for bad in (dict(AI_CONVERSION_HANDWRITING_LLM_PROVIDER=""), dict(AI_CONVERSION_HANDWRITING_LLM_MODEL=""), dict(GEMINI_API_KEY=""),
                dict(AI_CONVERSION_HANDWRITING_LLM_PROVIDER="mistral"), dict(AI_CONVERSION_HANDWRITING_LLM_EFFORT="max")):
        with pytest.raises(ValueError):
            converter_from_env(env(**bad))
    for other in ({"AI_LLM_PROVIDER": "google", "AI_LLM_MODEL": "g"}, {"ANTHROPIC_API_KEY": "k"}):             # 다른 역할의 설정, 다른 제공자의 키로 물러나지 않는다
        with pytest.raises(ValueError):
            converter_from_env({**other, "AI_CONVERSION_HANDWRITING_LLM_PROVIDER": "anthropic"})
    assert converter_from_env({"AI_CONVERSION_HANDWRITING_LLM_PROVIDER": "google", "AI_CONVERSION_HANDWRITING_LLM_MODEL": "m", "GOOGLE_API_KEY": "k"}).llm.model == "m"


def test_no_model_name_is_a_default_in_this_feature():
    source = "".join(p.read_text(encoding="utf-8") for p in (APP / "services/conversion").glob("*.py") if p.name != "prompts.py")
    for name in ("claude-", "gemini-", "gpt-"):
        assert name not in source
