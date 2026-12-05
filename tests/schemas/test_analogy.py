"""비슷한 개념 추천의 요청·응답 모델: 이름 규칙(BE 스키마 내보내기와 겹치지 않는다), 쓰는 스키마 키워드, 닫힌 모델, 제한값.

계약 파일이 없어도 도는 시험만 둔다. 이름이 겹치거나 기존 모델의 출력이 바뀌면 AI 자동 배포가 멈추므로 CI 에서 반드시 돌아야 한다.
계약(ai-openapi.yaml)과 필드·제한이 같은지는 test_analogy_schema_contract.py 가 본다 (계약 파일과 PyYAML 이 있을 때).
"""

import importlib
import inspect
import pkgutil

import pydantic
import pytest

import app.schemas as schemas_package
from app.schemas import analogy
from app.schemas.analogy import AnalogyCandidate, AnalogyCard, AnalogyEvidence, AnalogyParagraph, AnalogyUsage

REQUESTS_AND_RESPONSES = ["AnalogySegmentRequest", "AnalogySegmentResponse", "AnalogyHypothesesRequest", "AnalogyHypothesesResponse",
                          "AnalogyRankingsRequest", "AnalogyRankingsResponse", "AnalogyMappingRequest", "AnalogyMappingResponse",
                          "AnalogyVerifyRequest", "AnalogyVerifyResponse"]


def models_of(module) -> dict:
    return {n: v for n, v in vars(module).items() if inspect.isclass(v) and issubclass(v, pydantic.BaseModel) and v.__module__ == module.__name__}


def test_the_five_requests_and_responses_exist_under_the_names_be_expects():
    assert set(REQUESTS_AND_RESPONSES) <= set(models_of(analogy))


def test_every_class_defined_here_has_analogy_in_its_name_and_no_other_schema_module_defines_such_a_name():
    """BE 의 deploy/gcp/ai_schema_export.py 는 app/schemas 의 모듈을 이름순으로 읽고 같은 이름이면 처음 나온 클래스를 쓴다. analogy 는 기존 모듈보다 앞이라 이름이 겹치면 BE 가 고정한 이름의 출력이 바뀐다."""
    mine = models_of(analogy)
    assert mine and all("Analogy" in n for n in mine), [n for n in mine if "Analogy" not in n]
    others = {}
    for info in pkgutil.iter_modules(schemas_package.__path__):
        if info.name != "analogy":
            others.update({n: info.name for n in models_of(importlib.import_module(f"app.schemas.{info.name}"))})
    assert not set(mine) & set(others), set(mine) & set(others)
    assert not [n for n in others if "Analogy" in n]


def test_shared_models_are_imported_not_redefined():
    assert analogy.Context.__module__ == "app.schemas.common" and analogy.NoteSnapshot.__module__ == "app.schemas.extract"
    assert analogy.ResponseMeta.__module__ == "app.schemas.extract" and analogy.ModelStamp.__module__ == "app.schemas.reasoning"
    assert not {"Context", "NoteSnapshot", "ResponseMeta", "ModelStamp", "Closed"} & set(models_of(analogy))


def test_only_the_schema_keywords_the_existing_models_use_appear():
    seen = set()

    def walk(n):
        if isinstance(n, dict):
            for k, v in n.items():
                seen.add(k)
                for x in (v.values() if k in ("properties", "$defs") else [v]):
                    walk(x)
        elif isinstance(n, list):
            [walk(x) for x in n]

    for m in models_of(analogy).values():
        walk(m.model_json_schema())
    assert seen <= {"$defs", "$ref", "additionalProperties", "anyOf", "const", "default", "description", "enum", "items", "maxItems", "maxLength",
                    "maximum", "minItems", "minLength", "minimum", "pattern", "properties", "required", "title", "type"}


def test_every_model_is_closed():
    for name, m in models_of(analogy).items():
        assert m.model_config.get("extra") == "forbid" and m.model_json_schema().get("additionalProperties") is False, name


def test_unknown_keys_and_wrong_types_are_refused():
    with pytest.raises(pydantic.ValidationError):
        AnalogyUsage(inputTokens=1, outputTokens=2, extra=3)
    with pytest.raises(pydantic.ValidationError):
        AnalogyUsage(inputTokens="1", outputTokens=2)                    # strict: 글을 숫자로 바꾸지 않는다
    with pytest.raises(pydantic.ValidationError):
        AnalogyUsage(inputTokens=-1, outputTokens=0)


def test_limits_from_the_contract():
    ok = dict(candidateId="22222222-0000-4000-8000-000000000001", topicName="운영체제", headingPath=[], text="가" * 700)
    AnalogyCandidate(**ok)
    for bad in (dict(text="가" * 701), dict(text=""), dict(topicName="가" * 51), dict(headingPath=["가"] * 7), dict(headingPath=["가" * 201]), dict(candidateId="x")):
        with pytest.raises(pydantic.ValidationError):
            AnalogyCandidate(**{**ok, **bad})
    ev = dict(noteId="22222222-0000-4000-8000-000000000001", noteVersion=1, bodySha256="a" * 64, startOffset=0, endOffset=1, quote="가" * 1000)
    AnalogyEvidence(**ev)
    for bad in (dict(quote="가" * 1001), dict(endOffset=0), dict(bodySha256="A" * 64), dict(startOffset=100001)):
        with pytest.raises(pydantic.ValidationError):
            AnalogyEvidence(**{**ev, **bad})
    with pytest.raises(pydantic.ValidationError):
        AnalogyParagraph(ordinal=400, headingPath=[], headingOccurrence=0, part=0, parts=1, startOffset=0, endOffset=1, quote="x", startLine=1, endLine=1,
                         text="x", embeddingText="x", charCount=80)
    with pytest.raises(pydantic.ValidationError):
        AnalogyCard(idea="a", items=[], difference="b")
