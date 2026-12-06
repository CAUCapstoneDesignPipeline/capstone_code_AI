"""쪽 이미지 변환의 요청·응답 모델: 계약 파일 없이도 도는 시험 (계약 파일과의 대조는 test_conversion_schema_contract.py)."""

import importlib
import inspect
import json
import pkgutil

import pydantic
import pytest
from pydantic import ValidationError

import app.schemas as package
from app.schemas import conversion
from app.schemas.conversion import (AiConversionPageContext, AiConversionPageImage, AiConversionPageRequest, AiConversionPageResponse, AiConversionUnreadable,
                                    AiConversionUsage)
from app.schemas.extract import ResponseMeta
from conversion_util import IDS

META = {"profileVersion": "conversion-handwriting-llm-1", "provider": "fixture", "model": "m", "modelRevision": "r", "promptVersion": "handwriting-2",
        "schemaVersion": "1.0", "preprocessingVersion": "page-image-1", "durationMs": 1}
CONTEXT = {**IDS, "page": 1}
RESPONSE = {"context": CONTEXT, "route": "handwriting", "meta": META, "engineRevision": "handwriting:m:medium:handwriting-2", "markdown": "", "unreadable": []}
NEW = {"AiConversionPageContext", "AiConversionPageImage", "AiConversionPageRequest", "AiConversionUnreadable", "AiConversionUsage", "AiConversionPageResponse"}


def defined_in(module) -> set[str]:
    return {n for n, v in vars(module).items() if inspect.isclass(v) and issubclass(v, pydantic.BaseModel) and v.__module__ == module.__name__}


def test_every_class_defined_here_is_named_for_the_contract_and_response_meta_is_reused_not_redefined():
    assert defined_in(conversion) == NEW
    assert conversion.ResponseMeta is ResponseMeta


def test_the_schema_export_the_deploy_check_reads_keeps_every_existing_name_where_it_was():
    """배포 도구(ai_schema_export.py)는 app.schemas 의 모듈을 이름순으로 읽고 같은 이름이면 처음 것을 쓴다. 새 모듈은 기존 이름을 가로채지 않는다."""
    owner: dict[str, list[str]] = {}
    for info in pkgutil.iter_modules(package.__path__):
        for name in defined_in(importlib.import_module("app.schemas." + info.name)):
            owner.setdefault(name, []).append(info.name)
    assert {n for n, mods in owner.items() if "conversion" in mods} == NEW
    assert all(owner[n] == ["conversion"] for n in NEW)                                      # 다른 모듈과 같은 이름이 없다
    assert owner["ResponseMeta"] == ["extract"]


def test_a_valid_request_and_response_validate():
    request = {"context": CONTEXT, "route": "handwriting", "image": {"mediaType": "image/png", "data": "AAAA"}}
    assert AiConversionPageRequest.model_validate_json(json.dumps(request)).context.page == 1
    out = AiConversionPageResponse(**RESPONSE, usage=AiConversionUsage(inputTokens=1, outputTokens=0))
    assert out.model_dump(mode="json")["usage"] == {"inputTokens": 1, "outputTokens": 0}
    assert AiConversionPageResponse(**RESPONSE).usage is None


@pytest.mark.parametrize("fields", [{"markdown": "가" * 50001}, {"engineRevision": ""}, {"engineRevision": "a b"}, {"engineRevision": "한글"}, {"engineRevision": "x" * 121},
                                    {"route": "scan"}, {"unreadable": [{"reason": "", "hint": ""}]}, {"unreadable": [{"reason": "가" * 41, "hint": ""}]},
                                    {"unreadable": [{"reason": "a", "hint": "가" * 201}]}, {"unreadable": [{"reason": "a", "hint": ""}] * 201},
                                    {"usage": {"inputTokens": -1, "outputTokens": 0}}, {"extra": 1}, {"context": {**CONTEXT, "page": 61}}])
def test_a_response_that_breaks_a_limit_is_refused(fields):
    with pytest.raises(ValidationError):
        AiConversionPageResponse(**{**RESPONSE, **fields})


@pytest.mark.parametrize("fields", [{"page": 0}, {"page": 61}, {"jobId": "x"}, {"userId": IDS["jobId"]}, {"noteId": IDS["jobId"]}])
def test_the_context_has_only_trace_ids_and_a_page(fields):
    with pytest.raises(ValidationError):
        AiConversionPageContext(**{**CONTEXT, **fields})
    assert set(AiConversionPageContext.model_fields) == {"jobId", "attemptId", "pageCallId", "page"}


def test_the_image_and_unreadable_models_have_the_contracts_fields():
    assert set(AiConversionPageImage.model_fields) == {"mediaType", "data"} and set(AiConversionUnreadable.model_fields) == {"reason", "hint"}
    assert set(AiConversionPageRequest.model_fields) == {"context", "route", "image"}
    assert set(AiConversionPageResponse.model_fields) == {"context", "route", "meta", "engineRevision", "markdown", "unreadable", "usage"}
