"""쪽 이미지 변환의 요청·응답 모델이 계약(docs 저장소 api/ai-openapi.yaml 의 AiConversion* 스키마)과 같은 필드·필수 집합·제한을 갖는가.

계약은 tests/contracts/ai-conversion-pages.json 사본으로 본다 (PyYAML 도 docs 저장소도 없는 CI 에서도 돈다). 사본이 yaml 과 같은지는 test_conversion_contract.py 가 본다.
계약 파일이 필요 없는 시험은 test_conversion.py 에 있다.
"""

import json

import pytest

from app.schemas import conversion
from contract_util import OP, SCHEMAS, contract_view, model_view

CONTRACT = {n: s for n, s in SCHEMAS.items() if n.startswith("AiConversion")}
@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_the_model_has_the_same_fields_required_set_and_limits_as_the_contract_schema(name):
    model = getattr(conversion, name)
    want, got = contract_view(CONTRACT[name]), model_view(model.model_json_schema())
    assert got["properties"].keys() == want["properties"].keys(), name
    assert got["required"] == want["required"], name
    for field in want["properties"]:
        assert got["properties"][field] == want["properties"][field], f"{name}.{field}"


def test_the_contract_has_exactly_the_models_this_module_defines():
    assert set(CONTRACT) == {n for n, v in vars(conversion).items() if isinstance(v, type) and v.__module__ == conversion.__name__}


def test_the_contract_reuses_response_meta_instead_of_defining_its_own():
    assert CONTRACT["AiConversionPageResponse"]["properties"]["meta"] == {"$ref": "#/components/schemas/ResponseMeta"}
    assert "ResponseMeta" in SCHEMAS and not [n for n in CONTRACT if "Meta" in n]


def test_the_contracts_request_and_response_examples_validate_against_the_models():
    request = OP["requestBody"]["content"]["application/json"]["examples"]["normal"]["value"]
    conversion.AiConversionPageRequest.model_validate_json(json.dumps(request))
    for example in OP["responses"]["200"]["content"]["application/json"]["examples"].values():
        conversion.AiConversionPageResponse.model_validate_json(json.dumps(example["value"]))
