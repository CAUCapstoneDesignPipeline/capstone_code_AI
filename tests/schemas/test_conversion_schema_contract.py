"""쪽 이미지 변환의 요청·응답 모델이 계약(docs 저장소 api/ai-openapi.yaml 의 AiConversion* 스키마)과 같은 필드·필수 집합·제한을 갖는가.

계약 파일이나 PyYAML 이 없으면 건너뛴다 (CI 에는 둘 다 없다). 계약 파일이 필요 없는 시험은 test_conversion.py 에 있다.
"""

import json
import os
from pathlib import Path

import pytest

from app.schemas import conversion

ROOT = Path(__file__).resolve().parents[2]


def _find() -> Path | None:
    for c in (os.environ.get("AI_CONTRACT_YAML"), ROOT.parent / "docs/api/ai-openapi.yaml", ROOT.parent / "capstone_docs/api/ai-openapi.yaml"):
        if c and Path(c).exists():
            return Path(c)
    return None


yaml = pytest.importorskip("yaml")
SPEC = yaml.safe_load(_find().read_text(encoding="utf-8")) if _find() else None
CONTRACT = {n: s for n, s in SPEC["components"]["schemas"].items() if n.startswith("AiConversion")} if SPEC else {}
needs_contract = pytest.mark.skipif(not CONTRACT, reason="계약 파일(api/ai-openapi.yaml 의 AiConversion*)이 없다")
SHAPE = ("minLength", "maxLength", "minimum", "maximum", "minItems", "maxItems", "pattern")
UUID_PATTERN = r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"      # 계약의 format: uuid 를 모델은 이 pattern 으로 검사한다


def contract_view(node):
    """계약 노드 → 비교용 모양. 다른 스키마를 가리키는 $ref 는 이름만 남긴다."""
    if "$ref" in node:
        return {"ref": node["$ref"].rsplit("/", 1)[1]}
    out = {"type": node.get("type")}
    if "enum" in node:
        out["enum"] = set(node["enum"])
    for k in SHAPE:
        if k in node:
            out[k] = node[k]
    if node.get("format") == "uuid":
        out["format"] = "uuid"
    if "items" in node:
        out["items"] = contract_view(node["items"])
    if "properties" in node:
        out["properties"] = {k: contract_view(v) for k, v in node["properties"].items()}
        out["required"] = set(node.get("required", []))
    return out


def model_view(node):
    if "$ref" in node:
        return {"ref": node["$ref"].rsplit("/", 1)[1]}
    if "anyOf" in node:                                                       # 없을 수 있는 칸(usage)은 기본값 null 이다
        live = [n for n in node["anyOf"] if n.get("type") != "null"]
        assert len(live) == 1 and len(node["anyOf"]) == 2
        return model_view(live[0])
    out = {"type": node["type"]}
    if "enum" in node:
        out["enum"] = set(node["enum"])
    if "const" in node:
        out["enum"] = {node["const"]}
    for k in SHAPE:
        if k in node:
            out[k] = node[k]
    if out.pop("pattern", None) == UUID_PATTERN:
        out["format"] = "uuid"
    elif "pattern" in node:
        out["pattern"] = node["pattern"]
    if "items" in node:
        out["items"] = model_view(node["items"])
    if "properties" in node:
        out["properties"] = {k: model_view(v) for k, v in node["properties"].items()}
        out["required"] = set(node.get("required", []))
    return out


@needs_contract
@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_the_model_has_the_same_fields_required_set_and_limits_as_the_contract_schema(name):
    model = getattr(conversion, name)
    want, got = contract_view(CONTRACT[name]), model_view(model.model_json_schema())
    assert got["properties"].keys() == want["properties"].keys(), name
    assert got["required"] == want["required"], name
    for field in want["properties"]:
        assert got["properties"][field] == want["properties"][field], f"{name}.{field}"


@needs_contract
def test_the_contract_has_exactly_the_models_this_module_defines():
    assert set(CONTRACT) == {n for n, v in vars(conversion).items() if isinstance(v, type) and v.__module__ == conversion.__name__}


@needs_contract
def test_the_contract_reuses_response_meta_instead_of_defining_its_own():
    assert CONTRACT["AiConversionPageResponse"]["properties"]["meta"] == {"$ref": "#/components/schemas/ResponseMeta"}
    assert "ResponseMeta" in SPEC["components"]["schemas"] and not [n for n in CONTRACT if "Meta" in n]


@needs_contract
def test_the_contracts_request_and_response_examples_validate_against_the_models():
    op = SPEC["paths"]["/conversions/pages"]["post"]
    request = op["requestBody"]["content"]["application/json"]["examples"]["normal"]["value"]
    conversion.AiConversionPageRequest.model_validate_json(json.dumps(request))
    for example in op["responses"]["200"]["content"]["application/json"]["examples"].values():
        conversion.AiConversionPageResponse.model_validate_json(json.dumps(example["value"]))
