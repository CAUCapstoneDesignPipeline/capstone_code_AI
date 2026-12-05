"""비슷한 개념 추천의 요청·응답 모델이 계약(docs 저장소 api/ai-openapi.yaml 의 AiAnalogy* 스키마)과 같은 필드·필수 집합·제한을 갖는가.

계약 파일이나 PyYAML 이 없으면 건너뛴다 (CI 에는 둘 다 없다). 계약 파일이 필요 없는 시험은 test_analogy.py 에 있다.
"""

import json
import os
from pathlib import Path

import pytest

from app.schemas import analogy
from app.schemas.analogy import AnalogyHypothesesRequest, AnalogyMappingRequest, AnalogyRankingsRequest, AnalogyVerifyRequest

from test_analogy import REQUESTS_AND_RESPONSES, models_of

ROOT = Path(__file__).resolve().parents[2]


def _find() -> Path | None:
    for c in (os.environ.get("AI_CONTRACT_YAML"), ROOT.parent / "docs/api/ai-openapi.yaml", ROOT.parent / "capstone_docs/api/ai-openapi.yaml"):
        if c and Path(c).exists():
            return Path(c)
    return None


yaml = pytest.importorskip("yaml")
SPEC = yaml.safe_load(_find().read_text(encoding="utf-8")) if _find() else None
CONTRACT = {n: s for n, s in SPEC["components"]["schemas"].items() if n.startswith("AiAnalogy")} if SPEC else {}
needs_contract = pytest.mark.skipif(not CONTRACT, reason="계약 파일(api/ai-openapi.yaml 의 AiAnalogy*)이 없다")
SHAPE = ("minLength", "maxLength", "minimum", "maximum", "minItems", "maxItems")


def contract_view(node, defs=SPEC["components"]["schemas"] if SPEC else {}):
    """계약 노드 → 비교용 모양. 다른 모델을 가리키는 $ref 는 이름만 남긴다. null 허용은 따로 표시한다."""
    if "$ref" in node:
        name = node["$ref"].rsplit("/", 1)[1]
        return {"ref": name[2:] if name.startswith("AiAnalogy") else name}
    for key in ("oneOf", "anyOf"):
        if key in node:
            live = [n for n in node[key] if n.get("type") != "null"]
            assert len(live) == 1
            return {**contract_view(live[0]), "nullable": True}
    out, types = {}, node.get("type")
    if isinstance(types, list):
        out["nullable"] = "null" in types
        types = [t for t in types if t != "null"][0]
    out["type"] = types
    if "enum" in node:
        out["enum"] = {v for v in node["enum"] if v is not None}
    for k in SHAPE:
        if k in node:
            out[k] = node[k]
    if "items" in node:
        out["items"] = contract_view(node["items"])
    if "properties" in node:
        out["properties"] = {k: contract_view(v) for k, v in node["properties"].items()}
        out["required"] = set(node.get("required", []))
    return out


def model_view(node, root):
    if "$ref" in node:
        name = node["$ref"].rsplit("/", 1)[1]
        if name.startswith("Analogy") and f"Ai{name}" not in CONTRACT:        # 계약에서는 이름 없이 그 자리에 쓴 객체 (excluded)
            return model_view(root["$defs"][name], root)
        return {"ref": name}
    if "anyOf" in node:
        live = [n for n in node["anyOf"] if n.get("type") != "null"]
        assert len(live) == 1 and len(node["anyOf"]) == 2
        return {**model_view(live[0], root), "nullable": True}
    out = {"type": node["type"]}
    if "enum" in node:
        out["enum"] = set(node["enum"])
    if "const" in node:
        out["enum"] = {node["const"]}
    for k in SHAPE:
        if k in node:
            out[k] = node[k]
    if "items" in node:
        out["items"] = model_view(node["items"], root)
    if "properties" in node:
        out["properties"] = {k: model_view(v, root) for k, v in node["properties"].items()}
        out["required"] = set(node.get("required", []))
    return out


def comparable(view):
    """같은 뜻의 다른 표기를 맞춘다: 계약의 null 허용 문자열 enum 과 모델의 anyOf, 필수가 아닌 칸의 null 표시."""
    view = dict(view)
    if view.get("nullable"):
        view["nullable"] = True
    for k in ("items",):
        if k in view:
            view[k] = comparable(view[k])
    if "properties" in view:
        view["properties"] = {k: comparable(v) for k, v in view["properties"].items()}
    return view


@needs_contract
@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_the_model_has_the_same_fields_required_set_and_limits_as_the_contract_schema(name):
    model = getattr(analogy, name[2:])
    want = contract_view(CONTRACT[name])
    got = model_view(model.model_json_schema(), model.model_json_schema())
    assert got["properties"].keys() == want["properties"].keys(), name
    assert got["required"] == want["required"], name
    for field in want["properties"]:
        w, g = comparable(want["properties"][field]), comparable(got["properties"][field])
        if field not in want["required"]:
            g.pop("nullable", None)                                       # 없을 수 있는 칸(usage)은 기본값 null 이지만 응답에서는 칸을 뺀다
            w.pop("nullable", None)
        if "ref" in w or "ref" in g:
            assert w.get("ref") == g.get("ref") and w.get("nullable", False) == g.get("nullable", False), f"{name}.{field}"
            continue
        assert g == w, f"{name}.{field}"


@needs_contract
def test_the_contract_has_exactly_the_models_this_module_defines():
    assert {n[2:] for n in CONTRACT} >= set(REQUESTS_AND_RESPONSES)
    assert {n[2:] for n in CONTRACT} | {"AnalogyExcluded"} == set(models_of(analogy))        # 계약의 excluded 는 이름 없는 객체다


@needs_contract
def test_the_contracts_request_examples_validate_against_the_models():
    for path, req in (("/analogy/paragraphs", analogy.AnalogySegmentRequest), ("/analogy/hypotheses", AnalogyHypothesesRequest),
                      ("/analogy/rankings", AnalogyRankingsRequest), ("/analogy/mappings", AnalogyMappingRequest),
                      ("/verifications/analogies", AnalogyVerifyRequest)):
        example = SPEC["paths"][path]["post"]["requestBody"]["content"]["application/json"]["examples"]["normal"]["value"]
        req.model_validate_json(json.dumps(example))
