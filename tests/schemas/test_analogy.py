"""비슷한 개념 추천의 요청·응답 모델: 이름 규칙(BE 스키마 내보내기와 겹치지 않는다), 쓰는 스키마 키워드, 계약(ai-openapi.yaml)과 같은 필드·제한."""

import importlib
import inspect
import os
import pkgutil
from pathlib import Path

import pydantic
import pytest

import app.schemas as schemas_package
from app.schemas import analogy
from app.schemas.analogy import (AnalogyCandidate, AnalogyCard, AnalogyEvidence, AnalogyHypothesesRequest, AnalogyMappingRequest,
                                 AnalogyParagraph, AnalogyRankingsRequest, AnalogyUsage, AnalogyVerifyRequest)

ROOT = Path(__file__).resolve().parents[2]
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


# ---- 계약과 같은가 ----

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
        req.model_validate_json(__import__("json").dumps(example))
