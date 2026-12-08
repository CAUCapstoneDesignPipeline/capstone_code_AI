"""계약 사본(tests/contracts/*.json)을 읽고 값이 계약 스키마에 맞는지 보는 도우미. PyYAML 도 docs 저장소도 필요 없다.

SPEC·OP·SCHEMAS 는 쪽 이미지 변환의 사본(ai-conversion-pages.json)이다. 다른 사본은 load 로 읽고 ref·conforms 에 spec= 으로 넘긴다.

jsonschema 에 기대지 않고 필요한 만큼(type·required·properties·additionalProperties·enum·const·길이·개수·pattern·oneOf·$ref)만 직접 검사한다.
"""

import json
import re
from pathlib import Path

CONTRACTS = Path(__file__).parent / "contracts"


def load(name: str) -> dict:
    return json.loads((CONTRACTS / name).read_text(encoding="utf-8"))


SPEC = load("ai-conversion-pages.json")
OP = SPEC["paths"]["/conversions/pages"]["post"]
SCHEMAS = SPEC["components"]["schemas"]


def ref(r, spec=SPEC):
    node = spec
    for k in r[2:].split("/"):
        node = node[k]
    return node


def conforms(schema, value, where="$", spec=SPEC):
    """계약 스키마 하나에 값이 맞는지. 어긋나면 AssertionError (어디가 어떻게)."""
    if "$ref" in schema:
        return conforms(ref(schema["$ref"], spec), value, where, spec)
    if "oneOf" in schema:
        errors = []
        for alt in schema["oneOf"]:
            try:
                return conforms(alt, value, where, spec)
            except AssertionError as e:
                errors.append(str(e))
        raise AssertionError(f"{where}: no alternative fits: {errors}")
    t = schema.get("type")
    types = t if isinstance(t, list) else [t] if t else []
    py = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict, "null": type(None)}
    if types:
        assert any(isinstance(value, py[x]) and not (x in ("integer", "number") and isinstance(value, bool)) for x in types), f"{where}: type {types} <- {value!r:.60}"
    if "enum" in schema:
        assert value in schema["enum"], f"{where}: {value!r} not in {schema['enum']}"
    if "const" in schema:
        assert value == schema["const"], f"{where}: {value!r} != const {schema['const']!r}"
    if isinstance(value, str):
        assert len(value) >= schema.get("minLength", 0) and len(value) <= schema.get("maxLength", 10**9), f"{where}: length {len(value)}"
        if "pattern" in schema:
            assert re.search(schema["pattern"], value), f"{where}: pattern"
        if schema.get("format") == "uuid":
            assert re.fullmatch(r"[0-9a-fA-F-]{36}", value), f"{where}: uuid"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        assert value >= schema.get("minimum", float("-inf")), f"{where}: minimum"
        assert value <= schema.get("maximum", float("inf")), f"{where}: maximum"
    if isinstance(value, list):
        assert schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 10**9), f"{where}: items {len(value)}"
        for i, v in enumerate(value):
            conforms(schema.get("items", {}), v, f"{where}[{i}]", spec)
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            assert k in value, f"{where}: missing {k}"
        if schema.get("additionalProperties") is False:
            assert set(value) <= set(props), f"{where}: unexpected {sorted(set(value) - set(props))}"
        for k, v in value.items():
            if k in props:
                conforms(props[k], v, f"{where}.{k}", spec)
    return True


# 스키마 모양 비교 (모델의 JSON 스키마 ↔ 계약 스키마): 필드, 필수 집합, 길이·개수·범위·pattern 만 본다. 설명 문구는 보지 않는다.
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
