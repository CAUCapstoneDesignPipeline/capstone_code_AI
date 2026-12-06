"""쪽 이미지 변환의 계약 사본(tests/contracts/ai-conversion-pages.json)을 읽고 값이 계약 스키마에 맞는지 보는 도우미. PyYAML 도 docs 저장소도 필요 없다.

jsonschema 에 기대지 않고 필요한 만큼(type·required·properties·additionalProperties·enum·const·길이·개수·pattern·oneOf·$ref)만 직접 검사한다.
"""

import json
import re
from pathlib import Path

COPY = Path(__file__).parent / "contracts" / "ai-conversion-pages.json"
SPEC = json.loads(COPY.read_text(encoding="utf-8"))
OP = SPEC["paths"]["/conversions/pages"]["post"]
SCHEMAS = SPEC["components"]["schemas"]


def ref(r):
    node = SPEC
    for k in r[2:].split("/"):
        node = node[k]
    return node


def conforms(schema, value, where="$"):
    """계약 스키마 하나에 값이 맞는지. 어긋나면 AssertionError (어디가 어떻게)."""
    if "$ref" in schema:
        return conforms(ref(schema["$ref"]), value, where)
    if "oneOf" in schema:
        errors = []
        for alt in schema["oneOf"]:
            try:
                return conforms(alt, value, where)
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
            conforms(schema.get("items", {}), v, f"{where}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            assert k in value, f"{where}: missing {k}"
        if schema.get("additionalProperties") is False:
            assert set(value) <= set(props), f"{where}: unexpected {sorted(set(value) - set(props))}"
        for k, v in value.items():
            if k in props:
                conforms(props[k], v, f"{where}.{k}")
    return True
