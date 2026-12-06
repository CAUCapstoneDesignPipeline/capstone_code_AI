"""쪽 이미지 변환의 실제 응답이 내부 계약(docs 저장소 api/ai-openapi.yaml 의 /conversions/pages)과 같은가.

계약은 tests/contracts/ai-conversion-pages.json 사본으로 본다 (PyYAML 도 docs 저장소도 없는 CI 에서도 돈다). 사본이 docs 의 yaml 과 같은지는 yaml 과 docs 가 있을 때만 본다.
계약의 예시 요청이 받아들여지고, 예시 응답과 같은 값을 내는지(모델이 같은 글을 썼다면), 오류 응답이 계약의 오류 형식과 상태를 따르는지,
계약이 적은 한도가 코드의 한도와 같은지 본다.
"""

import copy

import pytest
from fastapi.testclient import TestClient

from app.core.config import CONVERSION_MAX_BODY_BYTES, MAX_BODY_BYTES, REQUEST_TIMEOUT_S
from app.services.conversion import handwriting, image
from app.services.llm import LLMError
from contract_util import OP, SCHEMAS, SPEC, conforms, ref
from conversion_util import FakeImageLLM, body, make, png, post


def example(kind="requestBody", name="normal"):
    if kind == "requestBody":
        return copy.deepcopy(OP["requestBody"]["content"]["application/json"]["examples"][name]["value"])
    return copy.deepcopy(OP["responses"]["200"]["content"]["application/json"]["examples"][name]["value"])


def response_schema():
    return OP["responses"]["200"]["content"]["application/json"]["schema"]


def test_operation_id_path_headers_and_limits_match_the_contract():
    paths = make(FakeImageLLM()).openapi()["paths"]
    assert paths["/internal/v1/conversions/pages"]["post"]["operationId"] == OP["operationId"] == "convertPageImage"
    assert {ref(p["$ref"])["name"] for p in OP["parameters"]} == {"X-Request-Id", "X-Attempt-Id", "Idempotency-Key", "X-Input-SHA256", "traceparent"}
    assert OP["x-request-body-max-bytes"] == CONVERSION_MAX_BODY_BYTES == 6 * 1024 * 1024 and MAX_BODY_BYTES == 2 * 1024 * 1024   # 이 경로만 6 MiB
    assert OP["x-call-timeout-seconds"] == 120 and REQUEST_TIMEOUT_S == 115 < OP["x-call-timeout-seconds"]


def test_the_contracts_own_examples_conform_to_their_schemas():
    conforms(OP["requestBody"]["content"]["application/json"]["schema"], example())
    for name, ex in OP["responses"]["200"]["content"]["application/json"]["examples"].items():
        conforms(response_schema(), ex["value"], name)


def test_the_example_request_is_accepted_and_the_answer_has_the_example_responses_values():
    want = example("response")
    llm = FakeImageLLM({"markdown": want["markdown"], "unreadable": want["unreadable"]}, provider=want["meta"]["provider"], model=want["meta"]["model"],
                       usage=(want["usage"]["inputTokens"], want["usage"]["outputTokens"]))
    with TestClient(make(llm)) as c:
        r = post(c, example())
    assert r.status_code == 200, r.text
    d = r.json()
    conforms(response_schema(), d)
    assert (d["context"], d["route"], d["markdown"], d["unreadable"], d["usage"]) == (want["context"], want["route"], want["markdown"], want["unreadable"], want["usage"])
    assert set(d["meta"]) == set(want["meta"]) and set(d) == set(want)
    assert {k: d["meta"][k] for k in ("profileVersion", "provider", "model", "promptVersion", "schemaVersion", "preprocessingVersion")} == \
        {k: want["meta"][k] for k in ("profileVersion", "provider", "model", "promptVersion", "schemaVersion", "preprocessingVersion")}


def test_the_empty_page_example_is_an_ordinary_200():
    want = example("response", "empty")
    with TestClient(make(FakeImageLLM({"markdown": "", "unreadable": []}, usage=None))) as c:
        r = post(c, example())
    d = r.json()
    conforms(response_schema(), d)
    assert d["markdown"] == want["markdown"] == "" and d["unreadable"] == want["unreadable"] == [] and "usage" not in d and "usage" not in want


def test_the_answer_without_usage_still_conforms():
    with TestClient(make(FakeImageLLM(usage=None))) as c:
        d = post(c).json()
    conforms(response_schema(), d)
    assert "usage" not in d


def conforms_to_the_declared_error(status, response):
    """계약이 그 상태에 적은 오류 형식(alternatives 가 있으면 그 가운데 하나)과 const(코드·문구·retryable)까지 같은가."""
    conforms(ref(OP["responses"][str(status)]["$ref"])["content"]["application/json"]["schema"], response.json())
    assert response.json()["error"]["requestId"] == response.headers["X-Request-Id"]


def busy_response():
    import asyncio
    app = make(FakeImageLLM(), max_inflight=1)
    with TestClient(app) as c:
        asyncio.run(app.state.inflight.acquire())
        return post(c)


def timeout_response(monkeypatch):
    monkeypatch.setattr("app.api.v1.reasoning.REQUEST_TIMEOUT_S", 0.2)
    with TestClient(make(FakeImageLLM(delay=1.0))) as c:
        return post(c)


def with_model(reply, **kw):
    with TestClient(make(FakeImageLLM(reply, **kw))) as c:
        return post(c)


@pytest.mark.parametrize("status, name, make_response", [
    (400, "bad route", lambda mp: _post(body(route="scan"))),
    (400, "bad image", lambda mp: _post(body(b"not an image"))),
    (401, "token", lambda mp: _post(Authorization="Bearer wrong")),
    (409, "hash", lambda mp: _post(**{"X-Input-SHA256": "0" * 64})),
    (409, "attempt", lambda mp: _post(**{"X-Attempt-Id": "00000000-0000-4000-8000-0000000000ff"})),
    (413, "edge", lambda mp: _post(body(png(9000, 16)))),
    (415, "content type", lambda mp: _post(**{"Content-Type": "text/plain"})),
    (429, "no slot", lambda mp: busy_response()),
    (502, "bad schema", lambda mp: with_model({"markdown": 1, "unreadable": []})),
    (502, "refusal", lambda mp: with_model(LLMError("refusal"))),
    (502, "provider", lambda mp: with_model(LLMError("provider"))),
    (502, "too long", lambda mp: with_model({"markdown": "가" * 50001, "unreadable": []})),
    (503, "off", lambda mp: _post(on=False)),
    (503, "auth", lambda mp: with_model(LLMError("auth"))),
    (504, "time limit", lambda mp: timeout_response(mp)),
    (504, "provider timeout", lambda mp: with_model(LLMError("timeout"))),
])
def test_error_answers_use_the_contracts_error_shape_status_and_codes(status, name, make_response, monkeypatch):
    r = make_response(monkeypatch)
    assert r.status_code == status, (name, r.text)
    conforms_to_the_declared_error(status, r)


def _post(payload=None, on=True, **headers):
    with TestClient(make(FakeImageLLM(), on=on)) as c:
        return post(c, payload, **headers)


def test_every_status_this_operation_answers_with_is_declared_in_the_contract():
    declared = {int(s) for s in OP["responses"]}
    assert {200, 400, 401, 409, 413, 415, 429, 502, 503, 504} <= declared
    produced = {400, 401, 409, 413, 415, 429, 502, 503, 504}
    assert produced <= declared


def test_the_limits_in_the_contract_are_the_codes_limits():
    props = SCHEMAS["AiConversionPageImage"]["properties"]["data"]
    assert props["maxLength"] == 5592408 == -(-image.MAX_BYTES // 3) * 4 and props["pattern"] == "^[A-Za-z0-9+/]+={0,2}$"
    assert (image.MAX_BYTES, image.MAX_PIXELS, image.MAX_SIDE, image.MIN_SIDE) == (4194304, 6250000, 8192, 16)
    description = SCHEMAS["AiConversionPageImage"]["description"] + OP["description"]
    for text in ("4,194,304", "6,250,000", "8,192", "16~8,192"):
        assert text in description
    page = SCHEMAS["AiConversionPageContext"]["properties"]["page"]
    assert (page["minimum"], page["maximum"]) == (1, 60)
    r = SCHEMAS["AiConversionPageResponse"]["properties"]
    assert (r["markdown"]["maxLength"], r["unreadable"]["maxItems"]) == (handwriting.MAX_MARKDOWN, handwriting.MAX_UNREADABLE) == (50000, 200)
    u = SCHEMAS["AiConversionUnreadable"]["properties"]
    assert (u["reason"]["maxLength"], u["hint"]["maxLength"]) == (handwriting.MAX_REASON, handwriting.MAX_HINT) == (40, 200)
    assert (r["engineRevision"]["maxLength"], r["engineRevision"]["pattern"]) == (120, "^[A-Za-z0-9._:@+-]+$")


def test_the_example_request_uses_a_png_that_the_checks_accept():
    from app.services.conversion.image import inspect_image
    ex = example()["image"]
    img = inspect_image(ex["data"], ex["mediaType"])
    assert (img.width, img.height) == (16, 16)


def test_the_contract_copy_is_the_docs_yaml_for_this_operation():
    """사본(tests/contracts/ai-conversion-pages.json)이 docs 저장소의 yaml 과 같다. yaml 이나 docs 가 없으면 건너뛴다. 다르면 extract_conversion_contract.py 로 다시 뽑는다."""
    yaml = pytest.importorskip("yaml")
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    found = [Path(c) for c in (os.environ.get("AI_CONTRACT_YAML"), root.parent / "docs/api/ai-openapi.yaml", root.parent / "capstone_docs/api/ai-openapi.yaml") if c and Path(c).exists()]
    if not found:
        pytest.skip("계약 파일(api/ai-openapi.yaml)이 없다")
    spec = yaml.safe_load(found[0].read_text(encoding="utf-8"))
    if "/conversions/pages" not in spec["paths"]:
        pytest.skip("계약 파일에 /conversions/pages 가 없다")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contracts"))
    from extract_conversion_contract import extract
    assert extract(spec) == SPEC
