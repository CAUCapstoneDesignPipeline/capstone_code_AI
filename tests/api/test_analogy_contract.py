"""비슷한 개념 추천의 실제 응답이 내부 계약(docs 저장소 api/ai-openapi.yaml 의 다섯 경로)과 같은가. 계약 파일이 없으면 건너뛴다.

계약 파일 위치와 스키마 검사기는 챗봇 계약 시험의 것을 쓴다. 계약의 예시 요청이 받아들여지고, 예시 응답과 같은 값을 내는지(모델이 같은 글을 썼다면) 본다.
"""

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("yaml")

from test_analogy_api import HYPOTHESES, MAP, PATHS, RANK, SEGMENT, VERIFY, FakeLLM, analogy_modules, make, post  # noqa: F401  (analogy_modules 는 fixture)
from test_chat_contract import SPEC, conforms, ref

from app.core.config import Settings
from app.main import create_app

pytestmark = pytest.mark.skipif(not SPEC or "/analogy/paragraphs" not in SPEC["paths"], reason="계약 파일(api/ai-openapi.yaml 의 /analogy/*)이 없다")

CONTRACT_PATHS = {SEGMENT: "/analogy/paragraphs", HYPOTHESES: "/analogy/hypotheses", RANK: "/analogy/rankings", MAP: "/analogy/mappings", VERIFY: "/verifications/analogies"}
OPS = {p: SPEC["paths"][c]["post"] for p, c in CONTRACT_PATHS.items()} if SPEC and "/analogy/paragraphs" in SPEC["paths"] else {}


def example(profile, kind="requestBody"):
    op = OPS[profile]
    if kind == "requestBody":
        return copy.deepcopy(op["requestBody"]["content"]["application/json"]["examples"]["normal"]["value"])
    return copy.deepcopy(op["responses"]["200"]["content"]["application/json"]["examples"]["normal"]["value"])


def own(profile):
    """계약 예시 요청. profileVersion 은 fixture 이름이라 우리 profile 로 바꾼다."""
    return {**example(profile), "profileVersion": profile}


def response_schema(profile):
    return OPS[profile]["responses"]["200"]["content"]["application/json"]["schema"]


def test_operation_ids_headers_and_paths_match_the_contract():
    paths = create_app(Settings(service_token="t", concept_idf=Path("none.json"))).openapi()["paths"]
    for profile, op in OPS.items():
        ai = paths["/internal/v1" + CONTRACT_PATHS[profile]]["post"]
        assert ai["operationId"] == op["operationId"], profile
        assert {ref(p["$ref"])["name"] for p in op["parameters"]} >= {"X-Request-Id", "X-Attempt-Id", "Idempotency-Key", "X-Input-SHA256"}
    assert {op["operationId"] for op in OPS.values()} == {"segmentNoteParagraphs", "generateAnalogHypotheses", "rankAnalogCandidates", "generateAnalogyMapping", "verifyAnalogyMapping"}


def test_the_contracts_own_examples_conform_to_their_schemas():
    for profile, op in OPS.items():
        conforms(op["requestBody"]["content"]["application/json"]["schema"], example(profile))
        for name, ex in op["responses"]["200"]["content"]["application/json"]["examples"].items():
            conforms(response_schema(profile), ex["value"], name)


def test_segment_gives_the_contracts_example_response():
    want = example(SEGMENT, "response")
    with TestClient(make()) as c:
        r = post(c, PATHS[SEGMENT], own(SEGMENT))
    assert r.status_code == 200, r.text
    d = r.json()
    conforms(response_schema(SEGMENT), d)
    assert d["paragraphs"] == want["paragraphs"] and d["excluded"] == want["excluded"] and d["context"] == want["context"]
    assert set(d["meta"]) == set(want["meta"])


def test_hypotheses_and_rankings_accept_the_example_and_answer_in_its_shape():
    want = example(HYPOTHESES, "response")["hypotheses"]
    with TestClient(make(hypotheses=FakeLLM(json.dumps({"summary": want[0]["summary"], "analogs": want[0]["analogs"]}, ensure_ascii=False)))) as c:
        r = post(c, PATHS[HYPOTHESES], own(HYPOTHESES))
    assert r.status_code == 200, r.text
    conforms(response_schema(HYPOTHESES), r.json())
    assert r.json()["hypotheses"] == want

    want = example(RANK, "response")["rankings"]
    with TestClient(make(rank=FakeLLM(json.dumps({"ranked": want[0]["ranked"]})))) as c:
        r = post(c, PATHS[RANK], own(RANK))
    assert r.status_code == 200, r.text
    conforms(response_schema(RANK), r.json())
    assert r.json()["rankings"] == want


def test_mapping_gives_the_contracts_example_card_and_the_none_example(analogy_modules):
    mapping, _ = analogy_modules
    req, want = own(MAP), example(MAP, "response")

    def relative(ev, para):
        return mapping.Evidence(ev["startOffset"] - para["startOffset"], ev["endOffset"] - para["startOffset"], ev["quote"])

    items = tuple(mapping.MappingItem(i["aItem"], i["bItem"], relative(i["aEvidence"], req["a"]), relative(i["bEvidence"], req["b"])) for i in want["card"]["items"])
    mapping.write_card = lambda complete, x, y: (complete("p"), mapping.MappingOutcome(mapping.Card(want["card"]["idea"], items, want["card"]["difference"]), None, want["droppedItems"]))[1]
    with TestClient(make(map=FakeLLM(tokens=(want["usage"]["inputTokens"], want["usage"]["outputTokens"])))) as c:
        r = post(c, PATHS[MAP], req)
        assert r.status_code == 200, r.text
        d = r.json()
        conforms(response_schema(MAP), d)
        assert (d["status"], d["card"], d["noneReason"], d["droppedItems"], d["usage"]) == (want["status"], want["card"], None, want["droppedItems"], want["usage"])
        none = OPS[MAP]["responses"]["200"]["content"]["application/json"]["examples"].get("none")
        if none:
            mapping.write_card = lambda complete, x, y: mapping.MappingOutcome(None, none["value"]["noneReason"], none["value"]["droppedItems"])
            r = post(c, PATHS[MAP], req)
            conforms(response_schema(MAP), r.json())
            assert (r.json()["status"], r.json()["card"], r.json()["noneReason"]) == ("none", None, none["value"]["noneReason"])


def test_verify_accepts_the_example_and_answers_in_its_shape(analogy_modules):
    _, verify = analogy_modules
    req, want = own(VERIFY), example(VERIFY, "response")
    verify.verify_card = lambda complete, a, b, card: (complete("p"), verify.VerifyOutcome(
        want["overall"], want["ideaVerdict"]["outcome"], want["differenceVerdict"]["outcome"], tuple(v["outcome"] for v in want["itemVerdicts"]),
        want["ideaVerdict"]["reason"], want["differenceVerdict"]["reason"], tuple(v["reason"] for v in want["itemVerdicts"])))[1]
    with TestClient(make(verify=FakeLLM(model=want["meta"]["model"], tokens=(want["usage"]["inputTokens"], want["usage"]["outputTokens"])))) as c:
        r = post(c, PATHS[VERIFY], req)
    assert r.status_code == 200, r.text
    d = r.json()
    conforms(response_schema(VERIFY), d)
    assert {k: d[k] for k in ("overall", "ideaVerdict", "differenceVerdict", "itemVerdicts", "usage")} == {k: want[k] for k in ("overall", "ideaVerdict", "differenceVerdict", "itemVerdicts", "usage")}


def test_every_error_the_endpoints_give_has_the_contracts_error_shape():
    with TestClient(make(analogy=False)) as c:
        for profile in OPS:
            r = post(c, PATHS[profile], own(profile))
            assert r.status_code == 503
            assert set(r.json()["error"]) >= {"code", "message", "retryable", "requestId"}
