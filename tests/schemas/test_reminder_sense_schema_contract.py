"""알림 다른 뜻 판정의 요청·응답 모델이 계약(docs 저장소 api/ai-openapi.yaml 의 AiReminderSense* 스키마)과 같은 필드·필수 집합·제한을 갖는가.

계약은 tests/contracts/ai-reminder-sense.json 사본으로 본다 (PyYAML 도 docs 저장소도 없는 CI 에서도 돈다). 사본이 yaml 과 같은지는 test_reminder_sense_contract.py 가 본다.
"""

import json
import re

import pytest

from app.schemas import extract, reminder
from contract_util import contract_view, load, model_view

SPEC = load("ai-reminder-sense.json")
OP = SPEC["paths"]["/reminder/sense-decisions"]["post"]
SCHEMAS = SPEC["components"]["schemas"]
CONTRACT = {n: s for n, s in SCHEMAS.items() if n.startswith("AiReminderSense")}


def closed(node):
    """객체 스키마마다 additionalProperties 가 false 인가 (계약은 모르는 필드를 거절한다고 적었다)."""
    if isinstance(node, dict):
        if node.get("type") == "object":
            assert node.get("additionalProperties") is False, node
        for v in node.values():
            closed(v)
    elif isinstance(node, list):
        for v in node:
            closed(v)


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_the_model_has_the_same_fields_required_set_and_limits_as_the_contract_schema(name):
    model = getattr(reminder, name)
    want, got = contract_view(CONTRACT[name]), model_view(model.model_json_schema())
    assert got["properties"].keys() == want["properties"].keys(), name
    assert got["required"] == want["required"], name
    for field in want["properties"]:
        assert got["properties"][field] == want["properties"][field], f"{name}.{field}"


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_both_sides_reject_unknown_fields(name):
    closed(CONTRACT[name])
    closed(getattr(reminder, name).model_json_schema())


def test_the_contract_has_exactly_the_models_this_module_defines():
    assert set(CONTRACT) == {n for n, v in vars(reminder).items() if isinstance(v, type) and v.__module__ == reminder.__name__}


def test_every_class_this_module_defines_starts_with_the_prefix_the_be_schema_tool_reads():
    """BE 의 스키마 추출 도구는 app/schemas 의 모듈을 이름순으로 읽고 같은 이름이면 처음 나온 클래스를 쓴다. 다른 모듈과 이름이 겹치면 이 모델이 가려진다."""
    from pathlib import Path

    from app.schemas import __path__ as schema_dir
    own = {n for n, v in vars(reminder).items() if isinstance(v, type) and v.__module__ == reminder.__name__}
    assert own and all(n.startswith("AiReminderSense") for n in own)
    for path in Path(schema_dir[0]).glob("*.py"):
        if path.stem != "reminder":
            assert not re.search(r"^class AiReminderSense", path.read_text(encoding="utf-8"), re.M), path.name


def test_the_contract_reuses_response_meta_instead_of_defining_its_own_and_the_model_is_the_same_one():
    assert CONTRACT["AiReminderSenseResponse"]["properties"]["meta"] == {"$ref": "#/components/schemas/ResponseMeta"}
    assert "ResponseMeta" in SCHEMAS and not [n for n in CONTRACT if "Meta" in n]
    assert reminder.ResponseMeta is extract.ResponseMeta
    model = extract.ResponseMeta.model_json_schema()                  # const·null 은 비교 도우미가 보지 않아 필드와 필수 집합만 본다
    assert set(model["properties"]) == set(SCHEMAS["ResponseMeta"]["properties"]) and set(model["required"]) == set(SCHEMAS["ResponseMeta"]["required"])


def field_names(node) -> set:
    names = set()
    if isinstance(node, dict):
        names |= set(node.get("properties", {}))
        for v in node.values():
            names |= field_names(v)
    elif isinstance(node, list):
        for v in node:
            names |= field_names(v)
    return names


def test_the_contract_does_not_reuse_the_analysis_context_and_carries_no_user_or_note_ids():
    """다른 operation 의 Context 에는 사용자 id 가 든다. 이 operation 의 context 는 따로 세 id 만 갖는다."""
    assert set(CONTRACT["AiReminderSenseContext"]["properties"]) == {"runId", "attemptId", "callId"}
    assert CONTRACT["AiReminderSenseRequest"]["properties"]["context"] == {"$ref": "#/components/schemas/AiReminderSenseContext"}
    names = field_names(list(CONTRACT.values())) | field_names([getattr(reminder, n).model_json_schema() for n in CONTRACT])
    assert not {"userId", "noteId", "analysisJobId", "stageExecutionId", "body"} & names


def test_the_contracts_limits_are_the_models_limits():
    from app.services.reminder import sense
    request = reminder.AiReminderSenseRequest.model_json_schema()["properties"]["pairs"]
    pairs = CONTRACT["AiReminderSenseRequest"]["properties"]["pairs"]
    assert (pairs["minItems"], pairs["maxItems"]) == (request["minItems"], request["maxItems"]) == (1, 40) and sense.MAX_PAIRS == 40
    note = CONTRACT["AiReminderSenseNote"]["properties"]
    assert (note["topicName"]["maxLength"], note["title"]["maxLength"], note["sentence"]["maxLength"]) == (400, 400, 600)
    assert sense.SENTENCE_LIMIT == note["sentence"]["maxLength"]
    decisions = CONTRACT["AiReminderSenseResponse"]["properties"]["decisions"]
    assert (decisions["minItems"], decisions["maxItems"]) == (1, 40)


def test_the_contracts_request_and_response_examples_validate_against_the_models():
    request = OP["requestBody"]["content"]["application/json"]["examples"]["normal"]["value"]
    reminder.AiReminderSenseRequest.model_validate_json(json.dumps(request))
    for example in OP["responses"]["200"]["content"]["application/json"]["examples"].values():
        reminder.AiReminderSenseResponse.model_validate_json(json.dumps(example["value"]))
