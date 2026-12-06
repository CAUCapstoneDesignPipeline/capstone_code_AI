"""대응 작성 → 검사를 실제 서비스 코드(app.services.analogy.mapping · verify)로 이어 본다. 모델만 가짜다.

엔드포인트와 그 서비스 사이의 약속(Side 의 글 · quote 안 UTF-16 위치 · 판정 이유 · 항목 순서)이 어긋나면 여기서 깨진다.
"""

import json

import pytest
from fastapi.testclient import TestClient

from test_analogy_api import A_TEXTS, B_TEXTS, BODY_A, BODY_B, DIFF, IDEA, MAP, PATHS, VERIFY, FakeLLM, err, make, map_req, post, verify_req


def written(rows=3, **over):
    body = {"idea": IDEA, "mapping": [{"a_item": f"A{i}", "b_item": f"B{i}", "a_evidence": A_TEXTS[i], "b_evidence": B_TEXTS[i]} for i in range(rows)], "difference": DIFF}
    return json.dumps({"card": {**body, **over}}, ensure_ascii=False)


def checked(*outcomes, idea="pass", difference="pass"):
    return json.dumps({"idea": {"verdict": idea, "reason": "두 문단 모두 같은 발상이다"}, "difference": {"verdict": difference, "reason": "차이가 적혀 있다"},
                       "items": [{"ref": f"m{i}", "verdict": o, "reason": f"항목 {i}의 근거"} for i, o in enumerate(outcomes, 1)]}, ensure_ascii=False)


def test_the_card_from_the_writer_goes_through_the_checker_with_the_writers_stamp():
    write, check = FakeLLM(written(), model="writer-model", tokens=(1000, 300)), FakeLLM(checked("pass", "pass", "pass"), model="checker-model", tokens=(800, 90))
    with TestClient(make(map=write, verify=check)) as c:
        r = post(c, PATHS[MAP], map_req())
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["status"] == "card" and d["droppedItems"] == 0 and d["usage"] == {"inputTokens": 1000, "outputTokens": 300}
        for item, at, bt in zip(d["card"]["items"], A_TEXTS, B_TEXTS):
            for ev, body, text in ((item["aEvidence"], BODY_A, at), (item["bEvidence"], BODY_B, bt)):
                assert body.encode("utf-16-le")[2 * ev["startOffset"]:2 * ev["endOffset"]].decode("utf-16-le") == ev["quote"] == text      # 이모지가 앞에 있어도 노트 기준 UTF-16 위치다
        stamp = {k: v for k, v in d["meta"].items() if k != "durationMs"}
        r2 = post(c, PATHS[VERIFY], verify_req(card=d["card"], generationProvenance=[stamp]))
        assert r2.status_code == 200, r2.text
        v = r2.json()
        assert v["overall"] == "pass" and v["meta"]["model"] == "checker-model" and v["usage"] == {"inputTokens": 800, "outputTokens": 90}
        assert [(i["itemRef"], i["outcome"], i["reason"]) for i in v["itemVerdicts"]] == [("m-1", "pass", "항목 1의 근거"), ("m-2", "pass", "항목 2의 근거"), ("m-3", "pass", "항목 3의 근거")]
        assert v["ideaVerdict"] == {"outcome": "pass", "reason": "두 문단 모두 같은 발상이다"}
        assert write.prompts[0] != check.prompts[0] and A_TEXTS[0] in write.prompts[0] and "운영체제" in write.prompts[0]
        stamp["model"] = "checker-model"                                             # 같은 모델이 쓰고 검사하면 받지 않는다
        assert post(c, PATHS[VERIFY], verify_req(card=d["card"], generationProvenance=[stamp])).status_code == 422


def test_the_checker_can_fail_one_item_and_the_overall_follows():
    with TestClient(make(verify=FakeLLM(checked("pass", "fail", "uncertain"), model="checker-model"))) as c:
        v = post(c, PATHS[VERIFY], verify_req()).json()
    assert v["overall"] == "fail" and [i["outcome"] for i in v["itemVerdicts"]] == ["pass", "fail", "uncertain"]


def test_a_card_with_fewer_than_two_grounded_items_is_none_not_an_error():
    rows = json.loads(written(2))["card"]
    rows["mapping"][1]["a_evidence"] = "문단에 없는 문장이다."                           # 근거 대조에서 버려진다
    with TestClient(make(map=FakeLLM(json.dumps({"card": rows}, ensure_ascii=False)))) as c:
        d = post(c, PATHS[MAP], map_req()).json()
    assert (d["status"], d["card"], d["noneReason"], d["droppedItems"]) == ("none", None, "too_few_items", 1)


@pytest.mark.parametrize("answer", [
    json.dumps({"idea": IDEA}), json.dumps({"card": "없음"}), json.dumps({"card": {"idea": IDEA, "difference": DIFF}}),
    json.dumps({"card": {"idea": IDEA, "mapping": "버스 ↔ CPU", "difference": DIFF}}), json.dumps({"card": {"idea": [IDEA], "mapping": [], "difference": DIFF}}),
])
def test_a_json_object_of_the_wrong_shape_is_none_with_invalid_format_and_usage(answer):
    """계약의 noneReason invalid_format: 모델 출력의 모양이 어긋남. 오류가 아니라 status=none 이고 쓴 토큰도 싣는다."""
    with TestClient(make(map=FakeLLM(answer, tokens=(700, 40)))) as c:
        r = post(c, PATHS[MAP], map_req())
    assert r.status_code == 200, r.text
    d = r.json()
    assert (d["status"], d["card"], d["noneReason"], d["droppedItems"]) == ("none", None, "invalid_format", 0)
    assert d["usage"] == {"inputTokens": 700, "outputTokens": 40} and d["meta"]["profileVersion"] == MAP


def test_the_writer_saying_no_is_none_and_an_output_without_a_json_object_is_502():
    with TestClient(make(map=FakeLLM(json.dumps({"card": None})))) as c:
        d = post(c, PATHS[MAP], map_req()).json()
        assert (d["status"], d["card"], d["noneReason"]) == ("none", None, "declined")
    for text in ("JSON 이 아닌 글", '{"card": {"idea": "끊긴', "[]", "[" * 5000):
        with TestClient(make(map=FakeLLM(text))) as c:
            r = post(c, PATHS[MAP], map_req())
            assert r.status_code == 502 and err(r) == "INVALID_MODEL_OUTPUT", text[:20]
    with TestClient(make(verify=FakeLLM("JSON 이 아닌 글", model="checker-model"))) as c:
        r = post(c, PATHS[VERIFY], verify_req())
        assert r.status_code == 502 and err(r) == "INVALID_MODEL_OUTPUT"
    with TestClient(make(verify=FakeLLM(checked("pass", "pass"), model="checker-model"))) as c:      # 항목 수가 카드와 다르다
        assert err(post(c, PATHS[VERIFY], verify_req())) == "INVALID_MODEL_OUTPUT"


def test_the_checker_may_spell_the_row_names_differently_or_leave_them_out():
    for rows in ([{"ref": f"M-{i}", "verdict": "pass", "reason": f"항목 {i}의 근거"} for i in (2, 3, 1)],
                 [{"verdict": "pass", "reason": f"항목 {i}의 근거"} for i in (1, 2, 3)]):
        answer = json.dumps({"idea": {"verdict": "pass", "reason": "같다"}, "difference": {"verdict": "pass", "reason": "다르다"}, "items": rows}, ensure_ascii=False)
        with TestClient(make(verify=FakeLLM(answer, model="checker-model"))) as c:
            r = post(c, PATHS[VERIFY], verify_req())
        assert r.status_code == 200, r.text
        assert [(i["itemRef"], i["reason"]) for i in r.json()["itemVerdicts"]] == [("m-1", "항목 1의 근거"), ("m-2", "항목 2의 근거"), ("m-3", "항목 3의 근거")]


def test_evidence_written_with_a_single_backslash_keeps_the_whole_word():
    r"""모델이 JSON 에 `\\theta` 대신 `\theta` 를 쓰면 탭 + heta 로 읽힌다. 단어 중간부터 잘린 근거가 응답에 실리지 않는다."""
    from test_analogy_api import DOC_B, NOTE_A, PARA_B, TOPIC_A, note, paragraph_of
    body = ("# 회전 운동\n\n## 각속도\n\n각도 \\theta 가 시간에 따라 변하는 빠르기를 각속도라 한다. 각속도가 크면 같은 시간에 더 많이 돈다.\n"
            "비율 \\frac{d\\theta}{dt} 로 적고, 반지름을 곱하면 접선 방향의 속력이 된다.\n")
    doc = note(NOTE_A, body, "회전 운동", TOPIC_A, "물리")
    para = paragraph_of(NOTE_A, body)
    rows = [{"a_item": "각도", "b_item": "B1", "a_evidence": "@1@", "b_evidence": B_TEXTS[0]}, {"a_item": "변화율", "b_item": "B2", "a_evidence": "@2@", "b_evidence": B_TEXTS[1]}]
    answer = json.dumps({"card": {"idea": IDEA, "mapping": rows, "difference": DIFF}}, ensure_ascii=False)
    answer = answer.replace("@1@", r"\theta 가 시간에 따라 변하는 빠르기를 각속도라 한다.").replace("@2@", r"\frac{d\\theta}{dt} 로 적고")
    assert r'"\theta 가' in answer                                  # 역슬래시 하나: JSON 으로 읽으면 탭이다
    with TestClient(make(map=FakeLLM(answer))) as c:
        r = post(c, PATHS[MAP], map_req(documents=[doc, DOC_B], a=para, b=PARA_B))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["status"] == "card" and d["droppedItems"] == 0
    quotes = [i["aEvidence"]["quote"] for i in d["card"]["items"]]
    assert quotes == [r"\theta 가 시간에 따라 변하는 빠르기를 각속도라 한다.", r"\frac{d\theta}{dt} 로 적고"]
    for i in d["card"]["items"]:
        ev = i["aEvidence"]
        assert body.encode("utf-16-le")[2 * ev["startOffset"]:2 * ev["endOffset"]].decode("utf-16-le") == ev["quote"]
