"""대응 작성 → 검사를 실제 서비스 코드(app.services.analogy.mapping · verify)로 이어 본다. 모델만 가짜다.

엔드포인트와 그 서비스 사이의 약속(Side 의 글 · quote 안 UTF-16 위치 · 판정 이유 · 항목 순서)이 어긋나면 여기서 깨진다.
"""

import json

import pytest
from fastapi.testclient import TestClient

from test_analogy_api import A_TEXTS, B_TEXTS, BODY_A, BODY_B, DIFF, IDEA, MAP, PATHS, VERIFY, FakeLLM, err, make, map_req, post, verify_req

pytest.importorskip("app.services.analogy.mapping")           # 다른 작업자의 파일이 없으면 건너뛴다
pytest.importorskip("app.services.analogy.verify")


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


def test_the_writer_saying_no_is_none_and_a_broken_output_is_502():
    with TestClient(make(map=FakeLLM(json.dumps({"card": None})))) as c:
        d = post(c, PATHS[MAP], map_req()).json()
        assert (d["status"], d["card"], d["noneReason"]) == ("none", None, "declined")
    with TestClient(make(map=FakeLLM("JSON 이 아닌 글"))) as c:
        r = post(c, PATHS[MAP], map_req())
        assert r.status_code == 502 and err(r) == "INVALID_MODEL_OUTPUT"
    with TestClient(make(verify=FakeLLM("JSON 이 아닌 글", model="checker-model"))) as c:
        r = post(c, PATHS[VERIFY], verify_req())
        assert r.status_code == 502 and err(r) == "INVALID_MODEL_OUTPUT"
    with TestClient(make(verify=FakeLLM(checked("pass", "pass"), model="checker-model"))) as c:      # 항목 수가 카드와 다르다
        assert err(post(c, PATHS[VERIFY], verify_req())) == "INVALID_MODEL_OUTPUT"
