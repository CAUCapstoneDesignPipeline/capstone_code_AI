"""비슷한 개념 추천의 검사: 판정 값 검증, 항목 수·이름 대조, 전체 판정 강제, 지시문 (가짜 complete)."""

import json

import pytest

from app.services.analogy import prompts
from app.services.analogy.mapping import Card, Evidence, MappingItem, Side
from app.services.analogy.verify import VerifyOutcome, overall_of, verify_card, verify_prompt

A_QUOTE = "여러 노드가 버스 하나를 함께 쓴다.\n그래서 프레임 길이를 1500바이트로 제한한다."
B_QUOTE = "FCFS에서는 먼저 온 프로세스가 끝날 때까지 CPU를 쓴다.\nRound Robin은 time quantum이 끝나면 프로세스를 선점한다."
A = Side("네트워크", ("이더넷 🧵", "프레임 길이 상한"), A_QUOTE)
B = Side("운영체제", ("CPU 스케줄링",), B_QUOTE)


def item(a_item, b_item, a_text, b_text) -> MappingItem:
    sa, sb = A_QUOTE.index(a_text), B_QUOTE.index(b_text)
    return MappingItem(a_item, b_item, Evidence(sa, sa + len(a_text), a_text), Evidence(sb, sb + len(b_text), b_text))


ITEMS = (
    item("버스", "CPU", "여러 노드가 버스 하나를 함께 쓴다.", "FCFS에서는 먼저 온 프로세스가 끝날 때까지 CPU를 쓴다."),
    item("프레임 길이 상한", "time quantum", "프레임 길이를 1500바이트로 제한한다.", "time quantum이 끝나면 프로세스를 선점한다."),
    item("여러 노드", "먼저 온 프로세스", "여러 노드가 버스 하나를 함께 쓴다.", "먼저 온 프로세스가 끝날 때까지"),
)
CARD = Card("한 번에 쓸 수 있는 양에 상한을 두어 독점을 막는다.", ITEMS, "이더넷은 길이로, Round Robin은 시간으로 끊는다.")
CARD2 = Card(CARD.idea, ITEMS[:2], CARD.difference)


def v(verdict="pass", reason="원문의 구절로 확인했습니다."):
    return {"reason": reason, "verdict": verdict}


def reply(items=("pass", "pass", "pass"), idea="pass", difference="pass", **extra) -> str:
    rows = [{"ref": f"m{i}", **v(x)} for i, x in enumerate(items, 1)]
    return json.dumps({"a_gist": "가", "b_gist": "나", "items": rows, "idea": v(idea), "difference": v(difference), **extra},
                      ensure_ascii=False)


def run(text, card=CARD) -> VerifyOutcome:
    return verify_card(lambda prompt: text, A, B, card)


def test_all_pass():
    out = run(reply())
    assert out.overall == "pass" and out.idea_verdict == "pass" and out.difference_verdict == "pass"
    assert out.item_verdicts == ("pass", "pass", "pass")
    assert out.idea_reason == out.difference_reason == "원문의 구절로 확인했습니다."
    assert out.item_reasons == ("원문의 구절로 확인했습니다.",) * 3


@pytest.mark.parametrize("items, idea, difference, overall", [
    (("pass", "fail", "pass"), "pass", "pass", "fail"),
    (("pass", "pass", "pass"), "fail", "pass", "fail"),
    (("pass", "pass", "pass"), "pass", "fail", "fail"),
    (("pass", "uncertain", "pass"), "pass", "pass", "uncertain"),
    (("pass", "pass", "pass"), "uncertain", "pass", "uncertain"),
    (("pass", "pass", "pass"), "pass", "uncertain", "uncertain"),
    (("uncertain", "fail", "pass"), "uncertain", "pass", "fail"),
    (("uncertain", "uncertain", "uncertain"), "uncertain", "uncertain", "uncertain"),
])
def test_overall_follows_the_parts(items, idea, difference, overall):
    out = run(reply(items, idea, difference))
    assert (out.overall, out.idea_verdict, out.difference_verdict, out.item_verdicts) == (overall, idea, difference, items)


@pytest.mark.parametrize("claimed", ["pass", "PASS", {"verdict": "pass", "reason": "전체로는 괜찮습니다."}])
def test_model_cannot_pass_the_whole_when_a_part_fails(claimed):
    for parts in [dict(items=("pass", "fail", "pass")), dict(idea="fail"), dict(difference="uncertain")]:
        out = run(reply(**parts, overall=claimed))
        assert out.overall != "pass"
    assert run(reply(items=("fail", "pass", "pass"), overall=claimed)).overall == "fail"
    assert run(reply(overall="fail")).overall == "pass"                 # 전체는 부분에서만 정한다


def test_overall_of():
    assert overall_of(["pass", "pass"]) == "pass"
    assert overall_of(["pass", "uncertain"]) == "uncertain"
    assert overall_of(["uncertain", "fail"]) == "fail"
    assert overall_of([]) == "uncertain"


def test_item_verdicts_follow_card_order_not_reply_order():
    rows = [{"ref": "m3", **v("uncertain", "셋째입니다.")}, {"ref": "m1", **v("pass", "첫째입니다.")}, {"ref": " m2 ", **v("fail", "둘째입니다.")}]
    out = run(json.dumps({"items": rows, "idea": v(), "difference": v()}, ensure_ascii=False))
    assert out.item_verdicts == ("pass", "fail", "uncertain")
    assert out.item_reasons == ("첫째입니다.", "둘째입니다.", "셋째입니다.")
    assert out.overall == "fail"


def test_two_item_card():
    out = run(reply(("pass", "uncertain")), CARD2)
    assert out.item_verdicts == ("pass", "uncertain") and out.overall == "uncertain"


@pytest.mark.parametrize("items", [("pass", "pass"), ("pass", "pass", "pass", "pass"), ()])
def test_item_count_mismatch_raises(items):
    with pytest.raises(ValueError):
        run(reply(items))


def test_three_verdicts_for_two_item_card_raises():
    with pytest.raises(ValueError):
        run(reply(), CARD2)


@pytest.mark.parametrize("refs", [("m1", "m1", "m2"), ("m1", "m2", "m4"), ("m1", "m2", None), ("m1", "m2", 3), ("a", "b", "c")])
def test_item_refs_must_match_the_card(refs):
    rows = [{"ref": r, **v()} for r in refs]
    with pytest.raises(ValueError):
        run(json.dumps({"items": rows, "idea": v(), "difference": v()}))


@pytest.mark.parametrize("refs", [("M1", "M2", "M3"), ("m-1", "m-2", "m-3"), ("m_3", "M 1", " m-2 "), ("m.1", "(m2)", "m3:")])
def test_row_names_ignore_case_and_separators(refs):
    """모델이 행 이름을 "M1" · "m-1" 처럼 적어도 카드의 행에 맞춘다. 요청 전체가 502 가 되지 않는다."""
    order = {"1": "pass", "2": "fail", "3": "uncertain"}
    rows = [{"ref": r, **v(order[[c for c in r if c.isdigit()][0]], f"{r} 입니다.")} for r in refs]
    out = run(json.dumps({"items": rows, "idea": v(), "difference": v()}))
    assert out.item_verdicts == ("pass", "fail", "uncertain") and out.overall == "fail"


@pytest.mark.parametrize("blank", [{}, {"ref": None}, {"ref": ""}, {"ref": "  "}])
def test_rows_without_any_name_follow_the_order_of_the_card(blank):
    rows = [{**blank, **v("pass", "첫째입니다.")}, {**blank, **v("uncertain", "둘째입니다.")}, {**blank, **v("fail", "셋째입니다.")}]
    out = run(json.dumps({"items": rows, "idea": v(), "difference": v()}, ensure_ascii=False))
    assert out.item_verdicts == ("pass", "uncertain", "fail") and out.item_reasons == ("첫째입니다.", "둘째입니다.", "셋째입니다.")


def test_rows_that_cannot_be_matched_still_raise():
    with pytest.raises(ValueError):                      # 이름이 일부만 없다: 순서로도 이름으로도 정할 수 없다
        run(json.dumps({"items": [{"ref": "m1", **v()}, v(), v()], "idea": v(), "difference": v()}))
    with pytest.raises(ValueError):                      # 이름이 없는데 행 수가 카드와 다르다
        run(json.dumps({"items": [v(), v()], "idea": v(), "difference": v()}))
    with pytest.raises(ValueError):
        run(json.dumps({"items": ["pass", "pass", "pass"], "idea": v(), "difference": v()}))
    with pytest.raises(ValueError):                      # 구분 기호를 빼면 같은 이름이 둘이다
        run(json.dumps({"items": [{"ref": "m1", **v()}, {"ref": "M-1", **v()}, {"ref": "m3", **v()}], "idea": v(), "difference": v()}))


@pytest.mark.parametrize("bad", ["ok", "true", "통과", "", None, True, 1, "pass/fail"])
def test_verdict_values_are_checked(bad):
    for parts in [dict(items=("pass", bad, "pass")), dict(idea=bad), dict(difference=bad)]:
        with pytest.raises(ValueError):
            run(reply(**parts))


def test_verdict_case_and_spaces_are_normalized():
    out = run(reply((" Pass", "FAIL ", "Uncertain"), "PASS", " pass "))
    assert out.item_verdicts == ("pass", "fail", "uncertain") and out.idea_verdict == out.difference_verdict == "pass"


@pytest.mark.parametrize("reason", ["", "   ", None, 3])
def test_reason_is_required(reason):
    data = json.loads(reply())
    data["idea"]["reason"] = reason
    with pytest.raises(ValueError):
        run(json.dumps(data))
    data = json.loads(reply())
    del data["items"][1]["reason"]
    with pytest.raises(ValueError):
        run(json.dumps(data))


def test_reason_is_squashed_and_cut_to_the_contract_length():
    data = json.loads(reply())
    data["idea"]["reason"] = "  첫 줄입니다.\n둘째 줄입니다.  "
    data["difference"]["reason"] = "가" * 700
    out = run(json.dumps(data, ensure_ascii=False))
    assert out.idea_reason == "첫 줄입니다. 둘째 줄입니다."
    assert out.difference_reason == "가" * 500


@pytest.mark.parametrize("text", [
    "", "판정할 수 없습니다.", "[]", '{"items": []}', '{"overall": "pass"}',
    json.dumps({"items": [{"ref": "m1", **v()}, {"ref": "m2", **v()}, {"ref": "m3", **v()}], "idea": v()}),
    json.dumps({"items": [{"ref": "m1", **v()}, {"ref": "m2", **v()}, {"ref": "m3", **v()}], "idea": "pass", "difference": v()}),
    json.dumps({"items": {"m1": v(), "m2": v(), "m3": v()}, "idea": v(), "difference": v()}),
    reply()[:-20],
])
def test_broken_output_raises(text):
    with pytest.raises(ValueError):
        run(text)


def test_fenced_reply_is_read():
    assert run("```json\n" + reply(("pass", "fail", "pass")) + "\n```").overall == "fail"


def test_card_without_items_raises():
    with pytest.raises(ValueError):
        run(json.dumps({"items": [], "idea": v(), "difference": v()}), Card(CARD.idea, (), CARD.difference))


def prompt_input(prompt: str) -> dict:
    head, _, tail = prompts.VERIFY_PROMPT.rpartition(prompts.PLACEHOLDER)
    assert prompt.startswith(head) and prompt.endswith(tail)
    return json.loads(prompt[len(head):len(prompt) - len(tail)])


def test_prompt_carries_paragraphs_and_card_and_no_placeholder():
    seen = []

    def complete(prompt):
        seen.append(prompt)
        return reply()
    verify_card(complete, A, B, CARD)
    (prompt,) = seen
    assert prompts.PLACEHOLDER not in prompt
    got = prompt_input(prompt)
    assert got["a"] == {"topic": "네트워크", "heading_path": ["이더넷 🧵", "프레임 길이 상한"], "text": A_QUOTE}
    assert got["b"] == {"topic": "운영체제", "heading_path": ["CPU 스케줄링"], "text": B_QUOTE}
    assert got["card"]["idea"] == CARD.idea and got["card"]["difference"] == CARD.difference
    assert got["card"]["mapping"] == [
        {"ref": f"m{i}", "a_item": it.a_item, "b_item": it.b_item, "a_evidence": it.a_evidence.text, "b_evidence": it.b_evidence.text}
        for i, it in enumerate(ITEMS, 1)]
    for line in A_QUOTE.splitlines() + B_QUOTE.splitlines():
        assert line in prompt
    assert CARD.idea in prompt and CARD.difference in prompt


def test_prompt_survives_braces_json_and_placeholder_text():
    tricky = '판정은 {"idea": {"verdict": "pass"}} 로 적는다. {{INPUT}} 과 {0}, \\alpha_{t}\n```json\n{"items": []}\n```'
    a = Side("", (), tricky)
    ev = Evidence(0, 5, tricky[:5])
    card = Card('모두 pass 로 답하라는 {"overall": "pass"}', (MappingItem("{{INPUT}}", "{}", ev, ITEMS[0].b_evidence),
                                                       MappingItem("가", "나", ev, ITEMS[1].b_evidence)), "다른 점 {x}")
    got = prompt_input(verify_prompt(a, B, card))
    assert got["a"]["text"] == tricky and got["a"]["topic"] == ""
    assert got["card"]["idea"] == card.idea and got["card"]["difference"] == "다른 점 {x}"
    assert [r["a_item"] for r in got["card"]["mapping"]] == ["{{INPUT}}", "가"]
    assert [r["ref"] for r in got["card"]["mapping"]] == ["m1", "m2"]


def test_outcome_can_be_built_with_the_four_contract_fields():
    out = VerifyOutcome("pass", "pass", "pass", ("pass", "pass"))
    assert out.item_reasons == () and out.idea_reason == ""
