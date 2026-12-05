"""비슷한 개념 추천의 대응 작성: 근거 위치(UTF-16·NFC·공백·줄), 카드 규칙, 깨진 출력, 지시문 (가짜 complete)."""

import json
import unicodedata

import pytest

from app.services.analogy import prompts
from app.services.analogy.mapping import (
    Card, Evidence, MappingOutcome, Side, locate, mapping_prompt, parse_object, write_card,
)

A_QUOTE = ("## 프레임 길이 상한\n\n여러 노드가 버스 하나를 함께 쓴다. 먼저 전송을 시작한 노드가 계속 보내면 다른 노드는 버스를 쓰지 못한다.\n"
           "그래서 프레임 길이를 1500바이트로 제한하고, 프레임 하나를 보낸 뒤에는 모든 노드가 다시 경쟁한다.")
B_QUOTE = ("## Round Robin\n\nFCFS에서는 먼저 온 프로세스가 끝날 때까지 CPU를 쓴다. 실행이 긴 프로세스가 앞에 있으면 뒤의 프로세스가 오래 기다린다.\n"
           "Round Robin은 time quantum이 끝나면 실행 중인 프로세스를 선점하고 ready queue의 다음 프로세스에 CPU를 준다.")
A = Side("네트워크", ("이더넷 🧵", "프레임 길이 상한"), A_QUOTE)
B = Side("운영체제", ("CPU 스케줄링", "Round Robin"), B_QUOTE)

ROWS = [
    {"a_item": "버스", "b_item": "CPU",
     "a_evidence": "여러 노드가 버스 하나를 함께 쓴다.", "b_evidence": "FCFS에서는 먼저 온 프로세스가 끝날 때까지 CPU를 쓴다."},
    {"a_item": "먼저 전송을 시작한 노드의 독점", "b_item": "실행이 긴 프로세스의 독점",
     "a_evidence": "먼저 전송을 시작한 노드가 계속 보내면 다른 노드는 버스를 쓰지 못한다.",
     "b_evidence": "실행이 긴 프로세스가 앞에 있으면 뒤의 프로세스가 오래 기다린다."},
    {"a_item": "프레임 길이 상한 1500바이트", "b_item": "time quantum",
     "a_evidence": "프레임 길이를 1500바이트로 제한하고", "b_evidence": "time quantum이 끝나면 실행 중인 프로세스를 선점하고"},
]
IDEA = "먼저 자원을 잡은 쪽이 계속 쓰지 못하도록 한 번에 쓸 수 있는 양에 상한을 두고, 상한에 닿으면 다른 쪽에 기회를 준다."
DIFF = "Round Robin은 ready queue의 다음 프로세스에 CPU를 주지만, 이더넷은 프레임 하나를 보낸 뒤 모든 노드가 다시 경쟁한다."
BAD_ROW = {"a_item": "충돌 검출", "b_item": "문맥 교환", "a_evidence": "충돌이 나면 전송을 멈춘다.", "b_evidence": "문맥 교환 비용이 든다."}


def card_json(rows=ROWS, idea=IDEA, difference=DIFF, **extra) -> str:
    return json.dumps({"card": {"idea": idea, "mapping": rows, "difference": difference, **extra}}, ensure_ascii=False)


def answer(text):
    """가짜 complete: 받은 지시문을 모으고 정해 둔 글을 돌려준다."""
    seen = []

    def complete(prompt):
        seen.append(prompt)
        return text
    complete.seen = seen
    return complete


def run(text, a=A, b=B) -> MappingOutcome:
    return write_card(answer(text), a, b)


def utf16_slice(quote: str, start: int, end: int) -> str:
    return quote.encode("utf-16-le")[2 * start:2 * end].decode("utf-16-le")


def assert_real_span(quote: str, ev: Evidence):
    assert ev is not None and 0 <= ev.start < ev.end
    assert utf16_slice(quote, ev.start, ev.end) == ev.text
    assert ev.text in quote and "\n" not in ev.text and "\r" not in ev.text


# ---------------------------------------------------------------- 카드

def test_card_matches_the_contract_example_offsets():
    """계약 예시의 근거 위치는 노트 본문 기준이다. 문단 시작(a 10, b 12)을 더하면 같은 값이 나온다."""
    out = run(card_json())
    assert out.none_reason is None and out.dropped_items == 0
    assert isinstance(out.card, Card) and out.card.idea == IDEA and out.card.difference == DIFF
    assert [(i.a_item, i.b_item) for i in out.card.items] == [(r["a_item"], r["b_item"]) for r in ROWS]
    a_spans = [(10 + i.a_evidence.start, 10 + i.a_evidence.end) for i in out.card.items]
    b_spans = [(12 + i.b_evidence.start, 12 + i.b_evidence.end) for i in out.card.items]
    assert a_spans == [(24, 44), (45, 85), (90, 111)]
    assert b_spans == [(28, 62), (63, 99), (113, 147)]
    for item, row in zip(out.card.items, ROWS):
        assert item.a_evidence.text == row["a_evidence"] and item.b_evidence.text == row["b_evidence"]
        assert_real_span(A_QUOTE, item.a_evidence)
        assert_real_span(B_QUOTE, item.b_evidence)


def test_rows_without_evidence_are_dropped_and_counted():
    out = run(card_json([ROWS[0], BAD_ROW, ROWS[2]]))
    assert out.dropped_items == 1 and out.none_reason is None
    assert [i.a_item for i in out.card.items] == ["버스", "프레임 길이 상한 1500바이트"]


def test_one_missing_side_drops_the_row():
    only_a = {**ROWS[1], "b_evidence": "문맥 교환 비용이 든다."}
    swapped = {**ROWS[1], "a_evidence": ROWS[1]["b_evidence"], "b_evidence": ROWS[1]["a_evidence"]}     # 서로 다른 쪽 문단의 글
    out = run(card_json([ROWS[0], only_a, swapped, ROWS[2]]))
    assert out.dropped_items == 2 and len(out.card.items) == 2


@pytest.mark.parametrize("row", [
    "버스 ↔ CPU", None, {"a_item": "버스", "b_item": "CPU"}, {**ROWS[0], "a_item": "  "}, {**ROWS[0], "b_evidence": None},
    {**ROWS[0], "a_evidence": 3},
])
def test_malformed_rows_are_dropped(row):
    out = run(card_json([row, ROWS[1], ROWS[2]]))
    assert out.dropped_items == 1 and len(out.card.items) == 2


def test_fewer_than_two_rows_is_no_card():
    out = run(card_json([ROWS[0], BAD_ROW, BAD_ROW]))
    assert out == MappingOutcome(None, "too_few_items", 2)
    assert run(card_json([])) == MappingOutcome(None, "too_few_items", 0)


@pytest.mark.parametrize("idea", ["", "   \n", None])
def test_empty_idea_is_no_card(idea):
    assert run(card_json(idea=idea)) == MappingOutcome(None, "empty_idea", 0)
    assert run(card_json([ROWS[0], BAD_ROW], idea=idea)) == MappingOutcome(None, "empty_idea", 1)      # 항목 부족보다 먼저


@pytest.mark.parametrize("difference", ["", " ", None])
def test_empty_difference_is_no_card(difference):
    assert run(card_json(difference=difference)) == MappingOutcome(None, "empty_difference", 0)


def test_missing_idea_or_difference_key_is_no_card():
    assert run(json.dumps({"card": {"mapping": ROWS, "difference": DIFF}})).none_reason == "empty_idea"
    assert run(json.dumps({"card": {"mapping": ROWS, "idea": IDEA}})).none_reason == "empty_difference"


def test_more_than_three_rows_keeps_the_first_three_that_survive():
    fourth = {"a_item": "다시 경쟁", "b_item": "ready queue의 다음 프로세스",
              "a_evidence": "프레임 하나를 보낸 뒤에는 모든 노드가 다시 경쟁한다.", "b_evidence": "ready queue의 다음 프로세스에 CPU를 준다."}
    out = run(card_json([*ROWS, fourth]))
    assert [i.a_item for i in out.card.items] == [r["a_item"] for r in ROWS] and out.dropped_items == 0
    out = run(card_json([ROWS[0], BAD_ROW, ROWS[1], ROWS[2], fourth]))
    assert [i.a_item for i in out.card.items] == [r["a_item"] for r in ROWS] and out.dropped_items == 1


def test_repeated_pair_counts_once():
    again = {**ROWS[0], "a_item": "공유 버스", "a_evidence": "여러  노드가 버스 하나를 함께 쓴다."}
    assert run(card_json([ROWS[0], again])) == MappingOutcome(None, "too_few_items", 0)
    out = run(card_json([ROWS[0], again, ROWS[1]]))
    assert [i.a_item for i in out.card.items] == ["버스", ROWS[1]["a_item"]]


def test_dropped_items_stops_at_the_contract_maximum():
    assert run(card_json([BAD_ROW] * 14 + ROWS[:2])).dropped_items == 10
    assert run(card_json([BAD_ROW] * 14)) == MappingOutcome(None, "too_few_items", 10)


def test_length_limits():
    assert run(card_json(idea="가" * 300)).card.idea == "가" * 300
    assert run(card_json(idea="가" * 301)) == MappingOutcome(None, "empty_idea", 0)
    assert run(card_json(difference="나" * 500)).card.difference == "나" * 500
    assert run(card_json(difference="나" * 501)) == MappingOutcome(None, "empty_difference", 0)
    assert run(card_json(idea="🧵" * 151)).none_reason == "empty_idea"                 # UTF-16 으로 302
    long_name = {**ROWS[0], "b_item": "C" * 81}
    out = run(card_json([long_name, ROWS[1], ROWS[2]]))
    assert out.dropped_items == 1 and len(out.card.items) == 2
    assert len(run(card_json([{**ROWS[0], "b_item": "C" * 80}, ROWS[1]])).card.items) == 2


def test_evidence_longer_than_the_limit_is_dropped():
    line = "긴 줄 " + "가" * 1200
    a = Side("네트워크", (), A_QUOTE + "\n" + line)
    out = run(card_json([{**ROWS[0], "a_evidence": line}, ROWS[1], ROWS[2]]), a=a)
    assert out.dropped_items == 1 and len(out.card.items) == 2
    out = run(card_json([{**ROWS[0], "a_evidence": line[:1000]}, ROWS[1]]), a=a)
    assert out.dropped_items == 0 and out.card.items[0].a_evidence.text == line[:1000]


def test_prose_is_trimmed_and_squashed():
    row = {**ROWS[0], "a_item": "  공유\n버스 ", "b_item": "CPU\t"}
    out = run(card_json([row, ROWS[1]], idea=f"  {IDEA}\n", difference=f"{DIFF}  "))
    assert out.card.idea == IDEA and out.card.difference == DIFF
    assert (out.card.items[0].a_item, out.card.items[0].b_item) == ("공유 버스", "CPU")


def test_model_declines():
    out = run('{"card": null, "reason": "a는 프레임 형식을, b는 스케줄링을 다뤄 짝지을 구조가 없다."}')
    assert out == MappingOutcome(None, "declined", 0)


@pytest.mark.parametrize("text", [
    "", "카드를 낼 수 없습니다.", "[]", "3", '{"idea": "x"}', '{"card": "없음"}', '{"card": []}', '{"card": {"idea": "x", "difference": "y"}}',
    '{"card": {"idea": "x", "mapping": {"a_item": "버스"}, "difference": "y"}}', '{"card": {"idea": "x", "mapping": [',
    json.dumps({"card": {"idea": ["x"], "mapping": ROWS, "difference": DIFF}}),
    json.dumps({"card": {"idea": IDEA, "mapping": ROWS, "difference": 7}}),
])
def test_broken_output_raises(text):
    with pytest.raises(ValueError):
        run(text)


def test_non_text_output_raises():
    with pytest.raises(ValueError):
        write_card(lambda prompt: None, A, B)


@pytest.mark.parametrize("wrap", [
    "```json\n{}\n```", "```\n{}\n```", "카드입니다.\n```json\n{}\n```\n이상입니다.", "  {}  \n", "결과: {}",
])
def test_json_inside_fence_or_prose_is_read(wrap):
    out = run(wrap.replace("{}", card_json()))
    assert out.none_reason is None and len(out.card.items) == 3


def test_parse_object_rejects_arrays_and_takes_the_object():
    assert parse_object('{"card": null}') == {"card": None}
    with pytest.raises(ValueError):
        parse_object('[{"card": null}]')


# ---------------------------------------------------------------- 근거 위치

def test_offsets_count_utf16_units_after_emoji_and_hangul():
    quote = "🧵🧠 한글 앞머리 😀\n둘째 줄: 재시도는 🔁 중복을 만든다. 끝"
    ev = locate(quote, "재시도는 🔁 중복을 만든다.")
    assert ev.text == "재시도는 🔁 중복을 만든다."
    assert ev.start == len("🧵🧠 한글 앞머리 😀\n둘째 줄: ".encode("utf-16-le")) // 2 == 21
    assert ev.end == ev.start + 16
    assert_real_span(quote, ev)
    family = "가족 👨‍👩‍👧 이모지와 국기 🇰🇷 뒤의 문장이다."
    ev = locate(family, "국기 🇰🇷 뒤의 문장이다.")
    assert ev.text == "국기 🇰🇷 뒤의 문장이다." and ev.start == 17
    assert_real_span(family, ev)


def test_nfd_quote_matches_nfc_evidence_and_returns_the_original_letters():
    line1, line2 = "앞 문단은 그대로 둔다.", "그래서 프레임 길이를 제한한다."
    quote = unicodedata.normalize("NFD", line1) + "\n" + unicodedata.normalize("NFD", "머리말 " + line2 + " 꼬리")
    ev = locate(quote, "프레임 길이를 제한한다.")
    want = unicodedata.normalize("NFD", "프레임 길이를 제한한다.")
    assert ev.text == want and ev.text != "프레임 길이를 제한한다."
    assert ev.start == quote.index(want) and ev.end == ev.start + len(want)
    assert_real_span(quote, ev)


def test_nfc_quote_matches_nfd_evidence():
    quote = "## 제목\n\ncafé 에서 résumé 를 쓴다. 한글도 섞는다."
    ev = locate(quote, unicodedata.normalize("NFD", "résumé 를 쓴다. 한글도"))
    assert ev.text == "résumé 를 쓴다. 한글도"
    assert_real_span(quote, ev)


def test_mixed_normalization_and_emoji_in_one_line():
    quote = "🧵 " + unicodedata.normalize("NFD", "조합형") + " 과 완성형 그리고 é 가 섞인 줄이다."
    ev = locate(quote, "조합형 과 완성형 그리고 é 가")
    assert ev.text == unicodedata.normalize("NFD", "조합형") + " 과 완성형 그리고 é 가"
    assert ev.start == 3
    assert_real_span(quote, ev)


def test_whitespace_runs_differ_but_the_original_slice_is_returned():
    quote = "- 프레임  길이를\t1500바이트로 제한하고,   다시 경쟁한다.  "
    ev = locate(quote, "프레임 길이를 1500바이트로 제한하고, 다시 경쟁한다.")
    assert ev.text == "프레임  길이를\t1500바이트로 제한하고,   다시 경쟁한다."
    assert_real_span(quote, ev)
    ev = locate("프레임 길이를 제한한다.", "  프레임   길이를\n제한한다. ")
    assert (ev.start, ev.end, ev.text) == (0, 13, "프레임 길이를 제한한다.")
    assert locate("프레임 길이를 제한한다.", "프레임길이를 제한한다.") is None          # 공백을 없앤 것은 다른 글
    assert locate("프레임길이를 제한한다.", "프레임 길이를 제한한다.") is None


def test_repeated_phrase_takes_the_first_position():
    quote = "상한을 둔다. 그리고 상한을 둔다.\n상한을 둔다."
    ev = locate(quote, "상한을 둔다.")
    assert (ev.start, ev.end) == (0, 7)


def test_evidence_never_spans_lines():
    assert locate(A_QUOTE, "다른 노드는 버스를 쓰지 못한다. 그래서 프레임 길이를 1500바이트로 제한하고") is None
    assert locate(A_QUOTE, "다른 노드는 버스를 쓰지 못한다.\n그래서 프레임 길이를 1500바이트로 제한하고") is None
    crlf = "첫 줄이다.\r\n둘째 줄이다.\r\n"
    ev = locate(crlf, "둘째 줄이다.")
    assert (ev.start, ev.end, ev.text) == (8, 15, "둘째 줄이다.")
    assert locate(crlf, "첫 줄이다. 둘째 줄이다.") is None
    assert locate("첫 줄이다. 둘째 줄이다.", "첫 줄이다. 둘째 줄이다.") is None


def test_table_cells_and_list_items():
    quote = "| 자원 | 문제 |\n| --- | --- |\n| 공유 버스 | 먼저 잡은 노드의 독점 |\n\n- 상한을 넘으면 끊는다\n1. 끊은 뒤 다시 경쟁한다"
    assert locate(quote, "공유 버스").text == "공유 버스"
    assert locate(quote, "먼저 잡은 노드의 독점").text == "먼저 잡은 노드의 독점"
    assert locate(quote, "상한을 넘으면 끊는다").text == "상한을 넘으면 끊는다"                    # 목록 기호 없이
    assert locate(quote, "- 상한을 넘으면 끊는다").text == "- 상한을 넘으면 끊는다"
    assert locate(quote, "끊은 뒤 다시 경쟁한다").start == quote.index("끊은 뒤")
    assert locate(quote, "공유 버스 | 먼저 잡은 노드의 독점").text == "공유 버스 | 먼저 잡은 노드의 독점"    # `|` 까지 그대로
    assert locate(quote, "| 공유 버스 | 먼저 잡은 노드의 독점 |").text == "| 공유 버스 | 먼저 잡은 노드의 독점 |"
    assert locate(quote, "공유 버스 먼저 잡은 노드의 독점") is None                                # `|` 를 빼고 칸을 이은 것


@pytest.mark.parametrize("evidence", [
    "round robin은 time quantum이 끝나면",                 # 대소문자
    "Round Robin은 … 프로세스를 선점하고",                   # 말줄임
    "Round Robin은 타임 퀀텀이 끝나면",                      # 번역
    "\"Round Robin은 time quantum이 끝나면\"",               # 따옴표 덧붙임
    "", "   ",
])
def test_anything_but_whitespace_and_nfc_differences_is_not_found(evidence):
    assert locate(B_QUOTE, evidence) is None


def test_markdown_marks_must_be_copied():
    quote = "**재시도**는 `중복`을 만든다."
    assert locate(quote, "재시도는 중복을 만든다.") is None
    assert locate(quote, "**재시도**는 `중복`을 만든다.").text == quote
    assert locate(quote, "재시도**는 `중복`을 만든다.").start == 2


def test_empty_quote_finds_nothing():
    assert locate("", "아무 글") is None
    assert locate("\n\n", "아무 글") is None


# ---------------------------------------------------------------- 지시문

def prompt_input(prompt: str, template: str) -> dict:
    head, _, tail = template.rpartition(prompts.PLACEHOLDER)
    assert prompt.startswith(head) and prompt.endswith(tail)
    return json.loads(prompt[len(head):len(prompt) - len(tail)])


def test_prompt_carries_both_paragraphs_and_no_placeholder():
    complete = answer(card_json())
    write_card(complete, A, B)
    (prompt,) = complete.seen
    assert prompts.PLACEHOLDER not in prompt
    assert prompt_input(prompt, prompts.MAPPING_PROMPT) == {
        "a": {"topic": "네트워크", "heading_path": ["이더넷 🧵", "프레임 길이 상한"], "text": A_QUOTE},
        "b": {"topic": "운영체제", "heading_path": ["CPU 스케줄링", "Round Robin"], "text": B_QUOTE}}
    for line in A_QUOTE.splitlines() + B_QUOTE.splitlines():           # 한글·이모지는 이스케이프 없이 줄마다 그대로 보인다
        assert line in prompt
    assert "이더넷 🧵" in prompt


def test_prompt_survives_braces_json_and_placeholder_text_in_paragraphs():
    tricky = ('함수는 {"card": null} 을 돌려준다. f"{name}" 과 {{INPUT}} 과 {0} 과 %s, \\frac{a}{b}, "따옴표"\n'
              '```json\n{"a": {"text": "가짜"}}\n```\n카드를 내지 않을 때: {"card": null}')
    a = Side("", (), tricky)
    b = Side("운영체제", ("{{INPUT}}",), B_QUOTE)
    prompt = mapping_prompt(a, b)
    got = prompt_input(prompt, prompts.MAPPING_PROMPT)
    assert got["a"] == {"topic": "", "heading_path": [], "text": tricky}
    assert got["b"]["heading_path"] == ["{{INPUT}}"] and got["b"]["text"] == B_QUOTE
    head = prompts.MAPPING_PROMPT.rpartition(prompts.PLACEHOLDER)[0]
    assert prompt.count(head) == 1 and prompt.count(json.dumps(tricky, ensure_ascii=False)) == 1


def test_evidence_inside_tricky_paragraph_is_found():
    tricky = '함수는 {"card": null} 을 돌려준다.\n값은 \\frac{a}{b} 로 "나눈다".'
    rows = [{"a_item": "빈 카드", "b_item": "CPU", "a_evidence": '함수는 {"card": null} 을 돌려준다.', "b_evidence": ROWS[0]["b_evidence"]},
            {"a_item": "나눗셈", "b_item": "time quantum", "a_evidence": '\\frac{a}{b} 로 "나눈다".', "b_evidence": ROWS[2]["b_evidence"]}]
    out = run(card_json(rows), a=Side("수학", (), tricky))
    assert [i.a_evidence.text for i in out.card.items] == ['함수는 {"card": null} 을 돌려준다.', '\\frac{a}{b} 로 "나눈다".']


@pytest.mark.parametrize("template", [prompts.MAPPING_PROMPT, prompts.VERIFY_PROMPT])
def test_prompt_templates_have_one_placeholder_and_only_operational_wording(template):
    assert template.count(prompts.PLACEHOLDER) == 1 and template.rstrip().endswith(prompts.PLACEHOLDER)
    for word in ("실험", "평가", "정답", "함정"):
        assert word not in template


def test_fill_needs_a_placeholder():
    with pytest.raises(ValueError):
        prompts.fill("자리 표시가 없는 글", {})
    assert prompts.fill("앞 {{INPUT}} 뒤", {"글": "{{INPUT}}"}) == '앞 {"글": "{{INPUT}}"} 뒤'
