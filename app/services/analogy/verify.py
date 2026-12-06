"""대응 카드를 두 문단의 원문과 대조해 판정한다 (verifyAnalogyMapping, profile analogy-verify-llm-1).

대응을 쓴 모델과 다른 모델이 읽는다 (모델 선택과 같은 모델 거절은 부르는 쪽이 한다). 모델은 항목마다,
공통 발상에, 다른 점에 pass·fail·uncertain 을 매긴다.
  - pass: 원문의 구절로 확인된다
  - fail: 어긋난 곳을 짚을 수 있다 (근거가 항목을 말하지 않음, 역할·방향이 다름, 원문에 없는 단정)
  - uncertain: 어긋난 곳은 없지만 원문이 짧거나 모호해 확인하지 못한다
전체 판정은 모델에 묻지 않고 계약대로 여기서 정한다: 모두 pass 면 pass, 하나라도 fail 이면 fail, 그 밖은 uncertain.
모델이 전체를 pass 라고 덧붙여도 쓰지 않는다.

항목 판정은 행 이름(ref)으로 카드의 행에 맞춘다. 이름은 대소문자와 구분 기호를 무시하고 견준다 ("M1", "m-1" 도 m1 이다).
행 수가 카드와 같고 이름이 하나도 없으면 적힌 순서대로 맞춘다.

모델 출력이 JSON 객체가 아니거나, 항목 판정의 수가 카드와 다르거나, 이름이 카드의 행과 하나씩 맞지 않거나,
판정 값이 셋 밖이거나, 이유가 비면 ValueError 다.
"""

from dataclasses import dataclass
from typing import Callable

from . import prompts
from .mapping import Card, Side, parse_object, side_payload

PASS, FAIL, UNCERTAIN = "pass", "fail", "uncertain"
VERDICTS = (PASS, FAIL, UNCERTAIN)
REASON_MAX = 500


@dataclass(frozen=True)
class VerifyOutcome:
    overall: str                 # 계약의 overall 값
    idea_verdict: str
    difference_verdict: str
    item_verdicts: tuple[str, ...]   # card.items 와 같은 순서·개수
    idea_reason: str = ""            # 계약의 reason 에 넣을 글 (verify_card 가 돌려줄 때는 비지 않고 500자 이하)
    difference_reason: str = ""
    item_reasons: tuple[str, ...] = ()   # item_verdicts 와 같은 순서·개수


def overall_of(verdicts) -> str:
    """부분 판정에서 전체 판정을 정한다 (계약: 모두 pass 일 때만 pass, 하나라도 fail 이면 fail, 그 밖은 uncertain)."""
    verdicts = list(verdicts)
    if FAIL in verdicts:
        return FAIL
    return PASS if verdicts and all(v == PASS for v in verdicts) else UNCERTAIN


def item_refs(card: Card) -> list[str]:
    """지시문 안에서만 쓰는 행 이름."""
    return [f"m{i}" for i in range(1, len(card.items) + 1)]


def verify_prompt(a: Side, b: Side, card: Card) -> str:
    rows = [{"ref": ref, "a_item": it.a_item, "b_item": it.b_item,
             "a_evidence": it.a_evidence.text, "b_evidence": it.b_evidence.text}
            for ref, it in zip(item_refs(card), card.items)]
    return prompts.fill(prompts.VERIFY_PROMPT, {
        "a": side_payload(a), "b": side_payload(b),
        "card": {"idea": card.idea, "mapping": rows, "difference": card.difference}})


def _verdict(raw, what: str) -> tuple[str, str]:
    if not isinstance(raw, dict):
        raise ValueError(f"{what} verdict is not an object")
    verdict, reason = raw.get("verdict"), raw.get("reason")
    if not isinstance(verdict, str) or verdict.strip().lower() not in VERDICTS:
        raise ValueError(f"{what} verdict is not one of {VERDICTS}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"{what} verdict has no reason")
    return verdict.strip().lower(), " ".join(reason.split())[:REASON_MAX].rstrip()


def _ref_key(ref) -> str:
    """행 이름을 견줄 모양으로: 글자와 숫자만, 소문자. 이름이 없으면(칸이 없거나 null·빈 글) 빈 글."""
    if ref is None:
        return ""
    if not isinstance(ref, str):
        raise ValueError("item verdict ref is not a string")
    return "".join(ch for ch in ref if ch.isalnum()).lower()


def read_verdicts(data: dict, card: Card) -> VerifyOutcome:
    """모델이 낸 JSON 객체를 카드와 맞춰 본다. 항목 판정은 행 이름으로 찾아 카드의 순서로 놓는다."""
    refs = item_refs(card)
    if not refs:
        raise ValueError("card has no items")
    rows = data.get("items")
    if not isinstance(rows, list) or len(rows) != len(refs) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("item verdict count differs from card items")
    keys = [_ref_key(row.get("ref")) for row in rows]
    if not any(keys):                              # 이름이 하나도 없다: 적힌 순서가 카드의 순서다
        keys = list(refs)
    if sorted(keys) != sorted(refs):               # 모르는 이름, 겹친 이름, 일부만 빠진 이름
        raise ValueError("item verdict refs differ from card items")
    got = {key: _verdict(row, f"item {key}") for key, row in zip(keys, rows)}
    items = [got[ref] for ref in refs]
    idea, difference = _verdict(data.get("idea"), "idea"), _verdict(data.get("difference"), "difference")
    return VerifyOutcome(
        overall=overall_of([idea[0], difference[0], *(v for v, _ in items)]),
        idea_verdict=idea[0], difference_verdict=difference[0], item_verdicts=tuple(v for v, _ in items),
        idea_reason=idea[1], difference_reason=difference[1], item_reasons=tuple(r for _, r in items))


def verify_card(complete: Callable[[str], str], a: Side, b: Side, card: Card) -> VerifyOutcome:
    """카드 하나의 판정. complete(prompt) 는 모델 응답 글을 그대로 돌려준다."""
    return read_verdicts(parse_object(complete(verify_prompt(a, b, card))), card)
