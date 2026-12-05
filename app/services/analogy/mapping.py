"""문단 쌍의 대응 카드 쓰기와 근거 대조 (generateAnalogyMapping, profile analogy-map-llm-1).

모델이 쓴 카드를 그대로 믿지 않는다. 대응 항목의 근거를 문단 원문에서 찾아 원문 구간으로 바꾸고, 찾지 못한 항목은 버린다.

근거 찾기 (locate)
  - 모델이 낸 근거와 원문을 NFC, 이어진 공백 한 칸으로 맞춘 뒤 줄 하나 안에서 부분 문자열로 찾는다. 그 밖의 차이
    (대소문자, `**` 같은 기호, 말줄임, 여러 칸을 `|` 없이 이어 붙인 것)는 허용하지 않는다.
  - 근거는 줄을 넘지 않는다. 두 줄에 걸친 인용은 찾지 못한 것으로 본다 (계약: 근거는 줄바꿈을 포함하지 않는다).
  - 같은 구절이 여러 번 나오면 첫 위치다.
  - 돌려주는 Evidence 는 원문 quote 의 실제 구간이다. start·end 는 quote 기준 UTF-16 code unit, text 는 그 구간의 원문 글자다.

카드 규칙 (write_card)
  - 네 값(a_item, b_item, a_evidence, b_evidence) 가운데 빈 것이 있거나, 근거를 한쪽이라도 찾지 못했거나,
    항목 이름이 80자·근거가 1000자를 넘는 항목은 버리고 dropped_items 에 센다 (계약 상한 10 에서 멈춘다).
  - 양쪽 근거 구간이 앞 항목과 똑같은 항목은 같은 짝의 반복이라 세지 않고 뺀다.
  - 남은 항목이 셋을 넘으면 앞의 셋만 쓴다.
  - idea 가 비었거나 300자를 넘으면 empty_idea, difference 가 비었거나 500자를 넘으면 empty_difference,
    남은 항목이 둘 미만이면 too_few_items 로 카드 없음이다. 긴 글은 자르지 않는다 (잘린 문장을 카드에 싣지 않는다).
  - 모델이 card 를 null 로 답하면 declined 다.
  - 모델 출력이 JSON 객체가 아니거나 card·mapping 의 모양이 어긋나면 ValueError 다 (부르는 쪽이 계약의 응답으로 바꾼다).
길이는 UTF-16 code unit 으로 센다 (code point 로 세는 쪽보다 같거나 엄격하다).
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

from . import prompts

IDEA_MAX = 300
DIFFERENCE_MAX = 500
ITEM_NAME_MAX = 80
EVIDENCE_MAX = 1000
MIN_ITEMS = 2
MAX_ITEMS = 3
DROPPED_MAX = 10

DECLINED = "declined"
EMPTY_IDEA = "empty_idea"
EMPTY_DIFFERENCE = "empty_difference"
TOO_FEW_ITEMS = "too_few_items"

_ITEM_KEYS = ("a_item", "b_item", "a_evidence", "b_evidence")
_LINE_ENDS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85  "      # str.splitlines 가 줄을 나누는 글자
_FENCE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\r?\n?(.*?)```", re.S)


@dataclass(frozen=True)
class Side:                      # 문단 한쪽
    topic: str                   # 최상위 주제 이름. 미분류면 ""
    heading_path: tuple[str, ...]
    quote: str                   # 노트 원문에서 그 문단 구간을 그대로 잘라낸 글 (LLM 에도 이 글을 보여 준다)


@dataclass(frozen=True)
class Evidence:                  # quote 안에서의 위치 (UTF-16 code unit, [start, end))
    start: int
    end: int
    text: str                    # 그 구간의 원문 그대로의 글


@dataclass(frozen=True)
class MappingItem:
    a_item: str
    b_item: str
    a_evidence: Evidence
    b_evidence: Evidence


@dataclass(frozen=True)
class Card:
    idea: str
    items: tuple[MappingItem, ...]   # 2~3개
    difference: str


@dataclass(frozen=True)
class MappingOutcome:
    card: Card | None
    none_reason: str | None      # card 가 None 일 때: 계약의 noneReason 값
    dropped_items: int           # 근거 대조에서 버린 항목 수


# ---------------------------------------------------------------- 글 다루기

def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _squash(s: str) -> str:
    """NFC, 이어진 공백은 한 칸, 앞뒤 공백 없음."""
    return " ".join(_nfc(s).split())


def utf16_len(s: str) -> int:
    return len(s.encode("utf-16-le", "surrogatepass")) // 2


def side_payload(side: Side) -> dict:
    """지시문에 넣는 문단 한쪽의 모양."""
    return {"topic": side.topic, "heading_path": list(side.heading_path), "text": side.quote}


def parse_object(text) -> dict:
    """모델이 낸 글에서 JSON 객체 하나. 글 전체, 코드 블록 안, 첫 `{` 부터의 순서로 본다. 없으면 ValueError."""
    if not isinstance(text, str):
        raise ValueError("model output is not text")
    for chunk in [text, *(m.group(1) for m in _FENCE.finditer(text))]:
        try:
            value = json.loads(chunk.strip())
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
        if chunk is text:                      # 글 전체가 JSON 인데 객체가 아니다 (배열·숫자·문자열)
            raise ValueError("model output is not a JSON object")
    start = text.find("{")
    if start >= 0:
        try:
            value, _ = json.JSONDecoder().raw_decode(text, start)
        except ValueError:
            value = None
        if isinstance(value, dict):
            return value
    raise ValueError("model output is not a JSON object")


# ---------------------------------------------------------------- 근거 찾기

def _units(line: str):
    """줄을 NFC 로 바꿔도 서로 섞이지 않는 조각으로 나눈다: (원문 시작, 원문 끝, 그 조각의 NFC 글).
    이미 NFC 인 줄은 글자 하나가 조각 하나다. 아니면 조합형 한글(초성·중성·종성)과 결합 문자를 앞 글자에 붙인다."""
    if unicodedata.is_normalized("NFC", line):
        for i, ch in enumerate(line):
            yield i, i + 1, ch
        return
    start, group, i, n = 0, "", 0, len(line)
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(line[j]):
            j += 1
        piece = line[i:j]
        if group and _nfc(group + piece) == _nfc(group) + _nfc(piece):
            yield start, i, _nfc(group)
            start, group = i, piece
        else:
            group += piece
        i = j
    if group:
        yield start, n, _nfc(group)


def _fold(line: str) -> tuple[str, list[int], list[int]]:
    """줄을 NFC·공백 한 칸으로 접은 글과, 접은 글자마다 원문에서의 [시작, 끝)."""
    chars, starts, ends = [], [], []
    for s, e, text in _units(line):
        for ch in text:
            if not ch.isspace():
                chars.append(ch)
            elif chars and chars[-1] == " ":
                ends[-1] = e
                continue
            else:
                chars.append(" ")
            starts.append(s)
            ends.append(e)
    return "".join(chars), starts, ends


class Paragraph:
    """문단 원문 하나에서 근거를 여러 번 찾는다. 줄을 접은 결과는 한 번만 만든다."""

    def __init__(self, quote: str):
        self.quote = quote
        self._lines: list[tuple[int, str, list[int], list[int]]] | None = None
        self._bmp_only = all(ord(ch) < 0x10000 for ch in quote)

    def _folded(self):
        if self._lines is None:
            self._lines, pos = [], 0
            for raw in self.quote.splitlines(keepends=True):
                body = raw.rstrip(_LINE_ENDS)
                if body.strip():
                    self._lines.append((pos, *_fold(body)))
                pos += len(raw)
        return self._lines

    def _utf16(self, index: int) -> int:
        return index if self._bmp_only else utf16_len(self.quote[:index])

    def locate(self, evidence) -> Evidence | None:
        """모델이 낸 근거를 원문에서 찾아 원문 구간으로 돌려준다. 없으면 None."""
        if not isinstance(evidence, str):
            return None
        needle = _squash(evidence)
        if not needle:
            return None
        for offset, folded, starts, ends in self._folded():
            k = folded.find(needle)
            if k < 0:
                continue
            start, end = offset + starts[k], offset + ends[k + len(needle) - 1]
            return Evidence(self._utf16(start), self._utf16(end), self.quote[start:end])
        return None


def locate(quote: str, evidence: str) -> Evidence | None:
    return Paragraph(quote).locate(evidence)


# ---------------------------------------------------------------- 카드

def mapping_prompt(a: Side, b: Side) -> str:
    return prompts.fill(prompts.MAPPING_PROMPT, {"a": side_payload(a), "b": side_payload(b)})


def _prose(value, what: str) -> str:
    """idea·difference: 없거나 null 이면 빈 글, 문자열이 아니면 모양 오류."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{what} is not a string")
    return _squash(value)


def _item(raw, pa: Paragraph, pb: Paragraph) -> MappingItem | None:
    if not isinstance(raw, dict) or not all(isinstance(raw.get(k), str) and raw[k].strip() for k in _ITEM_KEYS):
        return None
    a_item, b_item = _squash(raw["a_item"]), _squash(raw["b_item"])
    if utf16_len(a_item) > ITEM_NAME_MAX or utf16_len(b_item) > ITEM_NAME_MAX:
        return None
    ea, eb = pa.locate(raw["a_evidence"]), pb.locate(raw["b_evidence"])
    if ea is None or eb is None or ea.end - ea.start > EVIDENCE_MAX or eb.end - eb.start > EVIDENCE_MAX:
        return None
    return MappingItem(a_item, b_item, ea, eb)


def build_card(data: dict, a: Side, b: Side) -> MappingOutcome:
    """모델이 낸 JSON 객체에 카드 규칙을 적용한다."""
    if "card" not in data:
        raise ValueError("model output has no card")
    raw = data["card"]
    if raw is None:
        return MappingOutcome(None, DECLINED, 0)
    if not isinstance(raw, dict) or not isinstance(raw.get("mapping"), list):
        raise ValueError("card has no mapping list")
    idea, difference = _prose(raw.get("idea"), "idea"), _prose(raw.get("difference"), "difference")

    pa, pb = Paragraph(a.quote), Paragraph(b.quote)
    kept, seen, dropped = [], set(), 0
    for entry in raw["mapping"]:
        item = _item(entry, pa, pb)
        if item is None:
            dropped += 1
            continue
        spans = (item.a_evidence.start, item.a_evidence.end, item.b_evidence.start, item.b_evidence.end)
        if spans in seen:
            continue
        seen.add(spans)
        kept.append(item)
    dropped = min(dropped, DROPPED_MAX)

    if not idea or utf16_len(idea) > IDEA_MAX:
        return MappingOutcome(None, EMPTY_IDEA, dropped)
    if not difference or utf16_len(difference) > DIFFERENCE_MAX:
        return MappingOutcome(None, EMPTY_DIFFERENCE, dropped)
    if len(kept) < MIN_ITEMS:
        return MappingOutcome(None, TOO_FEW_ITEMS, dropped)
    return MappingOutcome(Card(idea, tuple(kept[:MAX_ITEMS]), difference), None, dropped)


def write_card(complete: Callable[[str], str], a: Side, b: Side) -> MappingOutcome:
    """문단 쌍 하나의 카드. complete(prompt) 는 모델 응답 글을 그대로 돌려준다."""
    return build_card(parse_object(complete(mapping_prompt(a, b))), a, b)
