r"""문단 쌍의 대응 카드 쓰기와 근거 대조 (generateAnalogyMapping, profile analogy-map-llm-1).

모델이 쓴 카드를 그대로 믿지 않는다. 대응 항목의 근거를 문단 원문에서 찾아 원문 구간으로 바꾸고, 찾지 못한 항목은 버린다.

문단 원문(Side.quote)은 NFC 여야 한다. 요청 검사가 NFC 가 아닌 노트 본문을 거절하므로 여기에는 NFC 만 온다. 아니면 ValueError 다.

근거 찾기 (locate)
  - 모델이 낸 근거를 NFC, 이어진 공백 한 칸으로 맞추고, 원문도 이어진 공백을 한 칸으로 접은 뒤 줄 하나 안에서 부분 문자열로 찾는다.
    그 밖의 차이(대소문자, `**` 같은 기호, 말줄임, 여러 칸을 `|` 없이 이어 붙인 것)는 허용하지 않는다.
  - 줄은 문단 분할과 같이 `\r\n`·`\n`·`\r` 에서만 나눈다. 근거는 줄을 넘지 않는다. 두 줄에 걸친 인용은 찾지 못한 것으로 본다
    (계약: 근거는 줄바꿈을 포함하지 않는다).
  - 코드 블록 밖의 제목 줄(`#` ~ `######`)에서는 찾지 않는다. 제목은 그 항목이 하는 일을 말하지 않는다. 같은 구절이 제목과 본문에
    있으면 본문의 것이 근거다. 코드 블록은 문단 원문만 보고 가리므로, 문단이 코드 블록 중간에서 시작하면 그 안의 `#` 줄도 빠진다.
  - 같은 구절이 여러 번 나오면 첫 위치다.
  - 모델이 JSON 에 역슬래시를 하나만 써서(`"\theta 가 …"`) 제어 문자로 읽힌 근거(탭 + `heta 가 …`)는 먼저 그 제어 문자를
    역슬래시와 글자(`\t`)로 되돌려 찾는다. 되돌린 글이 원문에 없을 때, 근거의 앞(뒤)에서 지운 공백에 제어 문자가 있었다면
    찾은 구간의 바로 앞(뒤)이 공백이거나 줄의 끝일 때만 받는다 (단어 중간부터 잘린 근거를 받지 않는다).
  - 돌려주는 Evidence 는 원문 quote 의 실제 구간이다. start·end 는 quote 기준 UTF-16 code unit, text 는 그 구간의 원문 글자다.

카드 규칙 (write_card)
  - 네 값(a_item, b_item, a_evidence, b_evidence) 가운데 빈 것이 있거나, 근거를 한쪽이라도 찾지 못했거나,
    항목 이름이 80자·근거가 1000자를 넘는 항목은 버리고 dropped_items 에 센다 (계약 상한 10 에서 멈춘다).
  - 양쪽 근거 구간이 앞 항목과 똑같은 항목은 같은 짝의 반복이라 세지 않고 뺀다.
  - 남은 항목이 셋을 넘으면 앞의 셋만 쓴다.
  - idea 가 비었거나 300자를 넘으면 empty_idea, difference 가 비었거나 500자를 넘으면 empty_difference,
    남은 항목이 둘 미만이면 too_few_items 로 카드 없음이다. 긴 글은 자르지 않는다 (잘린 문장을 카드에 싣지 않는다).
  - 모델이 card 를 null 로 답하면 declined 다.
  - JSON 객체는 읽혔는데 card 가 없거나 card·mapping·idea·difference 의 모양이 어긋나면 invalid_format 으로 카드 없음이다.
  - 모델 출력에서 JSON 객체를 읽지 못하면 ValueError 다 (부르는 쪽이 502 로 바꾼다).
길이는 UTF-16 code unit 으로 센다 (code point 로 세는 쪽보다 같거나 엄격하다).
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

from . import prompts
from .llm_json import extract_object, has_lone_surrogate
from .segment import fenced_line_numbers, heading, split_lines

IDEA_MAX = 300
DIFFERENCE_MAX = 500
ITEM_NAME_MAX = 80
EVIDENCE_MAX = 1000
MIN_ITEMS = 2
MAX_ITEMS = 3
DROPPED_MAX = 10

DECLINED = "declined"
INVALID_FORMAT = "invalid_format"
EMPTY_IDEA = "empty_idea"
EMPTY_DIFFERENCE = "empty_difference"
TOO_FEW_ITEMS = "too_few_items"

_ITEM_KEYS = ("a_item", "b_item", "a_evidence", "b_evidence")
# JSON 이스케이프가 만드는 제어 문자 → 역슬래시를 하나만 쓴 모델이 적으려던 두 글자 (\theta → 탭 + heta)
_ESCAPES = {"\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_ESCAPED = re.compile("[\b\f\n\r\t]")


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

def _squash(s: str) -> str:
    """NFC, 이어진 공백은 한 칸, 앞뒤 공백 없음."""
    return " ".join(unicodedata.normalize("NFC", s).split())


def _has_control(s: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" for ch in s)


def _require_nfc(quote: str):
    if not unicodedata.is_normalized("NFC", quote):
        raise ValueError("paragraph quote is not NFC")


def utf16_len(s: str) -> int:
    return len(s.encode("utf-16-le", "surrogatepass")) // 2


def side_payload(side: Side) -> dict:
    """지시문에 넣는 문단 한쪽의 모양."""
    return {"topic": side.topic, "heading_path": list(side.heading_path), "text": side.quote}


def parse_object(text) -> dict:
    """모델이 낸 글에서 JSON 객체 하나 (llm_json.extract_object). 읽지 못했거나 객체가 아니면 ValueError."""
    return extract_object(text)


# ---------------------------------------------------------------- 근거 찾기

def _fold(line: str) -> tuple[str, list[int], list[int]]:
    """줄(NFC)의 이어진 공백을 한 칸으로 접은 글과, 접은 글자마다 원문에서의 [시작, 끝)."""
    chars, starts, ends = [], [], []
    for i, ch in enumerate(line):
        if not ch.isspace():
            chars.append(ch)
        elif chars and chars[-1] == " ":
            ends[-1] = i + 1
            continue
        else:
            chars.append(" ")
        starts.append(i)
        ends.append(i + 1)
    return "".join(chars), starts, ends


class Paragraph:
    """문단 원문(NFC) 하나에서 근거를 여러 번 찾는다. 줄을 접은 결과는 한 번만 만든다. NFC 가 아니면 ValueError."""

    def __init__(self, quote: str):
        _require_nfc(quote)
        self.quote = quote
        self._lines: list[tuple[int, str, list[int], list[int]]] | None = None
        self._bmp_only = all(ord(ch) < 0x10000 for ch in quote)

    def _folded(self):
        """근거를 찾는 줄: (줄의 시작 위치, 접은 글, 접은 글자의 원문 시작들, 끝들). 빈 줄과 코드 블록 밖의 제목 줄은 없다."""
        if self._lines is None:
            spans = split_lines(self.quote)
            lines = [self.quote[a:b] for a, b in spans]
            fenced = fenced_line_numbers(lines)
            self._lines = [(spans[i][0], *_fold(ln)) for i, ln in enumerate(lines)
                           if ln.strip() and (i in fenced or heading(ln) is None)]
        return self._lines

    def _utf16(self, index: int) -> int:
        return index if self._bmp_only else utf16_len(self.quote[:index])

    def _find(self, needle: str, edge_before: bool = False, edge_after: bool = False) -> Evidence | None:
        """접은 줄에서 needle 의 첫 위치. edge_before(after) 면 그 구간의 바로 앞(뒤)이 공백이거나 줄의 끝인 위치만 받는다."""
        n = len(needle)
        for offset, folded, starts, ends in self._folded():
            k = folded.find(needle)
            while k >= 0:
                e = k + n
                if (not edge_before or k == 0 or folded[k - 1] == " ") and (not edge_after or e == len(folded) or folded[e] == " "):
                    start, end = offset + starts[k], offset + ends[e - 1]
                    return Evidence(self._utf16(start), self._utf16(end), self.quote[start:end])
                k = folded.find(needle, k + 1)
        return None

    def locate(self, evidence) -> Evidence | None:
        """모델이 낸 근거를 원문에서 찾아 원문 구간으로 돌려준다. 없으면 None."""
        if not isinstance(evidence, str):
            return None
        needle = _squash(evidence)
        if not needle:
            return None
        if _ESCAPED.search(evidence):               # 역슬래시를 하나만 쓴 이스케이프였을 수 있다. 되돌린 글이 원문에 있으면 그것이 근거다
            found = self._find(_squash(_ESCAPED.sub(lambda m: _ESCAPES[m.group()], evidence)))
            if found is not None:
                return found
        head, tail = evidence[:len(evidence) - len(evidence.lstrip())], evidence[len(evidence.rstrip()):]
        return self._find(needle, _has_control(head), _has_control(tail))


def locate(quote: str, evidence: str) -> Evidence | None:
    return Paragraph(quote).locate(evidence)


# ---------------------------------------------------------------- 카드

def mapping_prompt(a: Side, b: Side) -> str:
    return prompts.fill(prompts.MAPPING_PROMPT, {"a": side_payload(a), "b": side_payload(b)})


def _prose(value) -> str | None:
    """idea·difference: 없거나 null 이면 빈 글. 문자열이 아니거나 짝 없는 surrogate 가 들었으면 모양 오류(None)."""
    if value is None:
        return ""
    if not isinstance(value, str) or has_lone_surrogate(value):
        return None
    return _squash(value)


def _item(raw, pa: Paragraph, pb: Paragraph) -> MappingItem | None:
    if not isinstance(raw, dict) or not all(isinstance(raw.get(k), str) and raw[k].strip() for k in _ITEM_KEYS):
        return None
    a_item, b_item = _squash(raw["a_item"]), _squash(raw["b_item"])
    if utf16_len(a_item) > ITEM_NAME_MAX or utf16_len(b_item) > ITEM_NAME_MAX or has_lone_surrogate(a_item + b_item):
        return None
    ea, eb = pa.locate(raw["a_evidence"]), pb.locate(raw["b_evidence"])
    if ea is None or eb is None or ea.end - ea.start > EVIDENCE_MAX or eb.end - eb.start > EVIDENCE_MAX:
        return None
    return MappingItem(a_item, b_item, ea, eb)


def build_card(data: dict, a: Side, b: Side) -> MappingOutcome:
    """모델이 낸 JSON 객체에 카드 규칙을 적용한다."""
    pa, pb = Paragraph(a.quote), Paragraph(b.quote)
    raw = data.get("card")
    if raw is None and "card" in data:
        return MappingOutcome(None, DECLINED, 0)
    if not isinstance(raw, dict) or not isinstance(raw.get("mapping"), list):
        return MappingOutcome(None, INVALID_FORMAT, 0)
    idea, difference = _prose(raw.get("idea")), _prose(raw.get("difference"))
    if idea is None or difference is None:
        return MappingOutcome(None, INVALID_FORMAT, 0)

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
    _require_nfc(a.quote)                           # 모델을 부르기 전에 본다
    _require_nfc(b.quote)
    return build_card(parse_object(complete(mapping_prompt(a, b))), a, b)
