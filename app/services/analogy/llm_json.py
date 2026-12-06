"""모델이 낸 글에서 JSON 을 뽑는다. 글 전체가 JSON 이면 그것, 아니면 코드 펜스 안의 것, 그래도 없으면 글에서 처음 읽히는 JSON 객체·배열이다.

비슷한 개념 추천의 네 LLM 단계(가상 대응·고르기·대응 작성·검사)가 함께 쓴다. 앞의 `{` 가 깨졌으면 그 뒤의 객체를 본다.
괄호가 MAX_DEPTH 겹을 넘게 열린 출력은 읽지 않는다 (이 단계들의 답은 네 겹을 넘지 않는다). 깊은 중첩은 json 이 RecursionError 를 내거나,
열린 괄호마다 다시 읽느라 글 길이의 제곱만큼 시간이 걸린다. 그래도 나는 RecursionError 는 깨진 JSON 과 같이 다룬다.
"""

import json
import re

_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.S)
_BROKEN = (ValueError, RecursionError)          # json.JSONDecodeError 는 ValueError 다
MAX_DEPTH = 200


def _too_deep(text: str) -> bool:
    """닫히지 않은 괄호가 MAX_DEPTH 겹을 넘는 곳이 있는가. 문자열 안의 괄호도 센다 (넉넉한 쪽으로 어림한다)."""
    depth = 0
    for ch in text:
        if ch in "{[":
            depth += 1
            if depth > MAX_DEPTH:
                return True
        elif ch in "}]" and depth:
            depth -= 1
    return False


def _first_json(text: str):
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = dec.raw_decode(text, i)
            except _BROKEN:
                continue
            if isinstance(value, (dict, list)):
                return value
    return None


def extract_json(text: str):
    """글에서 첫 JSON 객체·배열. 못 뽑으면 None."""
    if not text or _too_deep(text):
        return None
    try:
        value = json.loads(text)
    except _BROKEN:
        value = None
    if isinstance(value, (dict, list)):
        return value
    for m in _FENCE.finditer(text):
        v = _first_json(m.group(1))
        if v is not None:
            return v
    return _first_json(text)


def extract_object(text) -> dict:
    """글에서 JSON 객체 하나. 글이 아니거나, JSON 을 읽지 못했거나, 읽은 것이 객체가 아니면(배열) ValueError."""
    data = extract_json(text) if isinstance(text, str) else None
    if not isinstance(data, dict):
        raise ValueError("model output is not a JSON object")
    return data


def has_lone_surrogate(s: str) -> bool:
    """짝 없는 surrogate 가 들었는가 (JSON 의 \\ud83d 같은 이스케이프가 만든다). 이런 글은 UTF-8 로 내보낼 수 없다."""
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def render_prompt(template: str, obj) -> str:
    """템플릿의 마지막 {{INPUT}} 자리에 입력을 JSON 한 줄로 넣는다. 입력 안의 글은 자리표시자로 해석되지 않는다."""
    head, _, tail = template.rpartition("{{INPUT}}")
    return head + json.dumps(obj, ensure_ascii=False) + tail
