"""모델이 낸 글에서 JSON 을 뽑는다. 코드 펜스 안의 것을 먼저 보고, 없으면 글 전체에서 처음 나오는 JSON 객체·배열을 찾는다."""

import json
import re

_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.S)


def _first_json(text: str):
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = dec.raw_decode(text, i)
            except ValueError:
                continue
            if isinstance(value, (dict, list)):
                return value
    return None


def extract_json(text: str):
    """글에서 첫 JSON 객체·배열. 못 뽑으면 None."""
    if not text:
        return None
    for m in _FENCE.finditer(text):
        v = _first_json(m.group(1))
        if v is not None:
            return v
    return _first_json(text)


def render_prompt(template: str, obj) -> str:
    """템플릿의 마지막 {{INPUT}} 자리에 입력을 JSON 한 줄로 넣는다. 입력 안의 글은 자리표시자로 해석되지 않는다."""
    head, _, tail = template.rpartition("{{INPUT}}")
    return head + json.dumps(obj, ensure_ascii=False) + tail
