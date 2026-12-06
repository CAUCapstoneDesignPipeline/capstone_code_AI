"""전에 배운 내용 알림 테스트의 공용 도우미: 지어낸 노트 기록과 설정."""

import copy
import json
from pathlib import Path

CONFIGS = Path(__file__).parents[2] / "experiments" / "reminder" / "configs"
R0 = json.loads((CONFIGS / "r0.json").read_text(encoding="utf-8"))


def u16(text: str, i: int) -> int:
    return len(text[:i].encode("utf-16-le")) // 2


def note(nid, topic, when, title, body, keys=(), topic_name=None):
    """keys 의 낱말을 본문에서 모두 찾아 개념 기록을 만든다 (위치는 UTF-16)."""
    concepts = []
    for label in keys:
        ms, start = [], 0
        while True:
            i = body.find(label, start)
            if i < 0:
                break
            ms.append({"start": u16(body, i), "end": u16(body, i + len(label)), "surface": label})
            start = i + len(label)
        concepts.append({"label": label, "key": label.lower(), "mentions": ms[:20]})
    return {"id": nid, "topic": topic, "topicName": topic_name or (topic and topic.upper()), "when": when,
            "title": title, "body": body, "concepts": concepts}


def config(**over):
    """r0 위에 절 단위로 덮어쓴다: config(common={"min_hub": 2}, max_marks=3)."""
    c = copy.deepcopy(R0)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k].update(v)
        else:
            c[k] = v
    return c
