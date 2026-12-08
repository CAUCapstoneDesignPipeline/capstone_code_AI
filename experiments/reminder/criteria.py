"""전에 배운 내용 알림: 노트 하나에서 표시할 키워드를 고르는 기준. 나중에 BE(Java)로 그대로 옮길 수 있게 규칙을 단순하고 결정적으로 쓴다.

  marks(note, notes, config, dismissed=frozenset(), trace=None, decisions=None) -> list[dict]

BE 가 가진 것만 쓴다: 노트의 제목·본문·주제·작성 시각과 노트마다 추출된 개념(label, key, mentions 최대 20개). 점수(confidence)는 쓰지 않는다.
이 모듈의 함수는 파일을 읽거나 쓰지 않는다. 맨 아래의 main 만 파일을 다룬다.

note 의 모양: {"id", "topic": 문자열|None, "when": 정수|None, "title", "body", "concepts": [{"label", "key", "mentions": [{"start", "end", "surface"}]}]}
  start·end 는 본문의 UTF-16 코드 단위 위치다. 이 모듈은 안쪽에서 파이썬 글자 위치로 바꿔 쓰고, 결과의 문장 위치는 다시 UTF-16 으로 돌려 준다.

규칙 (config 의 이름은 configs/r0.json 을 본다)
 1. 색인: df[key] = key 를 가진 노트 수(전체 노트), topics[key] = key 가 나오는 서로 다른 주제 수(주제가 없는 노트는 세지 않는다).
 2. 지금 노트 N 의 개념 key 마다 예전 노트 O 후보: 주제가 다르고(주제 없음은 주제 있는 노트와 다르고, 없음끼리는 견주지 않는다),
    O 에 같은 key 가 있고, 시점이 맞다. when 이 둘 다 수이면 O < N - window 는 "earlier", |차이| <= window 는 "unknown", O 가 나중이면 뺀다.
    하나라도 없으면 "unknown".
 3. 흔한 개념: df[key] > max(min_hub, floor(전체 노트 수 * hub_ratio)) 이거나 (max_topics 가 수일 때) topics[key] > max_topics 이면 뺀다.
    모양: 글자 수(파이썬 글자 = 코드 포인트) < min_chars, 공백 없는 key 가 single_token_min_chars 미만, ASCII 만으로 된 key 가 ascii_min_chars 미만,
    deny 에 든 key 는 뺀다. 한글만으로 된(script hangul) 공백 없는 key 가 hangul_single_min_chars 미만이면 뺀다.
 3a. 같은 뜻인지 (sense, 켜진 문턱만 본다. 아래 집합은 모두 df <= max_df 인 key 만 센다):
    shared = N 과 O 가 함께 가진 key 수(표시할 key 제외) < min_shared 이면 그 O 를 뺀다.
    topic_overlap = 두 주제가 함께 가진 key 수 / 두 주제 중 작은 쪽의 key 수 < min_topic_overlap 이면 뺀다 (어느 한쪽 주제가 없으면 보지 않는다).
    key_context = 과목마다 key 를 가진 노트들에 함께 나오는 key 의 합집합(N 쪽은 N 의 key, O 쪽은 O 의 key 를 더한다)끼리의
    교집합 크기 / 작은 쪽 크기 < min_key_context 이면 뺀다 (한쪽이 비면 0).
 3b. 판정을 입력으로 받는 경로 (decisions 를 주고 sense.decision.enabled 가 켜졌을 때만): 키워드마다 먼저 3a 의 sense 거르기(6번 기준)를 적용하지 않고 2~5 를 거쳐 7 의
    가장 좋은 예전 노트를 구한다. 이 (지금 노트, key, 예전 노트, 지금 문장 글, 예전 문장 글) 쌍이 판정을 물은 쌍이다. 그 쌍에 쓸 수 있는 판정이 있으면
    (쌍과 sense.decision.prompt_version 이 같고 두 확률이 모두 있다) 그 키워드는 판정만으로 정한다: 같은 개념 확률 >= min_sense 이고 설명 확률 >= min_explains 이면
    그 쌍을 후보로 두고, 아니면 그 키워드는 표시하지 않는다 (다른 예전 노트로 넘어가지 않는다). 쌍은 두 문장의 글(앞뒤 공백 그대로)로 알아본다.
    쓸 수 있는 판정이 없으면 (판정 없음, 한 질문만 답이 있음, 문장이 바뀜, prompt_version 이 다름) 그 키워드는 3a 를 적용한 지금의 계산 그대로다.
    정렬과 상한(8)은 그대로다. decisions 가 없거나 비었거나 enabled 가 false 이면 이 경로는 없고 결과와 trace 는 3a 만 본 것과 같다.
 4. "설명한 노트"는 켜진 조건 가운데 하나라도 맞으면 통과한다: 제목에 key(title: off|equals|token|substring), O 본문의 heading_max_level 이하 제목줄 안의 언급,
    O 안에서 언급 수 상위 mention_top_k 개 key 이고 언급 수 >= min_mentions (동률은 key 오름차순), definition 이면 O 에 정의 꼴의 문장이 있음(5 의 제외 규칙을 거친 문장).
 5. 예전 문장: key 의 언급이 든 문장 가운데 (skip_headings 이면 제목줄 제외) (min_chars 미만 제외) (skip_patterns 에 걸린 문장 제외) 맨 앞,
    또는 definition_first 이면 정의 꼴의 맨 앞, 없으면 맨 앞. definition_only 이면 정의 꼴의 맨 앞, 없으면 그 O 는 후보가 아니다.
    남는 문장이 없으면 그 O 는 후보가 아니다. 문장 규칙은 split_sentences 의 설명을 본다.
    정의 꼴 패턴의 {K} 는 key(이스케이프), {V} 는 받침 없는 한글 음절 한 글자. 패턴과 skip_patterns 는 대소문자를 가리지 않는다.
    sense 문턱이 하나라도 켜지면 features 에 shared, topic_overlap, key_context 가 더해진다.
 6. 표시 전용 점수: w.title*제목에 있음 + w.heading*제목줄에 있음 + w.definition*정의 꼴 + w.mentions*min(언급 수, cap)/cap + w.bold*굵은 글씨 안에 있음.
    score < score.min 이면 뺀다. 점수는 소수 여섯째 자리에서 반올림한다.
 7. key 마다 가장 좋은 O 하나: score 내림차순, 언급 수 내림차순, when 오름차순(없음은 뒤), id 오름차순.
 8. dismissed 의 key 를 빼고 score 내림차순, 예전 노트 언급 수 내림차순, key 오름차순으로 정렬해 max_marks 개.
    rank.current 가 비어 있지 않으면 이 정렬 키 앞에 목록의 순서대로 지금 노트에서의 비중을 둔다 (모두 내림차순, 0/1 또는 언급 수):
    title = key 가 지금 노트 제목에 있다(token 방식), heading = 지금 노트에서 key 의 언급 가운데 제목줄(#) 안에 있는 것이 있다,
    bold = 그 언급 가운데 굵은 글씨 안에 있는 것이 있다, mentions = 지금 노트에서 key 의 언급 수, title_or_heading = title 또는 heading.
    이때 표시의 features 에 current{title, heading, bold, mentions} 가 더해진다. 비어 있으면 위의 정렬과 출력이 그대로다.
    candidates() 는 상한으로 자르기 전의 정렬된 목록이고 marks() 는 그 앞 max_marks 개다.

선택 인자 trace: 리스트를 주면 키워드가 빠진 이유를 사건으로 덧붙인다 ({"noteId", "key", "reason", ...}). 결과는 바뀌지 않는다. 이유:
  dismissed, shape(detail), common_df, common_topics, same_topic·later·topic_overlap·key_context·not_explained·no_sentence·min_score·decision(sourceId, 판정이 통과시키지 않아 그 키워드를 뺌),
  outranked(sourceId, by), skipped_sentence(sourceId, kind, definition), capped(rank.current 가 켜져 있으면 current 도). 고정 입력(parity)이 가려야 할 경우를 세는 데 쓴다.
  3b 에서 쓸 수 있는 판정이 있는 키워드는 가장 좋은 쌍을 조용히(quiet) 고르므로, 판정이 통과시킨 키워드에는 예전 노트마다의 사건(3a 의 이유, outranked 등)이
  남지 않고 판정이 거른 키워드에는 decision 하나만 남는다. 3a 만 본 trace 보다 사건이 적다 (결과는 같은 규칙 그대로다).

timing.source 는 서버가 when 을 무엇으로 채우는지 적어 두는 값이다: "when"(기본, 노트의 when), "term"(최상위 주제의 수강 학기 순번), "created"(노트 작성 시각, 초).
이 모듈은 값을 쓰지 않고 늘 노트의 when 을 견준다. 허용 값만 검사한다.

  python -m experiments.reminder.criteria --out OUT --config configs/r0.json --split tune [--run r0]
"""

import argparse
import bisect
import copy
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

DEFAULTS = {
    "name": "",
    "description": "",
    "max_marks": 5,
    "timing": {"window": 0, "source": "when"},
    "common": {"min_hub": 5, "hub_ratio": 0.15, "max_topics": None},
    "shape": {"min_chars": 2, "single_token_min_chars": 0, "ascii_min_chars": 0, "hangul_single_min_chars": 0, "deny": []},
    "explained": {"title": "token", "heading_max_level": 0, "mention_top_k": 0, "min_mentions": 0, "definition": False},
    "sentence": {"mode": "first", "skip_headings": False, "min_chars": 0, "skip_patterns": [],
                 "definition_patterns": [r"{K}\s*(은|는|이란|란)\s", r"{K}\s*[:：]"]},
    "score": {"min": 0, "cap": 5, "weights": {"title": 0.0, "heading": 0.0, "definition": 0.0, "mentions": 0.0, "bold": 0.0}},
    "sense": {"max_df": 15, "min_shared": 0, "min_topic_overlap": 0.0, "min_key_context": 0.0,
              "decision": {"enabled": False, "prompt_version": "reminder-sense-1", "min_sense": 0.9, "min_explains": 0.9}},
    "rank": {"current": []},
}
TITLE_MODES = ("off", "equals", "token", "substring")
RANK_CURRENT = ("title", "heading", "bold", "mentions", "title_or_heading")
TIMING_SOURCES = ("when", "term", "created")
SENTENCE_MODES = ("first", "definition_first", "definition_only")
TIMINGS = ("earlier", "unknown")


def resolve_config(config: dict) -> dict:
    """기본값 위에 config 를 얹는다. 모르는 이름은 오타일 수 있어 거절한다."""
    def merge(base, over, path):
        out = copy.deepcopy(base)
        for k, v in over.items():
            if k not in base:
                raise ValueError(f"설정에 모르는 이름이 있다: {path}{k}")
            out[k] = merge(base[k], v, f"{path}{k}.") if isinstance(base[k], dict) and isinstance(v, dict) else copy.deepcopy(v)
        return out
    cfg = merge(DEFAULTS, config, "")
    if cfg["explained"]["title"] not in TITLE_MODES:
        raise ValueError(f"explained.title 은 {TITLE_MODES} 중 하나다")
    if cfg["sentence"]["mode"] not in SENTENCE_MODES:
        raise ValueError(f"sentence.mode 는 {SENTENCE_MODES} 중 하나다")
    if cfg["score"]["cap"] <= 0:
        raise ValueError("score.cap 은 양수다")
    if cfg["sense"]["max_df"] < 1:
        raise ValueError("sense.max_df 는 1 이상이다")
    dec = cfg["sense"]["decision"]
    if not isinstance(dec["enabled"], bool):
        raise ValueError("sense.decision.enabled 는 true 나 false 다")
    if not isinstance(dec["prompt_version"], str) or not dec["prompt_version"]:
        raise ValueError("sense.decision.prompt_version 은 빈 글이 아니다")
    if not _is_probability(dec["min_sense"]) or not _is_probability(dec["min_explains"]):
        raise ValueError("sense.decision.min_sense, min_explains 는 0 이상 1 이하 수다")
    if cfg["timing"]["source"] not in TIMING_SOURCES:
        raise ValueError(f"timing.source 는 {TIMING_SOURCES} 중 하나다")
    cur = cfg["rank"]["current"]
    if not isinstance(cur, list) or any(v not in RANK_CURRENT for v in cur) or len(set(cur)) != len(cur):
        raise ValueError(f"rank.current 는 {RANK_CURRENT} 에서 겹치지 않게 고른 목록이다")
    return cfg


# ---------------------------------------------------------------- 글 다루기

def norm(s: str) -> str:
    """NFC, 연속 공백 한 칸, 양끝 공백 제거, 소문자. key 와 제목 비교에 같이 쓴다."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip().lower()


class Utf16:
    """본문의 파이썬 글자 위치 <-> UTF-16 코드 단위 위치. 이모지처럼 두 단위를 차지하는 글자만 따로 기억한다."""

    def __init__(self, text: str):
        self.astral = [i for i, ch in enumerate(text) if ord(ch) > 0xFFFF]
        self._at16 = [a + j for j, a in enumerate(self.astral)]

    def to16(self, i: int) -> int:
        return i + bisect.bisect_left(self.astral, i)

    def to_py(self, u: int) -> int:
        return u - bisect.bisect_left(self._at16, u)


_MARKERS = (re.compile(r">[ \t]?"), re.compile(r"#{1,6}[ \t]+"), re.compile(r"[-*+][ \t]+"), re.compile(r"\d+\.[ \t]+"))
_HEADING_MARKER = 1


def _strip_markers(raw: str) -> tuple[int, int, int]:
    """줄에서 앞의 마크다운 표시(>, #, -, *, +, 1.)와 양끝 공백을 뗀 구간 (시작, 끝)과 제목 수준(제목줄이 아니면 0)."""
    i, level = 0, 0
    while True:
        j = i
        while j < len(raw) and raw[j] in " \t":
            j += 1
        m, which = None, -1
        for which, pat in enumerate(_MARKERS):
            m = pat.match(raw, j)
            if m:
                break
        if not m:
            i = j
            break
        if which == _HEADING_MARKER:
            level = len(m.group().strip())
        i = m.end()
    return i, len(raw.rstrip()), level


def split_sentences(body: str) -> list[tuple[int, int, int]]:
    """본문 -> [(시작, 끝, 제목 수준)] (파이썬 글자 위치, 앞에서부터 차례로).
    줄로 나눈 뒤 줄 안에서 `.` `?` `!` 뒤가 공백이거나 줄 끝이면 끊는다. `|` 로 시작하는 표 줄은 줄 전체가 한 문장이다.
    문장 구간은 앞의 마크다운 표시와 양끝 공백을 뗀 연속 구간이다. 제목 수준은 그 문장이 든 줄이 `#` 제목줄이면 그 개수, 아니면 0."""
    out, pos = [], 0
    for raw in body.split("\n"):
        if raw.lstrip().startswith("|"):
            s = len(raw) - len(raw.lstrip())
            e = len(raw.rstrip())
            if s < e:
                out.append((pos + s, pos + e, 0))
        else:
            i, end, level = _strip_markers(raw)
            s, k = i, i
            while k < end:
                if raw[k] in ".?!" and (k + 1 >= end or raw[k + 1].isspace()):
                    out.append((pos + s, pos + k + 1, level))
                    s = k + 1
                    while s < end and raw[s].isspace():
                        s += 1
                    k = s
                else:
                    k += 1
            if s < end:
                out.append((pos + s, pos + end, level))
        pos += len(raw) + 1
    return out


def heading_texts(body: str) -> list[str]:
    """본문의 제목줄(`#`) 글을 앞에서부터. 앞의 마크다운 표시와 양끝 공백을 뗀다. 표 줄은 제목줄이 아니다."""
    out = []
    for raw in body.split("\n"):
        if raw.lstrip().startswith("|"):
            continue
        i, end, level = _strip_markers(raw)
        if level > 0 and i < end:
            out.append(raw[i:end])
    return out


_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|__(?=\S)(.+?)(?<=\S)__")


def bold_spans(body: str) -> list[tuple[int, int]]:
    """굵은 글씨(`**...**`, `__...__`) 안쪽 구간. 줄을 넘지 않는다."""
    return [(m.start(1), m.end(1)) if m.group(1) is not None else (m.start(2), m.end(2)) for m in _BOLD.finditer(body)]


_NUM_PREFIX = re.compile(r"^\d+(?:-\d+)*\s+")


def title_hit(mode: str, key: str, title: str) -> bool:
    """정규화한 제목에 key 가 있는가. equals 는 제목 앞의 번호("03 ", "03-1 ")를 뗀 뒤 같을 때, token 은 앞뒤가 문자·숫자가 아닐 때."""
    if mode == "off" or not key:
        return False
    if mode == "equals":
        return _NUM_PREFIX.sub("", title, count=1) == key
    if mode == "substring":
        return key in title
    start = 0
    while True:
        i = title.find(key, start)
        if i < 0:
            return False
        j = i + len(key)
        if (i == 0 or not title[i - 1].isalnum()) and (j >= len(title) or not title[j].isalnum()):
            return True
        start = i + 1


def script_of(key: str) -> str:
    """ASCII 만이면 ascii, 한글이 있고 영문자가 없으면 hangul, 그 밖은 mixed."""
    if key.isascii():
        return "ascii"
    has_hangul = any("가" <= c <= "힣" or "ᄀ" <= c <= "ᇿ" or "㄰" <= c <= "㆏" for c in key)
    has_latin = any(c.isascii() and c.isalpha() for c in key)
    return "hangul" if has_hangul and not has_latin else "mixed"


# 받침 없는 한글 음절(가, 개, 갸 ... 히) 399개. "구조다", "함수다" 처럼 받침 없는 명사 뒤의 서술격 "다" 를 "만든다", "있다" 와 가르는 데 쓴다.
OPEN_SYLLABLES = "".join(chr(0xAC00 + 28 * i) for i in range(399))


@lru_cache(maxsize=4096)
def _definition_regex(pattern: str, key: str):
    """{K} 는 key(이스케이프), {V} 는 받침 없는 한글 음절 한 글자의 글자 묶음이다."""
    return re.compile(pattern.replace("{K}", re.escape(key)).replace("{V}", f"[{OPEN_SYLLABLES}]"), re.IGNORECASE)


@lru_cache(maxsize=256)
def _plain_regex(pattern: str):
    return re.compile(pattern, re.IGNORECASE)


def is_definition(patterns: list[str], key: str, text: str) -> bool:
    return any(_definition_regex(p, key).search(text) for p in patterns)


def timing_of(n_when, o_when, window: int):
    """O 가 N 보다 앞서는가: "earlier" | "unknown" | None(O 가 나중이라 제외)."""
    if n_when is None or o_when is None:
        return "unknown"
    if o_when < n_when - window:
        return "earlier"
    if abs(o_when - n_when) <= window:
        return "unknown"
    return None


def topics_differ(a, b) -> bool:
    return a != b


# ---------------------------------------------------------------- 판정 입력

class Decisions:
    """후보 쌍마다의 판정 확률 (3b). pairs 의 키는 (지금 노트 id, key, 예전 노트 id, 지금 문장 글, 예전 문장 글, prompt_version)이고 값은 (같은 개념 확률, 설명 확률)이다.
    확률은 0 이상 1 이하 수이거나 답이 없으면 None 이다. 문턱과 켜짐은 설정의 sense.decision 이 정한다 (여기에는 없다).
    JSON 모양: {"pairs": [{"noteId", "key", "sourceNoteId", "currentSentence", "sourceSentence", "promptVersion", "sense", "explains", ...}]}
    (pairs 의 다른 이름은 읽지 않는다. 사람이 읽는 설명을 넣어도 된다.)"""

    def __init__(self):
        self.pairs: dict[tuple, tuple] = {}

    def __len__(self):
        return len(self.pairs)

    def add(self, note_id: str, key: str, source_id: str, current_text: str, source_text: str, prompt_version: str, sense, explains):
        for v in (sense, explains):
            if v is not None and not _is_probability(v):
                raise ValueError("판정 확률은 0 이상 1 이하 수이거나 None 이다")
        self.pairs[(note_id, key, source_id, current_text, source_text, prompt_version)] = (sense, explains)

    @classmethod
    def from_json(cls, data: dict) -> "Decisions":
        out = cls()
        for p in data["pairs"]:
            out.add(p["noteId"], p["key"], p["sourceNoteId"], p["currentSentence"], p["sourceSentence"], p["promptVersion"], p.get("sense"), p.get("explains"))
        return out

    def lookup(self, note_id: str, key: str, source_id: str, current_text, source_text: str, prompt_version: str):
        """(같은 개념 확률, 설명 확률). 쓸 수 있는 판정이 없으면 None (쌍이 없다, prompt_version 이 다르다, 두 확률 가운데 하나라도 없다)."""
        got = self.pairs.get((note_id, key, source_id, current_text, source_text, prompt_version))
        if got is None or got[0] is None or got[1] is None:
            return None
        return got


def _is_probability(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1


# ---------------------------------------------------------------- 색인

class NoteIndex:
    """노트 하나의 문장·굵은 글씨·언급 위치. 한 번 만들어 두고 쓴다."""

    def __init__(self, note: dict):
        body = note["body"]
        self.note = note
        self.body = body
        self.u16 = Utf16(body)
        self.sentences = split_sentences(body)
        self.starts = [s for s, _, _ in self.sentences]
        self.bold = bold_spans(body)
        self.title = norm(note["title"])
        self._occ: dict[str, list[dict]] = {}

    def text(self, i: int) -> str:
        s, e, _ = self.sentences[i]
        return self.body[s:e]

    def sentence_at(self, pos: int):
        i = bisect.bisect_right(self.starts, pos) - 1
        if i >= 0 and self.sentences[i][0] <= pos < self.sentences[i][1]:
            return i
        return None

    def occurrences(self, concept: dict) -> list[dict]:
        """개념의 언급을 위치 순으로: {"start", "end"(파이썬 글자 위치), "sentence": 문장 번호|None, "bold": bool}"""
        key = concept["key"]
        if key not in self._occ:
            out = []
            for m in sorted(concept["mentions"], key=lambda m: (m["start"], m["end"])):
                s, e = self.u16.to_py(m["start"]), self.u16.to_py(m["end"])
                out.append({"start": s, "end": e, "sentence": self.sentence_at(s),
                            "bold": any(a <= s and e <= b for a, b in self.bold)})
            self._occ[key] = out
        return self._occ[key]


class Corpus:
    """전체 노트의 색인. marks 는 notes 로 목록이나 Corpus 를 받는다 (여러 번 부를 때 Corpus 를 한 번만 만든다)."""

    def __init__(self, notes):
        self.notes = list(notes)
        self.by_id = {n["id"]: n for n in self.notes}
        self.concept = {}                   # 노트 id -> {key: 개념}. 같은 key 가 둘이면 앞의 것
        self.holders = defaultdict(list)    # key -> 그 key 를 가진 노트 id (id 오름차순)
        self.df = Counter()
        self.topic_count = Counter()
        topic_sets = defaultdict(set)
        for n in sorted(self.notes, key=lambda n: n["id"]):
            m = {}
            for c in n["concepts"]:
                m.setdefault(c["key"], c)
            self.concept[n["id"]] = m
            for k in m:
                self.df[k] += 1
                self.holders[k].append(n["id"])
                if n["topic"] is not None:
                    topic_sets[k].add(n["topic"])
        for k, s in topic_sets.items():
            self.topic_count[k] = len(s)
        self._index: dict[str, NoteIndex] = {}
        self._rank: dict[str, dict[str, int]] = {}
        self._topic_keys: dict[int, dict[str, frozenset]] = {}
        self._key_ctx: dict[tuple, frozenset] = {}

    def index(self, note_id: str) -> NoteIndex:
        if note_id not in self._index:
            self._index[note_id] = NoteIndex(self.by_id[note_id])
        return self._index[note_id]

    def topic_keys(self, max_df: int) -> dict[str, frozenset]:
        """주제마다 그 주제 노트들에 나오는 key 가운데 df <= max_df 인 것의 집합. 주제가 없는 노트는 세지 않는다."""
        if max_df not in self._topic_keys:
            acc = defaultdict(set)
            for n in self.notes:
                if n["topic"] is not None:
                    acc[n["topic"]].update(k for k in self.concept[n["id"]] if self.df[k] <= max_df)
            self._topic_keys[max_df] = {t: frozenset(s) for t, s in acc.items()}
        return self._topic_keys[max_df]

    def topic_overlap(self, a, b, max_df: int):
        """두 주제가 함께 가진 key 수 / 두 주제 중 작은 쪽의 key 수 (df <= max_df 인 key 만). 주제가 없거나 key 가 없으면 None."""
        tk = self.topic_keys(max_df)
        if a is None or b is None or not tk.get(a) or not tk.get(b):
            return None
        return len(tk[a] & tk[b]) / min(len(tk[a]), len(tk[b]))

    def key_context(self, key: str, topic, max_df: int) -> frozenset:
        """주제 topic 의 노트 가운데 key 를 가진 노트들에 함께 나오는 key (df <= max_df, key 자신 제외)의 합집합. topic 이 None 이면 빈 집합."""
        ck = (key, topic, max_df)
        if ck not in self._key_ctx:
            acc = set()
            if topic is not None:
                for nid in self.holders.get(key, ()):
                    if self.by_id[nid]["topic"] == topic:
                        acc.update(k for k in self.concept[nid] if k != key and self.df[k] <= max_df)
            self._key_ctx[ck] = frozenset(acc)
        return self._key_ctx[ck]

    def rank(self, note_id: str) -> dict[str, int]:
        """노트 안에서 언급 수 많은 순(같으면 key 오름차순)의 순위. 0 부터."""
        if note_id not in self._rank:
            ordered = sorted(self.concept[note_id].items(), key=lambda kv: (-len(kv[1]["mentions"]), kv[0]))
            self._rank[note_id] = {k: i for i, (k, _) in enumerate(ordered)}
        return self._rank[note_id]


# ---------------------------------------------------------------- 표시 고르기

def common_reason(corpus: Corpus, key: str, cfg: dict):
    """흔한 키워드면 이유("common_df" | "common_topics"), 아니면 None."""
    c = cfg["common"]
    if corpus.df[key] > max(c["min_hub"], math.floor(len(corpus.notes) * c["hub_ratio"])):
        return "common_df"
    if c["max_topics"] is not None and corpus.topic_count[key] > c["max_topics"]:
        return "common_topics"
    return None


def passes_common(corpus: Corpus, key: str, cfg: dict) -> bool:
    return common_reason(corpus, key, cfg) is None


def shape_reason(key: str, cfg: dict, deny: frozenset):
    """모양이 안 맞으면 이유(min_chars | deny | single_token | ascii | hangul_single), 맞으면 None."""
    s = cfg["shape"]
    n = len(key)
    if n < s["min_chars"]:
        return "min_chars"
    if key in deny:
        return "deny"
    if s["single_token_min_chars"] and " " not in key and n < s["single_token_min_chars"]:
        return "single_token"
    if s["ascii_min_chars"] and key.isascii() and n < s["ascii_min_chars"]:
        return "ascii"
    if s["hangul_single_min_chars"] and " " not in key and script_of(key) == "hangul" and n < s["hangul_single_min_chars"]:
        return "hangul_single"
    return None


def passes_shape(key: str, cfg: dict, deny: frozenset) -> bool:
    return shape_reason(key, cfg, deny) is None


def explained_by(corpus: Corpus, o_id: str, key: str, cfg: dict) -> list[str]:
    """O 가 key 를 설명한 노트인 이유들 (title, heading, top_k, definition 의 순서). 비어 있으면 설명한 노트가 아니다.
    definition 은 O 에 정의 꼴(sentence.definition_patterns)의 문장이 있을 때다 (문장 고르기의 skip 규칙을 거친 문장만 본다)."""
    e = cfg["explained"]
    idx = corpus.index(o_id)
    concept = corpus.concept[o_id][key]
    by = []
    if e["title"] != "off" and title_hit(e["title"], key, idx.title):
        by.append("title")
    if e["heading_max_level"] > 0 and any(
            o["sentence"] is not None and 0 < idx.sentences[o["sentence"]][2] <= e["heading_max_level"]
            for o in idx.occurrences(concept)):
        by.append("heading")
    if e["mention_top_k"] > 0 and corpus.rank(o_id)[key] < e["mention_top_k"] and len(concept["mentions"]) >= e["min_mentions"]:
        by.append("top_k")
    if e["definition"]:
        pats = cfg["sentence"]["definition_patterns"]
        if any(is_definition(pats, key, idx.text(si)) for si in sentence_candidates(idx, concept, cfg)):
            by.append("definition")
    return by


def shared_keys(corpus: Corpus, n_keys: frozenset, o_id: str, key: str, max_df: int) -> int:
    """지금 노트와 예전 노트가 함께 가진 key 수 (df <= max_df 인 key 만, 표시할 key 자신은 빼고). 두 노트가 같은 이야기를 하는지 가늠한다."""
    return sum(1 for k in corpus.concept[o_id] if k != key and k in n_keys and corpus.df[k] <= max_df)


def key_context_similarity(corpus: Corpus, key: str, n_topic, n_keys: frozenset, o_id: str, max_df: int) -> float:
    """key 가 두 과목에서 같은 뜻으로 쓰이는지 가늠한다. 과목마다 key 를 가진 노트들에 함께 나오는 key 집합을 만들고
    (지금 노트 쪽에는 지금 노트의 key 도 더하고, 예전 노트 쪽에는 예전 노트의 key 도 더한다) 교집합 크기 / 작은 쪽 크기. 한쪽이 비면 0."""
    a = corpus.key_context(key, n_topic, max_df) | (n_keys - {key})
    b = corpus.key_context(key, corpus.by_id[o_id]["topic"], max_df) | frozenset(
        k for k in corpus.concept[o_id] if k != key and corpus.df[k] <= max_df)
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def pick_sentence(idx: NoteIndex, concept: dict, key: str, cfg: dict):
    """예전 노트의 문장 번호와 정의 꼴 여부. 남는 문장이 없으면 None."""
    sc = cfg["sentence"]
    cands = sentence_candidates(idx, concept, cfg)
    if not cands:
        return None
    pats = sc["definition_patterns"]
    chosen = cands[0]
    if sc["mode"] in ("definition_first", "definition_only"):
        chosen = next((si for si in cands if is_definition(pats, key, idx.text(si))), None)
        if chosen is None:
            if sc["mode"] == "definition_only":
                return None
            chosen = cands[0]
    return chosen, is_definition(pats, key, idx.text(chosen))


def skip_reason(idx: NoteIndex, si: int, cfg: dict):
    """문장 고르기에서 건너뛰는 이유("heading" | "min_chars" | "skip_pattern:<번호>"), 건너뛰지 않으면 None."""
    sc = cfg["sentence"]
    s, e, level = idx.sentences[si]
    if sc["skip_headings"] and level > 0:
        return "heading"
    if e - s < sc["min_chars"]:
        return "min_chars"
    for i, p in enumerate(sc["skip_patterns"]):
        if _plain_regex(p).search(idx.text(si)):
            return f"skip_pattern:{i}"
    return None


def sentence_candidates(idx: NoteIndex, concept: dict, cfg: dict, skipped=None) -> list[int]:
    """key 의 언급이 든 문장 번호 (앞에서부터, 겹침 없이). skip_headings, min_chars, skip_patterns 에 걸린 문장은 뺀다.
    skipped 리스트를 주면 뺀 문장을 (문장 번호, 이유)로 덧붙인다."""
    seen, cands = set(), []
    for o in idx.occurrences(concept):
        si = o["sentence"]
        if si is None or si in seen:
            continue
        seen.add(si)
        why = skip_reason(idx, si, cfg)
        if why is not None:
            if skipped is not None:
                skipped.append((si, why))
            continue
        cands.append(si)
    return cands


def score_of(cfg: dict, key: str, idx: NoteIndex, concept: dict, definition: bool) -> float:
    sc = cfg["score"]
    w = sc["weights"]
    mode = cfg["explained"]["title"] if cfg["explained"]["title"] != "off" else "token"
    occ = idx.occurrences(concept)
    in_title = title_hit(mode, key, idx.title)
    in_heading = any(o["sentence"] is not None and idx.sentences[o["sentence"]][2] > 0 for o in occ)
    in_bold = any(o["bold"] for o in occ)
    total = (w["title"] * in_title + w["heading"] * in_heading + w["definition"] * definition
             + w["mentions"] * min(len(concept["mentions"]), sc["cap"]) / sc["cap"] + w["bold"] * in_bold)
    return round(total, 6)


def current_view(idx: NoteIndex, concept: dict) -> dict:
    """지금 노트에서의 비중: 제목에 있음(token), 언급 가운데 제목줄 안에 있는 것이 있음, 굵은 글씨 안에 있는 것이 있음, 언급 수."""
    occ = idx.occurrences(concept)
    return {"title": title_hit("token", concept["key"], idx.title),
            "heading": any(o["sentence"] is not None and idx.sentences[o["sentence"]][2] > 0 for o in occ),
            "bold": any(o["bold"] for o in occ),
            "mentions": len(concept["mentions"])}


def rank_prefix(names: list[str], cur: dict) -> tuple:
    """rank.current 의 이름마다 값을 부호만 바꿔(내림차순) 늘어놓은 정렬 키 앞부분."""
    vals = {"title": int(cur["title"]), "heading": int(cur["heading"]), "bold": int(cur["bold"]), "mentions": cur["mentions"],
            "title_or_heading": int(cur["title"] or cur["heading"])}
    return tuple(-vals[n] for n in names)


def sentence_view(idx: NoteIndex, si: int) -> dict:
    s, e, _ = idx.sentences[si]
    return {"start": idx.u16.to16(s), "end": idx.u16.to16(e), "text": idx.body[s:e]}


def marks(note: dict, notes, config: dict, dismissed=frozenset(), trace=None, decisions: Decisions | None = None) -> list[dict]:
    """note(지금 노트)에 붙일 표시. notes 는 전체 노트 목록 또는 Corpus. config 는 resolve_config 를 거치지 않은 것도 된다.
    trace 가 리스트이면 키워드·예전 노트가 빠진 이유를 사건으로 덧붙인다 (모듈 설명 참고). 결과는 trace 에 따라 달라지지 않는다.
    decisions 를 주면 쌍마다 3b 로 거른다."""
    cfg = resolve_config(config)
    found = _ranked(note, notes, cfg, dismissed, trace, decisions)
    if trace is not None:
        for m in found[cfg["max_marks"]:]:
            extra = {"current": m["features"]["current"]} if cfg["rank"]["current"] else {}
            trace.append({"noteId": note["id"], "key": m["key"], "reason": "capped", **extra})
    return found[: cfg["max_marks"]]


def candidates(note: dict, notes, config: dict, dismissed=frozenset(), trace=None, decisions: Decisions | None = None) -> list[dict]:
    """상한(max_marks)으로 자르기 전의 표시 후보를 정렬한 목록. marks() 는 이 목록의 앞 max_marks 개다."""
    return _ranked(note, notes, resolve_config(config), dismissed, trace, decisions)


def _current_sentence(n_idx: NoteIndex, cur: list[dict]):
    """지금 노트에서 그 키워드가 처음 나온 곳의 문장 (표시의 current.sentence). 언급이 없으면 None."""
    if not cur:
        return None
    first = cur[0]
    return (sentence_view(n_idx, first["sentence"]) if first["sentence"] is not None
            else {"start": n_idx.u16.to16(first["start"]), "end": n_idx.u16.to16(first["end"]), "text": n_idx.body[first["start"]:first["end"]]})


def _ranked(note: dict, notes, cfg: dict, dismissed, trace, decisions: Decisions | None = None) -> list[dict]:
    corpus = notes if isinstance(notes, Corpus) else Corpus(notes)
    deny = frozenset(norm(d) for d in cfg["shape"]["deny"])
    window = cfg["timing"]["window"]
    n_id = note["id"]

    def log(key, reason, **extra):
        if trace is not None:
            trace.append({"noteId": n_id, "key": key, "reason": reason, **extra})

    n_idx = corpus.index(n_id) if corpus.by_id.get(n_id) is note else NoteIndex(note)
    sense = cfg["sense"]
    sense_on = sense["min_shared"] > 0 or sense["min_topic_overlap"] > 0 or sense["min_key_context"] > 0
    n_keys = frozenset(c["key"] for c in note["concepts"] if corpus.df[c["key"]] <= sense["max_df"]) if sense_on else frozenset()
    dec = sense["decision"]
    decided = decisions is not None and dec["enabled"]

    def pick_best(key, apply_sense, quiet=False):
        """key 의 가장 좋은 예전 노트 (7). apply_sense 이면 3a 로 거른다. quiet 이면 trace 에 쓰지 않는다. 없으면 None."""
        emit = (lambda *a, **k: None) if quiet else log
        best = None
        for o_id in corpus.holders.get(key, ()):
            o = corpus.by_id[o_id]
            if not topics_differ(note["topic"], o["topic"]):
                emit(key, "same_topic", sourceId=o_id)
                continue
            tm = timing_of(note["when"], o["when"], window)
            if tm is None:
                emit(key, "later", sourceId=o_id)
                continue
            shared = overlap = kctx = None
            if sense_on:
                shared = shared_keys(corpus, n_keys, o_id, key, sense["max_df"])
                overlap = corpus.topic_overlap(note["topic"], o["topic"], sense["max_df"])
                if apply_sense:
                    if shared < sense["min_shared"]:
                        emit(key, "shared", sourceId=o_id)
                        continue
                    if overlap is not None and overlap < sense["min_topic_overlap"]:
                        emit(key, "topic_overlap", sourceId=o_id)
                        continue
                kctx = key_context_similarity(corpus, key, note["topic"], n_keys, o_id, sense["max_df"])
                if apply_sense and kctx < sense["min_key_context"]:
                    emit(key, "key_context", sourceId=o_id)
                    continue
            o_idx, o_concept = corpus.index(o_id), corpus.concept[o_id][key]
            if trace is not None and not quiet:
                skipped = []
                sentence_candidates(o_idx, o_concept, cfg, skipped)
                pats = cfg["sentence"]["definition_patterns"]
                for si, why in skipped:
                    emit(key, "skipped_sentence", sourceId=o_id, kind=why, definition=is_definition(pats, key, o_idx.text(si)))
            by = explained_by(corpus, o_id, key, cfg)
            if not by:
                emit(key, "not_explained", sourceId=o_id)
                continue
            picked = pick_sentence(o_idx, o_concept, key, cfg)
            if picked is None:
                emit(key, "no_sentence", sourceId=o_id)
                continue
            si, definition = picked
            score = score_of(cfg, key, o_idx, o_concept, definition)
            if score < cfg["score"]["min"]:
                emit(key, "min_score", sourceId=o_id)
                continue
            order = (-score, -len(o_concept["mentions"]), o["when"] is None, o["when"] or 0, o_id)
            if best is None or order < best[0]:
                if best is not None:
                    emit(key, "outranked", sourceId=best[1]["id"], by=_decided_by(order, best[0]))
                best = (order, o, o_idx, si, tm, by, score, len(o_concept["mentions"]), definition, shared, overlap, kctx)
            else:
                emit(key, "outranked", sourceId=o_id, by=_decided_by(best[0], order))
        return best

    found = []
    rank_names = cfg["rank"]["current"]
    for c in note["concepts"]:
        key = c["key"]
        if key in dismissed:
            log(key, "dismissed")
            continue
        why = shape_reason(key, cfg, deny)
        if why is not None:
            log(key, "shape", detail=why)
            continue
        why = common_reason(corpus, key, cfg)
        if why is not None:
            log(key, why)
            continue
        if decided:
            cur_sentence = _current_sentence(n_idx, n_idx.occurrences(c))
            cur_text = None if cur_sentence is None else cur_sentence["text"]
            best = pick_best(key, False, True)                 # 6번 기준을 적용하지 않고 고른 가장 좋은 예전 노트: 판정을 물은 쌍
            if best is not None:
                got = decisions.lookup(n_id, key, best[1]["id"], cur_text, best[2].text(best[3]), dec["prompt_version"])
                if got is not None and not (got[0] >= dec["min_sense"] and got[1] >= dec["min_explains"]):
                    log(key, "decision", sourceId=best[1]["id"])
                    continue
                if got is None:
                    best = pick_best(key, sense_on)            # 쓸 수 있는 판정이 없으면 지금의 계산 그대로
            else:
                best = pick_best(key, sense_on)                # 예전 노트가 없어도 같은 계산을 해 trace 가 지금과 같다
        else:
            best = pick_best(key, sense_on)
        if best is None:
            continue
        _, o, o_idx, si, tm, by, score, n_men, definition, shared, overlap, kctx = best
        cur = n_idx.occurrences(c)
        if not cur:
            continue
        cur_sentence = _current_sentence(n_idx, cur)
        m0 = sorted(c["mentions"], key=lambda m: (m["start"], m["end"]))[0]
        features = {"by": by, "df": corpus.df[key], "topics": corpus.topic_count[key], "tokens": len(key.split(" ")),
                    "script": script_of(key), "definition": definition}
        if sense_on:
            features["shared"] = shared
            features["topic_overlap"] = None if overlap is None else round(overlap, 6)
            features["key_context"] = round(kctx, 6)
        prefix = ()
        if rank_names:
            features["current"] = current_view(n_idx, c)
            prefix = rank_prefix(rank_names, features["current"])
        found.append((prefix, {
            "key": key, "label": c["label"],
            "current": {"start": m0["start"], "end": m0["end"], "surface": m0["surface"], "sentence": cur_sentence},
            "source": {"noteId": o["id"], "topic": o["topic"], "topicName": o.get("topicName"), "title": o["title"], "timing": tm,
                       "sentence": sentence_view(o_idx, si), "mentions": n_men},
            "score": score,
            "features": features,
        }))
    found.sort(key=lambda t: (t[0], -t[1]["score"], -t[1]["source"]["mentions"], t[1]["key"]))
    return [m for _, m in found]


_ORDER_PARTS = ("score", "mentions", "undated", "when", "id")


def _decided_by(winner: tuple, loser: tuple) -> str:
    """예전 노트 고르기 순서의 두 값이 처음 갈리는 항목의 이름."""
    return next((name for name, a, b in zip(_ORDER_PARTS, winner, loser) if a != b), "id")


def has_basis(note: dict, corpus: Corpus, window: int) -> bool:
    """양의 분모 조건: 주제가 다르고 시점이 earlier 또는 unknown 인 노트가 하나라도 있는가."""
    return any(topics_differ(note["topic"], o["topic"]) and timing_of(note["when"], o["when"], window) is not None
               for o in corpus.notes)


# ---------------------------------------------------------------- 실행 (여기부터 파일을 다룬다)

def compute(target: list[dict], corpus: Corpus, cfg: dict) -> dict:
    window = cfg["timing"]["window"]
    result, cand = {}, {}
    denom = 0
    for n in target:
        denom += has_basis(n, corpus, window)
        ranked = candidates(n, corpus, cfg)
        if ranked:
            cand[n["id"]] = len(ranked)
        if ranked[: cfg["max_marks"]]:
            result[n["id"]] = ranked[: cfg["max_marks"]]
    total = sum(len(v) for v in result.values())
    stats = {"notes": len(target), "positive_denominator": denom, "notes_with_marks": len(result),
             "quantity": (len(result) / denom) if denom else None, "marks": total,
             "candidates": sum(cand.values()), "notes_over_cap": sum(1 for c in cand.values() if c > cfg["max_marks"])}
    return {"stats": stats, "marks": result, "candidates": cand}


def main(argv=None):
    from experiments.reminder import prepare as P
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--split", choices=("tune", "confirm"), required=True)
    ap.add_argument("--run", help="회차 이름. 없으면 설정의 name")
    args = ap.parse_args(argv)
    cfg = resolve_config(json.loads(args.config.read_text(encoding="utf-8")))
    run = args.run or cfg["name"]
    if not run:
        raise SystemExit("--run 이 없고 설정에 name 도 없다")
    notes = P.load_notes(args.out)
    split = P.load_split(args.out)
    corpus = Corpus(notes)
    target = [corpus.by_id[i] for i in split[args.split] if i in corpus.by_id]
    path = args.out / "rounds" / run / "marks.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("split") != args.split:
        raise SystemExit(f"{path} 는 다른 분할의 결과다. 회차 이름(--run)을 바꾼다")
    res = compute(target, corpus, cfg)
    P.write_json(path, {"run": run, "split": args.split, "config": cfg, **res})
    s = res["stats"]
    q = "-" if s["quantity"] is None else f"{s['quantity']:.1%}"
    print(f"회차 {run} / {args.split}: 대상 노트 {s['notes']}개, 양의 분모 {s['positive_denominator']}, "
          f"표시가 나온 노트 {s['notes_with_marks']}개 (양 {q}), 표시 총수 {s['marks']}")
    print(f"후보 총수 {s['candidates']}, 후보가 {cfg['max_marks']}개를 넘는 노트 {s['notes_over_cap']}개")
    print(f"저장: {path}")


if __name__ == "__main__":
    sys.exit(main())
