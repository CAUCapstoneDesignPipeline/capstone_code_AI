"""노트(마크다운)를 제목 단위 문단으로 나눈다 (계약 segmentNoteParagraphs, profile analogy-segment-1). 결정적이고 모델을 부르지 않는다.

실험(experiments/analogy/segment.py)에서 검증한 방법을 옮겼다. 계약에 맞춰 달라진 곳:
- 구간은 노트 본문의 UTF-16 위치와 원문 그대로의 quote 다. 줄 단위이고 서로 겹치지 않으며 끝의 줄바꿈 문자는 넣지 않는다.
- 조각 한도는 본문이 아니라 embeddingText(제목 경로 줄 + 줄바꿈 + text) 2,000자다.
- 한 줄이 한도를 넘으면 그 줄을 조각 하나로 두고 text 에는 앞부분만 넣는다(구간과 quote 는 그 줄 전체).
- 80자 미만 꼬리를 앞 조각에 붙이지 않는다. 그 꼬리는 excluded.short 로 세고 part·parts 에는 센다.
- 제목은 정리한 뒤 200자에서 자른다.

코드 블록 안의 '#' 은 제목이 아니고 맨 앞 YAML frontmatter 는 본문이 아니다. 코드 블록 찾기는 concepts/markdown.py 의 fenced_blocks 를 그대로 쓴다.
  - frontmatter 는 첫 줄이 '---' 이고 80줄 안에 닫는 줄('---' · '...')이 있으며 그 사이에 'key:' 줄이 하나라도 있을 때만이다.
    'key:' 줄이 없으면 구분선으로 둘러싼 본문이므로 빼지 않는다.
  - 제목 끝의 '#' 은 앞에 공백이 있을 때만 닫는 표시다 (CommonMark). '# C#' 의 제목은 'C#' 이다.

줄 하나가 아주 길어도(수만 자) 걸리는 시간이 길이에 비례하도록, 한 줄 안에서 뒤로 되돌아가며 다시 훑는 정규식은 쓰지 않는다
(표 구분선은 선택 항목이 겹치지 않는 식, 링크·그림·HTML 태그·제목은 앞에서부터 한 번 훑는 함수).
"""

import re
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass

from app.services.concepts.markdown import Utf16Index, fenced_blocks

MIN_CHARS = 80          # 공백 제외 본문 글자 수가 이보다 적으면 응답에 넣지 않는다
EMBED_LIMIT = 2000      # embeddingText 글자 수 상한 (코드 포인트)
TITLE_LIMIT = 200       # 제목 글 상한. 제목 경로 줄도 200자에서 자른다
SEPARATOR = " > "

_LINE = re.compile(r"\r\n|\n|\r")
_B64 = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+")
_URL = re.compile(r"https?://\S+")
_OPAQUE = re.compile(r"[A-Za-z0-9+/=_-]{60,}")
# 표 구분선: 칸(:?---+:?)이 하나 이상이고 칸 사이는 '|' · 공백 · ':' 뿐이다. 칸 사이에 올 수 있는 세 모양이 서로 겹치지 않아
# 맞지 않는 줄에서도 되돌아갈 갈래가 없다 (하이픈이 길게 이어진 뒤 다른 글자가 오는 줄도 바로 끝난다)
_TABLE_SEP = re.compile(r"^\s*(?:\|\s*)?:?-{3,}(?:(?::?\s*\|\s*:?|:?\s+:?|::?)-{3,})*:?\s*(?:\|\s*)?$")
_HEADING = re.compile(r" {0,3}(#{1,6})(?=[ \t]|$)")
_KEY_LINE = re.compile(r"[^\s:#-][^\s:]*:(?:\s|$)")      # frontmatter 의 'key:' 줄 (줄 맨 앞에서 시작하는 공백 없는 key)
_ASCII_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_FENCE_LINE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
# str.splitlines 는 줄바꿈이 아닌 문자에서도 끊는다. fenced_blocks 가 그것에 기대므로 같은 길이의 공백으로 바꿔 넘긴다
_SPLITLINES_ONLY = {c: " " for c in (0x0B, 0x0C, 0x1C, 0x1D, 0x1E, 0x85, 0x2028, 0x2029)}


@dataclass(frozen=True)
class Paragraph:
    heading_path: tuple[str, ...]
    heading_occurrence: int         # 같은 제목 경로의 구역 가운데 몇 번째인가 (0부터, 응답에서 빠진 구역도 센다)
    part: int                       # 구역 안의 조각 번호 (0부터, 응답에서 빠진 조각도 센다)
    parts: int
    start_offset: int               # 노트 본문의 UTF-16 코드 단위, 시작 포함
    end_offset: int                 # 끝 제외
    quote: str                      # 본문의 그 구간 그대로
    start_line: int                 # 1부터
    end_line: int                   # 포함
    text: str
    embedding_text: str
    char_count: int                 # text 의 공백 제외 글자 수


@dataclass(frozen=True)
class Segmentation:
    paragraphs: tuple[Paragraph, ...]
    short: int                      # 공백 제외 본문이 80자 미만이라 뺀 조각 수
    empty: int                      # 제목만 있고 본문이 없는 구역 수


def _drop_images(s: str) -> str:
    """그림 `![글](주소)` · `![글][이름]` 을 지운다. 앞에서부터 가장 먼저 맞는 것을 차례로 지운다."""
    a = s.find("![")
    if a < 0:
        return s
    out, pos, no_paren = [], 0, False
    while a >= 0:
        b = s.find("]", a + 2)
        if b < 0:                                   # 뒤에 ']' 가 없으면 이 뒤의 어느 '![' 도 닫히지 않는다
            break
        nxt, end = s[b + 1:b + 2], -1
        if nxt == "(" and not no_paren:
            end = s.find(")", b + 2)
            no_paren = end < 0                      # 뒤에 ')' 가 없다. 다시 찾지 않는다
        elif nxt == "[":
            end = s.find("]", b + 2)
            if end < 0:
                break
        if end < 0:
            a = s.find("![", b + 1)                 # a 와 b 사이에서 시작하는 것도 같은 ']' 에서 끝나 똑같이 어긋난다
            continue
        out.append(s[pos:a])
        pos = end + 1
        a = s.find("![", pos)
    out.append(s[pos:])
    return "".join(out)


def _unwrap_links(s: str) -> str:
    """링크 `[글](주소)` 는 글만 남긴다."""
    if "](" not in s:
        return s
    out, pos, a = [], 0, s.find("[")
    while a >= 0:
        b = s.find("]", a + 1)
        if b < 0:
            break
        if s[b + 1:b + 2] != "(":
            a = s.find("[", b + 1)                  # a 와 b 사이의 '[' 도 같은 ']' 에서 끝난다
            continue
        c = s.find(")", b + 2)
        if c < 0:                                   # 뒤에 ')' 가 없으면 이 뒤의 어느 링크도 닫히지 않는다
            break
        out.append(s[pos:a])
        out.append(s[a + 1:b])
        pos = c + 1
        a = s.find("[", pos)
    out.append(s[pos:])
    return "".join(out)


def _drop_html(s: str) -> str:
    """HTML 태그 `<이름 …>` · `</이름>` 을 지운다 ('<' 뒤가 영문자일 때만)."""
    a = s.find("<")
    if a < 0 or ">" not in s:
        return s
    out, pos = [], 0
    while a >= 0:
        j = a + 2 if s[a + 1:a + 2] == "/" else a + 1
        if s[j:j + 1] not in _ASCII_LETTERS:        # 빈 글('<' 가 줄 끝)도 여기서 걸린다
            a = s.find("<", a + 1)
            continue
        c = s.find(">", j + 1)
        if c < 0:
            break
        out.append(s[pos:a])
        pos = c + 1
        a = s.find("<", pos)
    out.append(s[pos:])
    return "".join(out)


def heading(line: str) -> tuple[int, str] | None:
    """ATX 제목 줄이면 (level, 닫는 '#' 과 앞뒤 공백을 뺀 제목 글), 아니면 None. 코드 블록 안인지는 부르는 쪽이 본다."""
    m = _HEADING.match(line)
    if not m:
        return None
    title = line[m.end():].strip(" \t")
    body = title.rstrip("#")
    if body != title and (not body or body[-1] in " \t"):       # 닫는 '#' 은 앞에 공백이 있어야 한다
        title = body.rstrip(" \t")
    return len(m.group(1)), title


def clean_line(line: str, in_fence: bool = False) -> str:
    """임베딩 글에서 잡음(이미지 링크·base64·주소·HTML)을 뺀다. 줄 하나를 받는다(줄바꿈이 없다). 줄 구조가 유지되고, 결과는 NFC 다(위치는 이 글이 아니라 원문 quote 에 있다)."""
    s = _B64.sub("", line)
    s = _drop_images(s)
    if not in_fence:
        s = _unwrap_links(s)
        s = _drop_html(s)
        if _TABLE_SEP.match(s):
            return ""
    s = _URL.sub("", s)
    s = _OPAQUE.sub("", s)
    return unicodedata.normalize("NFC", s.rstrip())      # 지운 자리를 사이에 둔 글자가 합쳐질 수 있다. 임베딩 요청은 NFC 만 받는다


def nonspace(s: str) -> int:
    return sum(1 for c in s if not c.isspace())


def split_lines(body: str) -> list[tuple[int, int]]:
    """줄마다 (시작, 끝) 위치(코드 포인트, 줄바꿈 문자 제외). 본문이 줄바꿈으로 끝나면 마지막에 빈 줄이 하나 있다."""
    spans, start = [], 0
    for m in _LINE.finditer(body):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(body)))
    return spans


def _frontmatter_end(lines: list[str]) -> int:
    """맨 앞 YAML frontmatter 가 있으면 닫는 줄의 0 기준 위치, 없으면 -1. 'key:' 줄이 없는 '---' … '---' 는 구분선 사이의 본문이다."""
    if lines and lines[0].strip() == "---":
        for i in range(1, min(len(lines), 80)):
            if lines[i].strip() in ("---", "..."):
                return i if any(_KEY_LINE.match(ln) for ln in lines[1:i]) else -1
    return -1


def fenced_line_numbers(lines: list[str]) -> set[int]:
    """코드 블록에 든 줄의 0 기준 위치 (여는 줄·닫는 줄 포함)."""
    joined = "\n".join(lines).translate(_SPLITLINES_ONLY)
    starts, pos = [], 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    fence_lines: set[int] = set()
    for a, b in fenced_blocks(joined):
        fence_lines.update(range(bisect_left(starts, a), bisect_left(starts, b)))
    return fence_lines


def classify(lines: list[str]) -> list[tuple[tuple[int, str] | None, str]]:
    """줄마다 (제목이면 (level, 정리한 글), 정리한 본문). 코드 블록 안의 '#' 은 제목이 아니다."""
    fence_lines = fenced_line_numbers(lines)
    fm_end = _frontmatter_end(lines)
    out = []
    for i, ln in enumerate(lines):
        if i <= fm_end:
            out.append((None, ""))
        elif i in fence_lines:
            out.append((None, "" if _FENCE_LINE.match(ln) else clean_line(ln, in_fence=True)))
        else:
            h = heading(ln)
            if h:
                out.append(((h[0], clean_line(h[1]).strip()[:TITLE_LIMIT]), ""))
            else:
                out.append((None, clean_line(ln)))
    return out


def chunk_items(items: list[tuple[int, str]], limit: int) -> list[tuple[int, int, str]]:
    """본문 줄 [(줄 위치, 정리한 글)]을 빈 줄 경계에서 limit 글자 안쪽의 조각 (첫 줄, 마지막 줄, 글)로 나눈다.
    빈 줄 없는 덩어리가 limit 을 넘으면 줄 단위로 나누고, 한 줄이 limit 을 넘으면 그 줄이 조각 하나이며 글은 앞 limit 자다."""
    blocks, cur = [], []
    for no, t in items:
        if t.strip():
            cur.append((no, t))
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    units: list[tuple[int, int, str]] = []
    for b in blocks:
        text = "\n".join(t for _, t in b)
        if len(text) <= limit:
            units.append((b[0][0], b[-1][0], text))
            continue
        acc: list[tuple[int, str]] = []
        size = 0                                    # "\n".join(acc) 의 글자 수

        def flush():
            nonlocal acc, size
            if acc:
                units.append((acc[0][0], acc[-1][0], "\n".join(x for _, x in acc)))
            acc, size = [], 0

        for no, t in b:
            if len(t) > limit:
                flush()
                units.append((no, no, t[:limit]))
                continue
            if acc and size + 1 + len(t) > limit:
                flush()
            size = size + 1 + len(t) if acc else len(t)
            acc.append((no, t))
        flush()
    chunks: list[tuple[int, int, str]] = []
    for u in units:
        if chunks and len(chunks[-1][2]) + 2 + len(u[2]) <= limit:
            s, _, t = chunks[-1]
            chunks[-1] = (s, u[1], t + "\n\n" + u[2])
        else:
            chunks.append(u)
    return chunks


def segment_note(body: str) -> Segmentation:
    """노트 본문 → 문단 (문서 순서). 같은 본문이면 결과가 같다."""
    spans = split_lines(body)
    lines = [body[a:b] for a, b in spans]
    info = classify(lines)

    sections = []           # (제목 경로, 첫 줄, 마지막 줄 포함, 제목 줄로 시작하는가)
    stack: list[tuple[int, str]] = []
    cur_start, cur_path, cur_heading = 0, (), False
    for i, (h, _) in enumerate(info):
        if h:
            sections.append((cur_path, cur_start, i - 1, cur_heading))
            level, title = h
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            cur_path, cur_start, cur_heading = tuple(t for _, t in stack if t), i, True
    sections.append((cur_path, cur_start, len(lines) - 1, cur_heading))

    to16 = Utf16Index(body)
    seen: dict[tuple[str, ...], int] = {}
    out: list[Paragraph] = []
    short = empty = 0
    for path, s0, e0, headed in sections:
        if e0 < s0:
            continue
        items = [(i, info[i][1]) for i in range(s0, e0 + 1) if info[i][0] is None]
        body_empty = not any(t.strip() for _, t in items)
        if not path and body_empty:
            continue
        occurrence = seen.get(path, 0)
        seen[path] = occurrence + 1
        if body_empty:
            empty += 1
            continue
        head = SEPARATOR.join(path)[:TITLE_LIMIT] if path else ""
        limit = EMBED_LIMIT - len(head) - 1 if head else EMBED_LIMIT
        chunks = chunk_items(items, limit)
        first = [c[0] for c in chunks]
        if headed:
            first[0] = s0                           # 구역의 첫 조각은 제목 줄부터
        for k, (_, _, text) in enumerate(chunks):
            last = (first[k + 1] - 1) if k + 1 < len(chunks) else e0
            while last > first[k] and not lines[last].strip():      # 끝의 빈 줄은 구간에 넣지 않는다
                last -= 1
            n = nonspace(text)
            if n < MIN_CHARS:
                short += 1
                continue
            a, b = spans[first[k]][0], spans[last][1]
            out.append(Paragraph(
                heading_path=path, heading_occurrence=occurrence, part=k, parts=len(chunks),
                start_offset=to16(a), end_offset=to16(b), quote=body[a:b], start_line=first[k] + 1, end_line=last + 1,
                text=text, embedding_text=f"{head}\n{text}" if head else text, char_count=n))
    return Segmentation(tuple(out), short, empty)
