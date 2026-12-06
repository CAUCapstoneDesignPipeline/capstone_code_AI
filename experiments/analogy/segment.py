"""노트(마크다운)를 제목 단위 문단으로 나눈다. 줄 번호는 원본 파일 기준(1부터, 양끝 포함).

실행: python -m experiments.analogy.segment   (과목별 문단 수·제외 수·글자 수 분포 출력)
"""

import argparse
import json
import os
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from app.services.concepts.markdown import fenced_blocks

REFERENCES = Path(__file__).resolve().parents[3] / "docs" / "references"
OUT = Path(__file__).resolve().parent / "out"
TIERS = ("core_strong", "core_single", "core_repeat", "knowledge_only", "no_knowledge")
TIER_ALIASES = {"core": ("core_strong", "core_single", "core_repeat")}      # core 는 앞의 세 등급을 합친 별칭


def expand_tiers(tiers: tuple[str, ...]) -> tuple[str, ...]:
    """별칭(core)을 실제 등급으로 풀고 중복을 없앤다. 알 수 없는 값은 그대로 둔다."""
    out = []
    for t in tiers:
        for x in TIER_ALIASES.get(t, (t,)):
            if x not in out:
                out.append(x)
    return tuple(out)
COURSE_DIR = "cs-fundamentals/3학년 1학기 과목 학습"
VELOG_DIR = "notes/son/data/private/velog/paulson01"
VELOG_PREFIX = {"DB-": "데이터베이스", "OS-": "운영체제", "네트워크-": "네트워크", "OverTheWire-": "OverTheWire"}

MIN_CHARS = 80      # 공백 제외 본문 글자 수가 이보다 적으면 임베딩 대상에서 뺀다
MAX_CHARS = 2000    # 본문이 이보다 길면 빈 줄 경계에서 조각으로 나눈다 (제목 경로는 따로 앞에 붙는다)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


# ---------------------------------------------------------------- 파일 수집

def collect_files(root: Path = REFERENCES, log=print) -> list[tuple[str, str, Path]]:
    """(subject, 상대경로 NFC, 실제 경로) 목록. 과목 규칙은 작업 지시로 고정돼 있다."""
    out, skipped_toc, skipped_velog = [], [], []
    base = root / COURSE_DIR
    for entry in sorted(os.listdir(base)):
        p = base / entry
        name = nfc(entry)
        if p.is_dir():
            for dp, _, fns in os.walk(p):
                for fn in sorted(fns):
                    if fn.endswith(".md"):
                        fp = Path(dp) / fn
                        out.append((name, nfc(str(fp.relative_to(root))), fp))
        elif name.endswith(".md"):
            if name.startswith("회귀분석 "):
                out.append(("회귀분석", nfc(str(p.relative_to(root))), p))
            else:
                skipped_toc.append(name)
    vdir = root / VELOG_DIR
    for entry in sorted(os.listdir(vdir)):
        name = nfc(entry)
        if not name.endswith(".md"):
            continue
        for prefix, subject in VELOG_PREFIX.items():
            if name.startswith(prefix):
                out.append((subject, nfc(str((vdir / entry).relative_to(root))), vdir / entry))
                break
        else:
            skipped_velog.append(name)
    out.sort(key=lambda t: (t[0], t[1]))
    log(f"파일 {len(out)}개 수집. 목차 파일 제외 {len(skipped_toc)}개, velog 규칙 밖 제외 {len(skipped_velog)}개 {skipped_velog}")
    return out


def load_sample(path: Path, tiers: tuple[str, ...] = ("core",)) -> tuple[Path, list[tuple[str, str, Path]]]:
    """표본 파일에서 (corpus_root, [(subject, 상대경로 NFC, 실제 경로)]). notes 와 excluded 를 합쳐 tier 가 tiers 에 든 항목만."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(data["corpus_root"])
    bad = [t for t in tiers if t not in TIERS and t not in TIER_ALIASES]
    if bad:
        raise SystemExit(f"알 수 없는 tier {bad}. 가능한 값: {', '.join(TIERS)} (별칭 {', '.join(TIER_ALIASES)})")
    tiers = expand_tiers(tiers)
    out, seen = [], set()
    for item in data.get("notes", []) + data.get("excluded", []):
        if item.get("tier") not in tiers:
            continue
        rel = nfc(item["path"])
        p = real_path(root, rel)
        if p is None:
            raise SystemExit(f"표본의 파일이 없다: {rel}")
        if rel not in seen:
            seen.add(rel)
            out.append((item["subject"], rel, p))
    out.sort(key=lambda t: (t[0], t[1]))
    return root, out


def parse_tiers(s: str) -> tuple[str, ...]:
    return tuple(t.strip() for t in s.split(",") if t.strip())


def sample_out_dir(sample: Path | None, tiers: tuple[str, ...], base: Path = OUT) -> Path:
    """표본이 없으면 첫 실험의 out/, 있으면 out/<표본 파일 이름>-<tiers 를 +로 이은 것>/."""
    if sample is None:
        return base
    return base / f"{Path(sample).stem}-{'+'.join(tiers)}"


def add_sample_args(ap):
    ap.add_argument("--sample", type=Path, default=None, help="표본 파일(JSON). 주면 그 파일의 노트로 문단을 만든다")
    ap.add_argument("--tiers", type=parse_tiers, default=("core",), help="표본에서 쓸 tier (쉼표로 구분, 기본 core)")


def real_path(root: Path, rel: str) -> Path | None:
    """NFC 상대 경로를 실제 파일로 (macOS 가 NFD 로 줄 수 있다)."""
    for cand in (rel, unicodedata.normalize("NFD", rel)):
        if (root / cand).is_file():
            return root / cand
    want = nfc(rel)
    for subject, r, p in _all_cached(root):
        if r == want:
            return p
    return None


_CACHE: dict = {}


def _all_cached(root: Path):
    if root not in _CACHE:
        try:
            _CACHE[root] = collect_files(root, log=lambda *_: None)
        except OSError:                                  # 첫 실험의 배치가 아닌 폴더(표본의 corpus_root)
            _CACHE[root] = [("", nfc(str(Path(dp, fn).relative_to(root))), Path(dp, fn))
                            for dp, _, fns in os.walk(root) for fn in fns if fn.endswith(".md")]
    return _CACHE[root]


def read_lines(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace").lstrip("﻿")
    return re.split(r"\r\n|\n|\r", text)       # 편집기의 줄 번호와 같게 (splitlines 는 \x0c 등에서도 끊는다)


# ---------------------------------------------------------------- 정리

_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)|!\[[^\]]*\]\[[^\]]*\]")
_B64 = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_HTML = re.compile(r"</?[A-Za-z][^>\n]*>")
_URL = re.compile(r"https?://\S+")
_OPAQUE = re.compile(r"[A-Za-z0-9+/=_-]{60,}")
# 판정은 예전 식(^\s*\|?(?:\s*:?-{3,}:?\s*\|?)+\s*$)과 같다. 예전 식은 하이픈이 길게 이어진 뒤 다른 글자가 오는 줄에서 지수 시간이 걸렸다
_TABLE_SEP = re.compile(r"^\s*(?:\|\s*)?:?-{3,}(?:(?::?\s*\|\s*:?|:?\s+:?|::?)-{3,})*:?\s*(?:\|\s*)?$")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t#]*$|^ {0,3}(#{1,6})[ \t]*$")
_FENCE_LINE = re.compile(r"^[ \t]*(`{3,}|~{3,})")


def clean_line(line: str, in_fence: bool = False) -> str:
    """임베딩 글에서 잡음(이미지 링크·base64·주소·HTML)을 뺀다. 한 줄 안에서만 처리해 줄 번호가 유지된다."""
    s = _B64.sub("", line)
    s = _IMG.sub("", s)
    if not in_fence:
        s = _LINK.sub(r"\1", s)
        s = _HTML.sub("", s)
        if _TABLE_SEP.match(s):
            return ""
    s = _URL.sub("", s)
    s = _OPAQUE.sub("", s)
    return s.rstrip()


def _frontmatter_end(lines: list[str]) -> int:
    """맨 앞 YAML frontmatter 가 있으면 닫는 줄의 0-기준 위치, 없으면 -1."""
    if lines and lines[0].strip() == "---":
        for i in range(1, min(len(lines), 80)):
            if lines[i].strip() in ("---", "..."):
                return i
    return -1


def classify(lines: list[str]):
    """줄마다 (heading 이면 (level, text), 정리된 본문). 코드 펜스 안의 '#' 은 제목이 아니다."""
    text = "\n".join(lines)
    fenced = fenced_blocks(text)
    fence_lines, pos, k = set(), 0, 0
    starts = []
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    for a, b in fenced:
        for i, st in enumerate(starts):
            if a <= st < b:
                fence_lines.add(i)
    fm_end = _frontmatter_end(lines)
    out = []
    for i, ln in enumerate(lines):
        if i <= fm_end:
            out.append((None, ""))
        elif i in fence_lines:
            marker = _FENCE_LINE.match(ln) is not None
            out.append((None, "" if marker else clean_line(ln, in_fence=True)))
        else:
            m = _HEADING.match(ln)
            if m:
                level = len(m.group(1) or m.group(3))
                out.append(((level, clean_line(m.group(2) or "").strip()), ""))
            else:
                out.append((None, clean_line(ln)))
    return out


# ---------------------------------------------------------------- 조각 나누기

def nonspace(s: str) -> int:
    return sum(1 for c in s if not c.isspace())


def chunk_items(items: list[tuple[int, str]], limit: int) -> list[tuple[int, int, str]]:
    """본문 줄 [(줄 번호, 정리된 글)]을 빈 줄 경계에서 limit 글자 안팎의 조각 (시작, 끝, 글) 으로 나눈다.
    한 덩어리(빈 줄 사이)가 limit 보다 길면 줄 단위로, 한 줄이 길면 글자 수로 자른다."""
    blocks, cur = [], []
    for no, t in items:
        if t.strip():
            cur.append((no, t))
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    units = []                                  # (시작, 끝, 글)
    for b in blocks:
        text = "\n".join(t for _, t in b)
        if len(text) <= limit:
            units.append((b[0][0], b[-1][0], text))
            continue
        acc = []
        for no, t in b:
            pieces = [t[i:i + limit] for i in range(0, len(t), limit)] if len(t) > limit else [t]
            for pc in pieces:
                if acc and sum(len(x) + 1 for _, x in acc) + len(pc) > limit:
                    units.append((acc[0][0], acc[-1][0], "\n".join(x for _, x in acc)))
                    acc = []
                acc.append((no, pc))
        if acc:
            units.append((acc[0][0], acc[-1][0], "\n".join(x for _, x in acc)))
    chunks = []
    for u in units:
        if chunks and len(chunks[-1][2]) + 2 + len(u[2]) <= limit:
            s, _, t = chunks[-1]
            chunks[-1] = (s, u[1], t + "\n\n" + u[2])
        else:
            chunks.append(u)
    if len(chunks) > 1 and nonspace(chunks[-1][2]) < MIN_CHARS:      # 꼬리가 너무 짧으면 앞 조각에 붙인다
        s, _, t = chunks[-2]
        chunks[-2:] = [(s, chunks[-1][1], t + "\n\n" + chunks[-1][2])]
    return chunks


def make_segments(subject: str, rel: str, lines: list[str], limit: int = MAX_CHARS, min_chars: int = MIN_CHARS) -> list[dict]:
    """한 파일의 문단 목록. 모든 줄은 어떤 문단(제외된 것 포함)에 속한다. 본문이 전혀 없는 앞부분은 문단을 만들지 않는다."""
    info = classify(lines)
    sections = []           # (heading_path, start0, end0 포함)
    stack, cur_start, cur_path = [], 0, []
    for i, (h, _) in enumerate(info):
        if h:
            sections.append((cur_path, cur_start, i - 1))
            level, title = h
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            cur_path, cur_start = [t for _, t in stack if t], i
    sections.append((cur_path, cur_start, len(lines) - 1))
    segs = []
    for path, s0, e0 in sections:
        if e0 < s0:
            continue
        items = [(i + 1, info[i][1]) for i in range(s0, e0 + 1) if info[i][0] is None]
        body_empty = not any(t.strip() for _, t in items)
        if not path and body_empty:
            continue
        if body_empty:
            chunks = [(s0 + 1, e0 + 1, "")]
        else:
            chunks = chunk_items(items, limit)
            chunks[0] = (s0 + 1, *chunks[0][1:])                                   # 줄 범위가 빈 줄까지 이어지게 늘린다
            for k in range(len(chunks) - 1):
                chunks[k] = (chunks[k][0], chunks[k + 1][0] - 1, chunks[k][2])
            chunks[-1] = (chunks[-1][0], e0 + 1, chunks[-1][2])
        for k, (a, b, text) in enumerate(chunks):
            n = nonspace(text)
            segs.append({"subject": subject, "path": rel, "heading_path": list(path), "start_line": a, "end_line": b,
                         "text": text, "chars": n, "part": k, "parts": len(chunks),
                         "embedded": n >= min_chars, "excluded_reason": None if n >= min_chars else ("empty" if n == 0 else "short")})
    return segs


def build_all(root: Path = REFERENCES, limit: int = MAX_CHARS, min_chars: int = MIN_CHARS, log=print, files=None) -> list[dict]:
    """files 를 주면 (subject, 상대경로, 실제 경로) 목록을 그대로 쓴다(표본). 없으면 첫 실험의 배치 규칙."""
    segs = []
    for subject, rel, p in (files if files is not None else collect_files(root, log)):
        segs.extend(make_segments(subject, rel, read_lines(p), limit, min_chars))
    for i, s in enumerate(segs):
        s["id"] = f"s{i:05d}"
    return segs


def embed_text(seg: dict) -> str:
    """임베딩에 넣는 글: 제목 경로를 앞에 붙인 본문."""
    head = " > ".join(seg["heading_path"])
    return f"{head}\n{seg['text']}" if head else seg["text"]


def resplit(seg: dict, root: Path, limit: int) -> list[dict]:
    """토큰 한도를 넘은 문단을 더 작은 조각으로 다시 나눈다. 줄 범위는 원래 문단 안에서 이어진다."""
    p = real_path(root, seg["path"])
    lines = read_lines(p)
    info = classify(lines)
    a, b = seg["start_line"], seg["end_line"]
    items = [(i + 1, info[i][1]) for i in range(a - 1, b) if info[i][0] is None]
    chunks = chunk_items(items, limit)
    if len(chunks) < 2:
        return [seg]
    chunks[0] = (a, *chunks[0][1:])
    for k in range(len(chunks) - 1):
        chunks[k] = (chunks[k][0], chunks[k + 1][0] - 1, chunks[k][2])
    chunks[-1] = (chunks[-1][0], b, chunks[-1][2])
    return [{**seg, "id": f"{seg['id']}.{k}", "start_line": s, "end_line": e, "text": t, "chars": nonspace(t),
             "part": k, "parts": len(chunks), "embedded": True, "excluded_reason": None}
            for k, (s, e, t) in enumerate(chunks)]


# ---------------------------------------------------------------- 통계

def report(segs: list[dict]) -> str:
    rows = []
    subjects = sorted({s["subject"] for s in segs})
    lens = [s["chars"] for s in segs if s["embedded"]]
    rows.append(f"기준: 본문 공백 제외 {MIN_CHARS}자 미만 제외, 본문 {MAX_CHARS}자 초과는 빈 줄 경계에서 조각 나눔")
    rows.append(f"{'과목':<12}{'전체':>6}{'임베딩':>7}{'짧음':>6}{'빈':>5}{'조각난 문단':>12}")
    for sub in subjects:
        ss = [s for s in segs if s["subject"] == sub]
        rows.append(f"{sub:<12}{len(ss):>6}{sum(s['embedded'] for s in ss):>7}"
                    f"{sum(s['excluded_reason'] == 'short' for s in ss):>6}{sum(s['excluded_reason'] == 'empty' for s in ss):>5}"
                    f"{sum(1 for s in ss if s['parts'] > 1 and s['part'] == 0):>12}")
    ex = Counter(s["excluded_reason"] for s in segs if not s["embedded"])
    rows.append(f"{'합계':<12}{len(segs):>6}{len(lens):>7}{ex['short']:>6}{ex['empty']:>5}"
                f"{sum(1 for s in segs if s['parts'] > 1 and s['part'] == 0):>12}")
    if lens:
        q = statistics.quantiles(lens, n=20)
        rows.append(f"임베딩 대상 글자 수(공백 제외): 최소 {min(lens)}, 중앙 {int(statistics.median(lens))}, "
                    f"p90 {int(q[17])}, p95 {int(q[18])}, 최대 {max(lens)}, 평균 {int(statistics.mean(lens))}")
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--references", type=Path, default=REFERENCES)
    add_sample_args(ap)
    args = ap.parse_args(argv)
    if args.sample:
        root, files = load_sample(args.sample, args.tiers)
        print(report(build_all(root, files=files)))
    else:
        print(report(build_all(args.references)))


if __name__ == "__main__":
    sys.exit(main())
