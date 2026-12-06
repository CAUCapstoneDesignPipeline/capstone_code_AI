"""글자 오류율(CER). 글자 층 글(정답)과 변환 결과를 견준다.

정규화 normalize() 는 정답과 변환 결과에 똑같이 적용한다.
  1. 유니코드 NFC, 합자(ﬁ ﬂ 등)는 풀고 따옴표·긴 줄표는 ASCII 로, 폭 없는 문자는 지운다
  2. 코드 울타리(```)와 HTML 태그(<br> 등)를 지운다
  3. Markdown 그림·링크는 안쪽 글만 남긴다
  4. LaTeX 구분자 $$ $ \\( \\) \\[ \\] 를 지운다 (수식 안의 글자는 남긴다)
  5. 줄 맨 앞의 제목 표시(#), 인용(>), 목록 표시(-, *, +)를 지우고, 표의 | 와 --- 줄을 지운다
  6. 남은 강조·기호 * _ ` ~ \\ 와 글머리 기호(•, ◦, ▪, ● 등, 줄 어디에 있어도)를 지운다
  7. 공백·줄바꿈은 한 칸으로 접는다
  8. 영문은 대소문자를 구분하지 않는다 (작은 대문자 글꼴의 글자 층을 견주기 위해)
cer() 는 기본으로 공백을 모두 뺀 글자 열로 센다 (줄 바꿈·띄어쓰기 차이는 틀린 글자로 보지 않는다).

지표
  cer        편집 거리(삽입·삭제·치환 각 1) / 정답 글자 수. 주 지표
  bag_cer    글자 다중집합 기준. max(빠진 글자 수, 늘어난 글자 수) / 정답 글자 수. 순서 차이에 덜 민감하고
             편집 거리의 하한이다
집계는 쪽별 값의 중앙값(median)과 전체 합산(pooled = 편집 거리 합 / 정답 글자 수 합) 둘 다 낸다.
기준: 100자에 2자 이하 (0.02).
"""

import re
import statistics
import unicodedata
from collections import Counter

THRESHOLD = 0.02

_MAP = str.maketrans({
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
    "‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-",
    "\u00a0": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00ad": "",
})
_FENCE = re.compile(r"^\s*```.*$", re.M)
_TAG = re.compile(r"</?[A-Za-z][^>\n]*>")
_IMG = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_TEX = re.compile(r"\$\$|\$|\\\(|\\\)|\\\[|\\\]")
_TABLE_RULE = re.compile(r"^\s*\|?[\s:\-|]{3,}\|?\s*$", re.M)
_LINE_HEAD = re.compile(r"^[ \t]*(?:#{1,6}[ \t]+|>+[ \t]*|[-*+][ \t]+)+", re.M)
_SYMBOLS = re.compile(r"[*_`~\\|•◦▪▫●○■□‣∙]")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").translate(_MAP)
    t = _FENCE.sub("", t)
    t = _TAG.sub("", t)
    t = _IMG.sub(r"\1", t)
    t = _LINK.sub(r"\1", t)
    t = _TEX.sub("", t)
    t = _TABLE_RULE.sub("", t)
    t = _LINE_HEAD.sub("", t)
    t = _SYMBOLS.sub("", t)
    return _SPACE.sub(" ", t).strip().casefold()


def edit_distance(a: str, b: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        pass
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def bag_distance(a: str, b: str) -> int:
    ca, cb = Counter(a), Counter(b)
    missing = sum((ca - cb).values())
    extra = sum((cb - ca).values())
    return max(missing, extra)


def compare(reference: str, hypothesis: str, ignore_space: bool = True) -> dict:
    """쪽 하나의 수치. ref_len 이 0 이면 cer 는 None (정답이 비어 견줄 수 없다)."""
    r, h = normalize(reference), normalize(hypothesis)
    if ignore_space:
        r, h = r.replace(" ", ""), h.replace(" ", "")
    n = len(r)
    d, bd = edit_distance(r, h), bag_distance(r, h)
    return {"ref_len": n, "hyp_len": len(h), "dist": d, "bag_dist": bd,
            "cer": d / n if n else None, "bag_cer": bd / n if n else None}


def aggregate(rows: list[dict]) -> dict:
    """쪽별 compare() 결과들의 요약. 중앙값과 합산을 함께 낸다."""
    rows = [r for r in rows if r.get("cer") is not None]
    if not rows:
        return {"pages": 0}
    total = sum(r["ref_len"] for r in rows)
    out = {
        "pages": len(rows),
        "median_cer": statistics.median(r["cer"] for r in rows),
        "pooled_cer": sum(r["dist"] for r in rows) / total,
        "median_bag_cer": statistics.median(r["bag_cer"] for r in rows),
        "pooled_bag_cer": sum(r["bag_dist"] for r in rows) / total,
    }
    out["pass"] = out["median_cer"] <= THRESHOLD and out["pooled_cer"] <= THRESHOLD
    return out
