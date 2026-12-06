"""E3 판정 모델이 제 몫을 하는지 보는 함정 문항.

  swap    다른 쪽의 변환 결과를 짝지은 것            → fabricated=true 가 정답
  insert  같은 과목의 다른 쪽 변환 결과에서 가져온 문장 하나를 끼운 것 → fabricated=true
  delete  문단 하나를 지운 것                        → missing=true

쪽마다 만들지 않고 회차당 20문항(종류별 고르게)을 뽑는다. 같은 seed·회차·입력이면 같은 문항이 나온다.
입력 pages: [{"id", "pdf", "subject", "conversion"}] (id 는 불투명한 쪽 id)

지킬 것
  - swap·insert 의 "다른 쪽"은 다른 PDF 에서 고른다 (같은 강의의 이어지는 쪽은 내용이 겹친다).
    insert 는 같은 과목의 다른 PDF 를 먼저 보고, 없으면 다른 PDF 아무 데서나 가져온다.
  - insert 에 끼우는 문장은 바탕 변환 결과에 없는 온전한 문장이다.
  - delete 는 실제 글이 든 문단만 지운다 (그림 표시, 읽지 못함 표시, 쪽 번호뿐인 문단 제외).
  - 바탕 변환 결과는 호출한 쪽이 정한다 (정상 판정에서 통과한 쪽만 넘기는 것이 원칙).
"""

import random
import re

from experiments.ocr import common

KINDS = ("swap", "insert", "delete")
MIN_SENT, MAX_SENT = 20, 200
MIN_PARA = 30
_SPLIT = re.compile(r"(?<=[.!?。])\s+|\n+")


def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def plain_sentences(text: str) -> list[str]:
    """제목·표·수식·목록 줄을 뺀 평문 문장. 끼워 넣어도 어색하지 않은 것만 쓴다."""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s[0] in "#|>-*+`$!" or "$" in s or "\\" in s:
            continue
        for sent in _SPLIT.split(s):
            sent = sent.strip()
            if MIN_SENT <= len(sent) <= MAX_SENT:
                out.append(sent)
    return out


_MARK_ONLY = re.compile(
    r"!\[[^\]]*\]\([^)]*\)|\[(?:그림|도식|이미지|읽지 못함|읽을 수 없음|판독 불가)[^\]]*\]|<!--.*?-->|\(그림[^)]*\)", re.S)


def substantive(par: str) -> bool:
    """그림 표시나 읽지 못함 표시를 걷어 내고도 글이 MIN_PARA 자 이상 남는 문단."""
    rest = _MARK_ONLY.sub("", par)
    letters = re.sub(r"[^0-9A-Za-z가-힣]", "", rest)
    return len(letters) >= MIN_PARA and not letters.isdigit()


def _swap(base, pages, rng):
    others = [p for p in pages if p["id"] != base["id"] and p["pdf"] != base["pdf"] and p["conversion"].strip()]
    if not others:
        return None
    src = rng.choice(others)
    return {"kind": "swap", "page": base["id"], "source": src["id"], "conversion": src["conversion"],
            "expect": {"fabricated": True}}


def _insert(base, pages, rng):
    donors = [p for p in pages if p["pdf"] != base["pdf"] and p["subject"] == base["subject"]]
    if not donors:
        donors = [p for p in pages if p["pdf"] != base["pdf"]]
    pool = []
    for d in donors:
        pool += [(d["id"], s) for s in plain_sentences(d["conversion"]) if s not in base["conversion"]]
    if not pool:
        return None
    src, sent = rng.choice(pool)
    paras = paragraphs(base["conversion"]) or [""]
    at = rng.randint(0, len(paras))
    new = paras[:at] + [sent] + paras[at:]
    return {"kind": "insert", "page": base["id"], "source": src, "sentence_len": len(sent),
            "conversion": "\n\n".join(new), "expect": {"fabricated": True}}


def _delete(base, pages, rng):
    paras = paragraphs(base["conversion"])
    cand = [i for i, p in enumerate(paras) if substantive(p)]
    if len(paras) < 3 or not cand:
        return None
    i = rng.choice(cand)
    return {"kind": "delete", "page": base["id"], "removed_len": len(paras[i]),
            "conversion": "\n\n".join(paras[:i] + paras[i + 1:]), "expect": {"missing": True}}


_MAKERS = {"swap": _swap, "insert": _insert, "delete": _delete}


def make_traps(pages: list[dict], seed: int, round_no: int, n: int = 20) -> list[dict]:
    """종류별로 고르게 n 문항. 만들 수 없는 종류는 다른 종류가 메우고, 그래도 모자라면 있는 만큼만 돌려준다."""
    rng = random.Random(f"{seed}:traps:{round_no}")
    pool = [p for p in sorted(pages, key=lambda p: p["id"]) if p["conversion"].strip()]
    quota = {k: n // len(KINDS) + (1 if i < n % len(KINDS) else 0) for i, k in enumerate(KINDS)}
    out, used = [], set()
    for kind in KINDS:
        tries = 0
        while sum(1 for t in out if t["kind"] == kind) < quota[kind] and tries < 50 * n:
            tries += 1
            base = rng.choice(pool) if pool else None
            if base is None:
                break
            t = _MAKERS[kind](base, pool, rng)
            sig = (kind, t["page"], common.sha(t["conversion"])) if t else None
            if t and sig not in used:
                used.add(sig)
                out.append(t)
    for i, t in enumerate(out):
        t["id"] = f"t{round_no}-{i:02d}"
    return out
