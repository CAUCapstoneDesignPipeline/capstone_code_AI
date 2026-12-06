"""표본 파일을 검사한다. 문제가 있으면 목록을 출력하고 0이 아닌 코드로 끝난다.

  python -m experiments.analogy.check_sample <표본.json>

검사: 모든 path 가 실제 파일, corpus_root 아래 md(assets/ 와 최상위 README.md 제외)가 notes+excluded 에 빠짐없이 한 번씩,
subject 가 최상위 폴더와 같음, tier 값(다섯 등급), themes(테마마다 과목 2개 이상, lines 범위),
core_* 노트의 테마 id·tier 가 structural 테마 수(2개 이상 strong, 1개 single, 0개 repeat)와 맞는지·structural_themes 개수.
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiments.analogy import segment as seg_mod

nfc = seg_mod.nfc


def theme_table(themes) -> dict:
    """themes 를 {id: 선언된 과목 목록 또는 None} 으로. 목록(객체/문자열)과 {id: ...} 둘 다 받는다."""
    out = {}
    if isinstance(themes, dict):
        for k, v in themes.items():
            out[str(k)] = v.get("subjects") if isinstance(v, dict) else None
    else:
        for t in themes or []:
            if isinstance(t, dict):
                out[str(t.get("id"))] = t.get("subjects")
            else:
                out[str(t)] = None
    return out


CORE_TIERS = seg_mod.TIER_ALIASES["core"]


def theme_kinds(themes) -> dict:
    """{id: kind}. 목록 형태(객체)만 kind 를 갖는다."""
    if isinstance(themes, dict):
        return {str(k): v.get("kind") for k, v in themes.items() if isinstance(v, dict)}
    return {str(t.get("id")): t.get("kind") for t in themes or [] if isinstance(t, dict)}


def disk_notes(root: Path) -> dict[str, Path]:
    found = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if nfc(d) != "assets"]
        for fn in fns:
            if not fn.endswith(".md"):
                continue
            p = Path(dp) / fn
            rel = nfc(str(p.relative_to(root)))
            if rel != "README.md":
                found[rel] = p
    return found


def check(data: dict) -> tuple[list[str], list[tuple]]:
    """(문제 목록, [(tier, subject, chars)] 집계용)"""
    problems, rows = [], []
    root = Path(data["corpus_root"])
    items = [("notes", i) for i in data.get("notes", [])] + [("excluded", i) for i in data.get("excluded", [])]
    seen = Counter(nfc(i["path"]) for _, i in items)
    for rel, n in seen.items():
        if n > 1:
            problems.append(f"{rel}: {n}번 분류됐다")
    on_disk = disk_notes(root)
    for rel in sorted(set(on_disk) - set(seen)):
        problems.append(f"{rel}: 분류에서 빠졌다")
    themes = theme_table(data["themes"]) if "themes" in data else None
    kinds = theme_kinds(data["themes"]) if "themes" in data else {}
    theme_subjects = defaultdict(set)
    for kind, i in items:
        rel = nfc(i["path"])
        p = seg_mod.real_path(root, rel)
        if p is None:
            problems.append(f"{rel}: 실제 파일이 아니다")
        elif rel not in on_disk:
            problems.append(f"{rel}: corpus_root 의 md 대상(assets/·최상위 README 제외) 밖이다")
        top = rel.split("/")[0]
        if i.get("subject") != top and nfc(str(i.get("subject"))) != top:
            problems.append(f"{rel}: subject {i.get('subject')!r} 가 최상위 폴더 {top!r} 와 다르다")
        tier = i.get("tier")
        if tier not in seg_mod.TIERS:
            problems.append(f"{rel}: tier {tier!r} 는 {'/'.join(seg_mod.TIERS)} 가 아니다")
        for tid in i.get("themes", []) or []:
            theme_subjects[str(tid)].add(top)
        if tier in CORE_TIERS:
            ids = i.get("themes") or []
            if not ids:
                problems.append(f"{rel}: {tier} 인데 테마가 없다")
            for tid in ids:
                if themes is None or str(tid) not in themes:
                    problems.append(f"{rel}: 테마 {tid!r} 가 themes 에 없다")
            if themes is not None and all(str(t) in themes for t in ids) and ids:
                k = sum(1 for t in ids if kinds.get(str(t)) == "structural")
                want = "core_strong" if k >= 2 else "core_single" if k == 1 else "core_repeat"
                if tier != want:
                    problems.append(f"{rel}: structural 테마 {k}개면 {want} 인데 tier 가 {tier}")
                if i.get("structural_themes") != k:
                    problems.append(f"{rel}: structural_themes {i.get('structural_themes')!r} 가 실제 개수 {k} 와 다르다")
        if i.get("lines") is not None and p is not None:
            n = len(seg_mod.read_lines(p))
            try:
                a, b = i["lines"][:2]
                if not (1 <= a <= b <= n):
                    problems.append(f"{rel}: lines {i['lines']} 가 파일 길이 {n}줄 밖이다")
            except (TypeError, ValueError):
                problems.append(f"{rel}: lines {i['lines']!r} 모양이 [시작, 끝] 이 아니다")
        chars = i.get("chars")
        if chars is None and p is not None:
            chars = len(p.read_text(encoding="utf-8", errors="replace"))
        rows.append((tier, top, chars or 0, kind))
    if themes is not None:
        for tid, declared in themes.items():
            subs = set(theme_subjects.get(tid, set())) | {nfc(str(s)) for s in (declared or [])}
            if len(subs) < 2:
                problems.append(f"테마 {tid}: 과목이 {len(subs)}개뿐이다 {sorted(subs)}")
    return problems, rows


def table(rows: list[tuple]) -> str:
    subjects = sorted({r[1] for r in rows})
    tiers = list(seg_mod.TIERS)
    cnt, chars = Counter(), Counter()
    for tier, sub, c, _ in rows:
        cnt[(tier, sub)] += 1
        chars[(tier, sub)] += c
    out = [f"{'과목':<20}" + "".join(f"{t + ' 수':>18}{'글자':>10}" for t in tiers)]
    for sub in subjects + ["합계"]:
        line = f"{sub:<20}"
        for t in tiers:
            n = sum(cnt[(t, s)] for s in subjects) if sub == "합계" else cnt[(t, sub)]
            c = sum(chars[(t, s)] for s in subjects) if sub == "합계" else chars[(t, sub)]
            line += f"{n:>18}{c:>10}"
        out.append(line)
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sample", type=Path)
    args = ap.parse_args(argv)
    problems, rows = check(json.loads(args.sample.read_text(encoding="utf-8")))
    print(table(rows))
    if problems:
        print(f"\n문제 {len(problems)}건")
        for p in problems:
            print("  -", p)
        return 1
    print("\n문제 없음")
    return 0


if __name__ == "__main__":
    sys.exit(main())
