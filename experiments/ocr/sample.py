"""표본을 한 번 뽑아 samples.json 에 고정한다. 이미 있으면 바꾸지 않는다.

E2: 종류 text 이고 필기 후보가 아닌 PDF 에서, 글자 층이 충분한 쪽을 PDF 당 최대 2쪽.
    조정용 30쪽과 확인용 30쪽은 PDF 단위로 겹치지 않고, 과목을 번갈아 고른다.
E3: 필기 후보 PDF 에서 후보 쪽을 최대 120쪽 뽑아 둔다. 필기 여부 판정(run_presence) 뒤에 확정한다.

  python -m experiments.ocr.sample --inventory inventory.json --pdf-root ROOT --work-dir OUT
"""

import argparse
import random
import sys

from experiments.ocr import common

MIN_CHARS = 200
PER_PDF = 2
SET_SIZE = 30
E3_CANDIDATES = 120
SEED = 20260101


def _round_robin(groups: dict, rng: random.Random) -> list:
    """과목별 목록을 돌아가며 하나씩 꺼내 한 줄로 늘어놓는다."""
    keys = sorted(groups)
    rng.shuffle(keys)
    queues = {k: list(groups[k]) for k in keys}
    for q in queues.values():
        rng.shuffle(q)
    out = []
    while any(queues.values()):
        for k in keys:
            if queues[k]:
                out.append(queues[k].pop())
    return out


def _pages_of(entry, min_chars=MIN_CHARS):
    return [i for i, p in enumerate(entry["pages"]) if p["chars"] >= min_chars]


def pick_e2(inv: dict, seed: int = SEED, size: int = SET_SIZE, per_pdf: int = PER_PDF) -> dict:
    rng = random.Random(f"{seed}:e2")
    elig = [e for e in inv.values()
            if e["kind"] == "text" and not e["handwriting_candidate"]
            and not e.get("tiny_non_lecture_suspect") and _pages_of(e)]
    by_subject = {}
    for e in sorted(elig, key=lambda e: e["id"]):
        by_subject.setdefault(e["subject"], []).append(e["id"])
    order = _round_robin(by_subject, rng)           # 과목이 고르게 섞인 PDF 순서
    sets = {"tune": [], "confirm": []}
    pdfs = {"tune": [], "confirm": []}
    for n, pid in enumerate(order):                   # 번갈아 나눠 PDF 가 겹치지 않게 한다
        name = "tune" if n % 2 == 0 else "confirm"
        if len(sets[name]) >= size:
            name = "confirm" if name == "tune" else "tune"
            if len(sets[name]) >= size:
                break
        pages = _pages_of(inv[pid])
        picked = sorted(rng.sample(pages, min(per_pdf, len(pages))))
        for pg in picked:
            if len(sets[name]) < size:
                sets[name].append({"pdf": pid, "page": pg, "subject": inv[pid]["subject"]})
        pdfs[name].append(pid)
    return sets


def pick_e3_candidates(inv: dict, seed: int = SEED, total: int = E3_CANDIDATES) -> list:
    rng = random.Random(f"{seed}:e3")
    cands = sorted((e for e in inv.values() if e["handwriting_candidate"] and e["pages"]), key=lambda e: e["id"])
    pools = {}
    for e in cands:
        pages = list(range(len(e["pages"])))
        rng.shuffle(pages)
        pools[e["id"]] = pages
    out = []
    while len(out) < total and any(pools.values()):
        for pid in sorted(pools):
            if pools[pid] and len(out) < total:
                out.append({"pdf": pid, "page": pools[pid].pop(), "subject": inv[pid]["subject"]})
    return sorted(out, key=lambda x: (x["pdf"], x["page"]))


def build(inv: dict, seed: int = SEED) -> dict:
    e2 = pick_e2(inv, seed)
    return {"seed": seed, "e2": e2,
            "e3": {"candidates": pick_e3_candidates(inv, seed), "status": "pending_presence"}}


def summary(s: dict) -> str:
    e2t, e2c = s["e2"]["tune"], s["e2"]["confirm"]
    ok = not ({x["pdf"] for x in e2t} & {x["pdf"] for x in e2c})
    e3 = s["e3"]
    return (f"E2 조정 {len(e2t)}쪽/{len({x['pdf'] for x in e2t})}개, 확인 {len(e2c)}쪽/{len({x['pdf'] for x in e2c})}개, "
            f"PDF 겹침 없음={ok} | E3 후보 {len(e3['candidates'])}쪽/{len({x['pdf'] for x in e3['candidates']})}개, 상태 {e3['status']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    path = common.samples_path(a.work_dir)
    existing = common.read_json(path)
    if existing:
        print("이미 고정된 표본이 있다. 바꾸지 않는다.")
        print(summary(existing))
        return 0
    inv = common.load_inventory(a.inventory)
    s = build(inv, a.seed)
    common.write_json(path, s)
    print(summary(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
