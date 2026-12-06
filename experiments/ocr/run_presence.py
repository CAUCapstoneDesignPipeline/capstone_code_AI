"""필기 여부 판정을 돌리고 E3 표본을 확정한다.

  python -m experiments.ocr.run_presence --inventory inv.json --pdf-root ROOT --work-dir OUT \
      --instruction handwriting_presence.md [--dpi 100] [--judge-workers 4] [--seed N]

세 판정 모델 가운데 둘 이상이 handwriting=true 인 쪽을 필기 쪽으로 본다.
필기 쪽이 있는 PDF 가 10개 미만이면 그 사실을 기록하고 E3 표본을 만들지 않는다.
조정용·확인용 30쪽은 PDF 단위로 겹치지 않는다. 이미 확정된 표본은 바꾸지 않는다.
결과 OUT/e3/presence.json 에는 쪽 id 와 표만 있다.
"""

import argparse
import random
import sys

from experiments.ocr import common, judge, render
from experiments.ocr.verdict import JUDGES

MIN_PDFS = 10
SET_SIZE = 30


def hand_pages(presence: dict) -> dict:
    """{쪽 id: 판정들} 에서 둘 이상이 true 인 쪽만."""
    return {k: v for k, v in presence.items() if sum(1 for j in JUDGES if (v.get(j) or {}).get("handwriting") is True) >= 2}


def split_e3(pages: list[dict], seed: int, size: int = SET_SIZE) -> dict:
    """pages: [{"pdf","page","subject"}] 필기 쪽. PDF 단위로 조정용·확인용을 나눈다."""
    rng = random.Random(f"{seed}:e3split")
    by_pdf = {}
    for p in pages:
        by_pdf.setdefault(p["pdf"], []).append(p)
    order = sorted(by_pdf, key=lambda k: (-len(by_pdf[k]), rng.random()))
    groups = {"tune": [], "confirm": []}
    count = {"tune": 0, "confirm": 0}
    for pid in order:                                # 쪽 수가 비슷해지게 적은 쪽에 넣는다
        name = min(count, key=lambda k: (count[k], k))
        groups[name].append(pid)
        count[name] += len(by_pdf[pid])
    out = {}
    for name, pids in groups.items():
        pools = {pid: rng.sample(by_pdf[pid], len(by_pdf[pid])) for pid in pids}
        sel = []
        while len(sel) < size and any(pools.values()):
            for pid in sorted(pools):
                if pools[pid] and len(sel) < size:
                    sel.append(pools[pid].pop())
        out[name] = sorted(sel, key=lambda x: (x["pdf"], x["page"]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap)
    ap.add_argument("--instruction", required=True, help="필기 여부 판정 지시문 (스키마는 같은 이름 .schema.json)")
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--seed", type=int)
    judge.add_judge_args(ap)
    a = ap.parse_args(argv)
    path = common.samples_path(a.work_dir)
    samples = common.read_json(path)
    if not samples:
        raise SystemExit("samples.json 이 없다 (sample 먼저)")
    if samples["e3"].get("status") in ("fixed", "not_enough_handwriting"):
        print(f"E3 표본은 이미 {samples['e3']['status']} 상태다. 바꾸지 않는다.")
        return 0
    inv = common.load_inventory(a.inventory)
    ins = judge.Instruction(a.instruction)
    js = judge.Judges(a.work_dir, a.codex_bin, a.copilot_bin)
    cands = samples["e3"]["candidates"]
    jobs, keys = [], []
    for c in cands:
        img = render.render_page(common.resolve_pdf(a.pdf_root, inv[c["pdf"]]), c["pdf"], c["page"], a.dpi, False, a.work_dir)[0]
        for name in JUDGES:
            jobs.append((name, ins, img, None))
            keys.append((common.page_key(c["pdf"], c["page"]), name))
    try:
        res = js.ask_many(jobs, a.judge_workers)
    except judge.JudgeLimit as e:
        print(f"판정 중단: {e}. 같은 명령을 다시 돌리면 이미 받은 응답은 다시 부르지 않는다.")
        return 2
    presence = {}
    for (pk, name), r in zip(keys, res):
        presence.setdefault(pk, {})[name] = r
    common.write_json(f"{a.work_dir}/e3/presence.json", presence)
    errs = sum(1 for r in res if not r or "error" in r)
    hw = hand_pages(presence)
    hw_items = [c for c in cands if common.page_key(c["pdf"], c["page"]) in hw]
    n_pdf = len({c["pdf"] for c in hw_items})
    print(f"후보 {len(cands)}쪽, 판정 오류 {errs}건, 필기 쪽 {len(hw_items)}, 필기 PDF {n_pdf}개")
    e3 = samples["e3"]
    e3.update({"presence_judged": len(cands), "handwriting_pages": len(hw_items), "handwriting_pdfs": n_pdf})
    if n_pdf < MIN_PDFS:
        e3["status"] = "not_enough_handwriting"
        print(f"필기 PDF 가 {MIN_PDFS}개 미만이다. E3 표본을 만들지 않는다.")
    else:
        sp = split_e3(hw_items, samples["seed"] if a.seed is None else a.seed)
        e3.update(sp)
        e3["status"] = "fixed"
        print(f"E3 조정 {len(sp['tune'])}쪽/{len({x['pdf'] for x in sp['tune']})}개, "
              f"확인 {len(sp['confirm'])}쪽/{len({x['pdf'] for x in sp['confirm']})}개")
    common.write_json(path, samples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
