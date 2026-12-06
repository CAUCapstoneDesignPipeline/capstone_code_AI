"""E2 보조 분석: 세 후보가 똑같이 틀린 쪽(정답 쪽의 문제로 보이는 쪽)을 가려 내고, 그런 쪽을 뺀 수치를 따로 낸다.

  python -m experiments.ocr.e2_common --work-dir OUT --set tune --dpi 150 --label scan-1 [--half]

가리는 규칙 (기계적)
  쪽 하나에서 후보가 모두 성공했고,
    (1) 후보마다 정답과의 편집 거리 CER 이 BIG(0.05) 이상이며
    (2) 후보 둘씩의 결과끼리 편집 거리 CER 이 CLOSE(0.02) 이하이다.
  후보들이 서로는 거의 같은데 정답과 모두 크게 다르면, 글자 층의 읽기 순서나 숨은 글자처럼 정답 쪽의 문제로 본다.
주 지표는 빼지 않은 값이다. 뺀 값은 참고용으로만 낸다. hyp 파일은 run_e2 가 OUT/e2/ 에 쓴다 (개인 자료라 저장소 밖).
"""

import argparse
import itertools
import sys
from pathlib import Path

from experiments.ocr import cer, common

BIG = 0.05
CLOSE = 0.02


def flag_pages(hyps: dict[str, dict[str, str]], refs: dict[str, str]) -> set:
    """hyps: {후보: {쪽: 변환 결과}}, refs: {쪽: 정답}. 규칙에 걸린 쪽 id 집합."""
    flagged = set()
    cands = list(hyps)
    for page, ref in refs.items():
        if not all(page in hyps[c] for c in cands):
            continue
        if any((cer.compare(ref, hyps[c][page])["cer"] or 0) < BIG for c in cands):
            continue
        if all((cer.compare(hyps[a][page], hyps[b][page])["cer"] or 0) <= CLOSE for a, b in itertools.combinations(cands, 2)):
            flagged.add(page)
    return flagged


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--set", default="tune")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--label", required=True)
    a = ap.parse_args(argv)
    e2 = Path(a.work_dir) / "e2"
    res = common.read_json(e2 / "results.json", {})
    sel = {k: r for k, r in res.items() if r["set"] == a.set and r["dpi"] == a.dpi and r["half"] == a.half and str(r["label"]) == a.label}
    if len(sel) < 2:
        raise SystemExit("해당 설정의 결과가 둘 미만이다")
    hyps, refs, rows = {}, {}, {}
    for k, r in sel.items():
        h = common.read_json(e2 / f"hyp-{k}.json", {})
        hyps[r["provider"]] = {p: v["hyp"] for p, v in h.items()}
        refs.update({p: v["ref"] for p, v in h.items()})
        rows[r["provider"]] = {x["page"]: x for x in common.read_json(e2 / f"pages-{k}.json", []) if x["ok"]}
    flagged = flag_pages(hyps, refs)
    print(f"후보 {sorted(hyps)}, 쪽 {len(refs)}, 규칙에 걸린 쪽 {len(flagged)} (BIG={BIG}, CLOSE={CLOSE})")
    for p, pr in sorted(rows.items()):
        full = cer.aggregate(list(pr.values()))
        kept = cer.aggregate([x for pg, x in pr.items() if pg not in flagged])
        f = lambda g: f"median={g['median_cer']:.4f} pooled={g['pooled_cer']:.4f} bag_median={g['median_bag_cer']:.4f} bag_pooled={g['pooled_bag_cer']:.4f}"
        print(f"  {p}: 전체 {full['pages']}쪽 {f(full)} pass={full['pass']} | 뺀 뒤 {kept['pages']}쪽 {f(kept)} pass={kept['pass']}")
    common.write_json(e2 / f"common-{a.set}-{a.dpi}-{a.label}.json", {"flagged": sorted(flagged)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
