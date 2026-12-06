"""정답 쌍 파일로 문단 임베딩 검색의 재현율을 잰다.

  python -m experiments.analogy.measure <gold.json> [--embedder bge-m3] [--top-k 10] [--json out/result.json]
      [--sample <표본.json> --tiers core]   표본의 out 폴더를 읽고, 정답 쌍의 path 는 표본의 corpus_root 기준이 된다

각 쌍을 양방향 질의(a->b, b->a)로 본다. 질의 문단과 과목이 다른 문단을 유사도 순으로 놓았을 때 정답 문단의 순위를 구한다.
주 지표: 방향별 평균 hit@top-k (질의 2N개 중 정답이 top-k 안에 든 비율). 임베딩 대상에서 빠진 문단이 정답이면 unmatched 로 세고 실패다.
기준선: 무작위 기대값(k / 후보 수 평균), hash(글자 n-gram) 임베더.
"""

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from experiments.analogy import search as S
from experiments.analogy import segment as seg_mod

KS = (1, 3, 5, 10, 20)


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", seg_mod.nfc(s)).strip()


def quote_ok(line: str, quote: str) -> bool:
    q = norm_ws(quote)
    cands = {norm_ws(line), norm_ws(line.replace("**", "").replace("`", ""))}
    return not q or any(q in c or q.replace("**", "").replace("`", "") in c for c in cands)


def locate(segs, side, root, warnings, tag):
    """정답 한쪽의 문단. ('ok'|'unmatched'|'missing', 문단 인덱스 또는 None)"""
    rel, line = seg_mod.nfc(side["path"]), int(side["line"])
    idx = next((i for i, s in enumerate(segs) if s["path"] == rel and s["start_line"] <= line <= s["end_line"]), None)
    p = seg_mod.real_path(root, rel)
    if p is None:
        warnings.append(f"{tag}: 파일이 없다 {rel}")
    else:
        lines = seg_mod.read_lines(p)
        if not 1 <= line <= len(lines):
            warnings.append(f"{tag}: 줄 {line} 이 파일 범위({len(lines)}줄) 밖이다")
        elif side.get("quote") and not quote_ok(lines[line - 1], side["quote"]):
            warnings.append(f"{tag}: quote 가 {rel}:{line} 에 없다 (줄: {lines[line - 1].strip()[:60]!r})")
    if idx is None:
        return "missing", None
    if segs[idx]["subject"] != side.get("subject") and side.get("subject"):
        warnings.append(f"{tag}: 정답 파일의 과목 {side['subject']!r} 과 규칙상 과목 {segs[idx]['subject']!r} 이 다르다")
    return ("ok" if segs[idx]["embedded"] else "unmatched"), idx


def evaluate(pairs, segs, vecs, root, top_k, warnings):
    """쌍마다 두 방향 순위. 순위를 못 구한 방향은 None (unmatched·같은 과목 등)."""
    rows = []
    for p in pairs:
        pid = p.get("id", "?")
        sa, ia = locate(segs, p["a"], root, warnings, f"{pid}.a")
        sb, ib = locate(segs, p["b"], root, warnings, f"{pid}.b")
        row = {"id": pid, "idea": p.get("idea", ""), "lexical_overlap": p.get("lexical_overlap", "unknown"),
               "confidence": p.get("confidence", "unknown"), "status": "ok", "ranks": {"a->b": None, "b->a": None},
               "n_candidates": {"a->b": None, "b->a": None}, "subjects": [p["a"].get("subject"), p["b"].get("subject")]}
        if ia is not None and ib is not None:
            row["subjects"] = [segs[ia]["subject"], segs[ib]["subject"]]
        if sa != "ok" or sb != "ok":
            row["status"] = "unmatched" if "missing" not in (sa, sb) else "no_segment"
        elif segs[ia]["subject"] == segs[ib]["subject"]:
            row["status"] = "same_subject"
            warnings.append(f"{pid}: 두 문단의 과목이 같아 후보에서 빠진다")
        if row["status"] == "ok":
            for name, q, t in (("a->b", ia, ib), ("b->a", ib, ia)):
                cand = S.rank_candidates(segs, vecs, q)
                row["n_candidates"][name] = len(cand)
                row["ranks"][name] = next(r for r, (si, _) in enumerate(cand, 1) if si == t)
        else:                                      # 순위는 없지만 무작위 기대값을 위해 후보 수는 센다
            for name, q in (("a->b", ia), ("b->a", ib)):
                if q is not None:
                    subj = segs[q]["subject"]
                    row["n_candidates"][name] = sum(1 for s in segs if s["embedded"] and s["subject"] != subj)
        rows.append(row)
    return rows


def hit(ranks: list, k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else float("nan")


def summarize(rows, top_k):
    allq = [(r, d) for r in rows for d in ("a->b", "b->a")]
    ranks = [r["ranks"][d] for r, d in allq]
    ks = sorted(set(KS) | {top_k})
    out = {"n_pairs": len(rows), "n_queries": len(ranks), "top_k": top_k,
           "unmatched_pairs": sum(r["status"] == "unmatched" for r in rows),
           "no_segment_pairs": sum(r["status"] == "no_segment" for r in rows),
           "same_subject_pairs": sum(r["status"] == "same_subject" for r in rows),
           "hit": {str(k): hit(ranks, k) for k in ks}, "primary_hit_at_top_k": hit(ranks, top_k)}
    out["pair_any"] = sum(1 for r in rows if any(x is not None and x <= top_k for x in r["ranks"].values())) / len(rows)
    out["pair_both"] = sum(1 for r in rows if all(x is not None and x <= top_k for x in r["ranks"].values())) / len(rows)
    inf = float("inf")
    med = statistics.median([x if x is not None else inf for x in ranks]) if ranks else None
    out["median_rank"] = None if med is None or med == inf else med           # None = 절반 넘게 순위를 못 구함
    found = [x for x in ranks if x is not None]
    out["median_rank_found_only"] = statistics.median(found) if found else None
    ncs = [n for r in rows for n in r["n_candidates"].values() if n]
    out["mean_candidates"] = statistics.mean(ncs) if ncs else None
    out["random_hit"] = {str(k): min(1.0, k / out["mean_candidates"]) if ncs else None for k in ks}
    for key, fn in (("by_lexical_overlap", lambda r: r["lexical_overlap"]),
                    ("by_subject_pair", lambda r: " × ".join(sorted(str(s) for s in r["subjects"])))):
        groups = defaultdict(list)
        for r in rows:
            groups[fn(r)].extend(r["ranks"].values())
        out[key] = {g: {"queries": len(v), "hit_at_top_k": hit(v, top_k)} for g, v in sorted(groups.items())}
    return out


def fmt(x):
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def print_table(res):
    top_k = res["main"]["top_k"]
    m = res["main"]
    print(f"\n정답 쌍 {m['n_pairs']}개, 질의 {m['n_queries']}개. unmatched {m['unmatched_pairs']}, 문단 없음 {m['no_segment_pairs']}, 같은 과목 {m['same_subject_pairs']}")
    print(f"\n주 지표: 방향별 평균 hit@{top_k} = {m['primary_hit_at_top_k']:.3f}  (임베더 {res['embedder']})")
    ks = [str(k) for k in sorted(m["hit"], key=int)]
    base = res.get("baseline_hash")
    header = f"{'':<22}" + "".join(f"{'hit@' + k:>8}" for k in ks)
    print("\n" + header)
    print(f"{res['embedder']:<22}" + "".join(f"{m['hit'][k]:>8.3f}" for k in ks))
    if base:
        print(f"{'hash (n-gram)':<22}" + "".join(f"{base['hit'][k]:>8.3f}" for k in ks))
    print(f"{'무작위 기대':<22}" + "".join(f"{fmt(m['random_hit'][k]):>8}" for k in ks))
    print(f"\n쌍 단위 hit@{top_k}: 한 방향이라도 {m['pair_any']:.3f}, 양방향 모두 {m['pair_both']:.3f}")
    print(f"순위 중앙값: {fmt(m['median_rank'])} (순위를 구한 질의만: {fmt(m['median_rank_found_only'])}), 평균 후보 수 {fmt(m['mean_candidates'])}")
    if base:
        print(f"hash 기준선: 주 지표 {base['primary_hit_at_top_k']:.3f}, 중앙값 {fmt(base['median_rank'])}")
    for key, title in (("by_lexical_overlap", "lexical_overlap 별"), ("by_subject_pair", "과목 조합별")):
        print(f"\n{title} hit@{top_k}")
        for g, v in m[key].items():
            hb = f"  (hash {base[key][g]['hit_at_top_k']:.3f})" if base and g in base[key] else ""
            print(f"  {g:<32} 질의 {v['queries']:>3}  {v['hit_at_top_k']:.3f}{hb}")
    print(f"\n쌍마다 순위 (a->b / b->a)")
    for r in res["pairs"]:
        hb = ""
        if base:
            hb = "  hash " + "/".join(fmt(x) for x in res["baseline_hash_ranks"].get(r["id"], [None, None]))
        print(f"  {r['id']:<6} {r['status']:<12} {fmt(r['ranks']['a->b']):>5} / {fmt(r['ranks']['b->a']):<5} {r['lexical_overlap']:<8} {r['idea'][:40]}{hb}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gold", type=Path)
    ap.add_argument("--embedder", choices=["bge-m3", "hash"], default="bge-m3")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--json", type=Path, dest="json_out")
    ap.add_argument("--references", type=Path, default=seg_mod.REFERENCES)
    seg_mod.add_sample_args(ap)
    args = ap.parse_args(argv)
    out = seg_mod.sample_out_dir(args.sample, args.tiers, S.OUT)
    if args.sample:
        args.references = seg_mod.load_sample(args.sample, args.tiers)[0]

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    pairs = gold["pairs"]
    segs = S.load_segments(out)
    warnings: list[str] = []
    vecs = S.load_vectors(args.embedder, segs, out, args.references)
    rows = evaluate(pairs, segs, vecs, args.references, args.top_k, warnings)
    res = {"gold_status": gold.get("status"), "embedder": args.embedder, "main": summarize(rows, args.top_k), "pairs": rows,
           "segments": {"total": len(segs), "embedded": len(S.embedded_rows(segs))}, "warnings": warnings}
    if args.embedder != "hash":
        hrows = evaluate(pairs, segs, S.load_vectors("hash", segs, out, args.references), args.references, args.top_k, [])
        res["baseline_hash"] = summarize(hrows, args.top_k)
        res["baseline_hash_ranks"] = {r["id"]: [r["ranks"]["a->b"], r["ranks"]["b->a"]] for r in hrows}
    print_table(res)
    if warnings:
        print("\n경고")
        for w in warnings:
            print("  -", w)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n저장: {args.json_out}")


if __name__ == "__main__":
    sys.exit(main())
