"""관문 실험의 후보 선정 재설계 방법(R1·R2·R4)을 기준(M0)과 같은 정답·같은 지표로 잰다.

  python -m experiments.analogy.redesign queries <정답.json> [--sample S --tiers T] --out <queries.json> [--batch-size 12]
  python -m experiments.analogy.redesign measure <정답.json> [--sample S --tiers T] [--gen <폴더>] [--json 결과.json]
                                         [--rerank-out <폴더>] [--rerank-top 50]
  python -m experiments.analogy.redesign rerank-measure <정답.json> [--sample S --tiers T] --picked <폴더> [--json 결과.json]
                                         [--rerank-in <폴더>]

방법: M0 기준(질의 문단 벡터의 코사인 순위), R1 노트 먼저(노트마다 최고 문단 하나만 남긴 순위),
R2-gen(생성 글과의 최대 코사인 순위), R2-fused(M0과 R2-gen의 RRF, R2의 대표), R4(LLM이 고른 순서, rerank-measure).
후보는 항상 질의 문단과 과목이 다른 임베딩 대상 문단이다. 정답 폴더(gold/)는 읽지 않는다. 정답 파일은 인자로만 받는다.

생성 글(--gen 폴더의 gen-*.json): [{"qid", "summary", "analogs": [{"subject", "text"}]}]
고른 순서(--picked 폴더의 picked-*.json): [{"qid", "ranked": ["cid", ...]}]  (최대 10개)
"""

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.analogy import measure as M
from experiments.analogy import search as S
from experiments.analogy import segment as seg_mod

KS = (1, 3, 5, 10, 20, 50, 100)
TOP_K = 10
RRF_K = 60
DIRS = ("a->b", "b->a")
METHODS = ("M0", "R1", "R2-gen", "R2-fused")
CANDIDATE_TEXT_CHARS = 700
QUERIES_PER_RERANK_FILE = 4


# ---------------------------------------------------------------- 공통

def qid_of(seg: dict) -> str:
    return seg.get("id") or f"{seg['path']}:{seg['start_line']}"


def load_gold(path: Path):
    gold = json.loads(Path(path).read_text(encoding="utf-8"))
    return gold, gold["pairs"]


def pair_sides(pairs, segs, root, warnings):
    """쌍마다 [(방향, 질의 문단 인덱스, 정답 문단 인덱스)]와 상태. measure.evaluate 와 같은 규칙."""
    out = []
    for p in pairs:
        pid = p.get("id", "?")
        sa, ia = M.locate(segs, p["a"], root, warnings, f"{pid}.a")
        sb, ib = M.locate(segs, p["b"], root, warnings, f"{pid}.b")
        status = "ok"
        if sa != "ok" or sb != "ok":
            status = "unmatched" if "missing" not in (sa, sb) else "no_segment"
        elif segs[ia]["subject"] == segs[ib]["subject"]:
            status = "same_subject"
            warnings.append(f"{pid}: 두 문단의 과목이 같아 후보에서 빠진다")
        out.append({"pair": p, "status": status, "ia": ia, "ib": ib, "sa": sa, "sb": sb})
    return out


def gold_query_indices(sides, segs) -> list[int]:
    """정답 쌍 양쪽의 정답 문단 중 임베딩 대상인 것(중복 없이, qid 순)."""
    idx = {}
    for s in sides:
        for i in (s["ia"], s["ib"]):
            if i is not None and segs[i]["embedded"]:
                idx[qid_of(segs[i])] = i
    return [idx[q] for q in sorted(idx)]


def chunked(items, n):
    return [items[i:i + n] for i in range(0, len(items), n)]


def numbered(path: Path, i: int, width_total: int) -> Path:
    w = max(2, len(str(width_total)))
    return path.with_name(f"{path.stem}-{i:0{w}d}{path.suffix}")


# ---------------------------------------------------------------- queries

def build_queries(segs, indices) -> list[dict]:
    subjects = sorted({s["subject"] for s in segs if s["embedded"]})
    items = []
    for i in indices:
        s = segs[i]
        items.append({"qid": qid_of(s), "subject": s["subject"], "heading_path": list(s["heading_path"]),
                      "text": s["text"], "other_subjects": [x for x in subjects if x != s["subject"]]})
    items.sort(key=lambda d: d["qid"])
    return items


def cmd_queries(args):
    out, root = resolve(args)
    segs = S.load_segments(out)
    warnings: list[str] = []
    _, pairs = load_gold(args.gold)
    sides = pair_sides(pairs, segs, root, warnings)
    items = build_queries(segs, gold_query_indices(sides, segs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"질의 {len(items)}개 저장: {args.out}")
    if args.batch_size:
        groups = chunked(items, args.batch_size)
        for k, g in enumerate(groups, 1):
            p = numbered(args.out, k, len(groups))
            p.write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"묶음 {len(groups)}개 (묶음당 {args.batch_size}개) 저장: {numbered(args.out, 1, len(groups)).parent}")
    for w in warnings:
        print("  경고:", w)


# ---------------------------------------------------------------- 생성 글

def load_gen(folder: Path, warnings) -> dict[str, list[str]]:
    """qid → 임베딩할 글(summary 와 analogs 의 text). 비어 있는 글은 건너뛴다."""
    gen: dict[str, list[str]] = {}
    for f in sorted(Path(folder).glob("gen-*.json")):
        for item in json.loads(f.read_text(encoding="utf-8")):
            texts = [str(item.get("summary") or "").strip()] + [str(a.get("text") or "").strip() for a in item.get("analogs") or []]
            texts = [t for t in texts if t]
            if item.get("qid") in gen:
                warnings.append(f"생성 글의 qid 가 겹친다: {item['qid']} ({f.name})")
            gen[item["qid"]] = texts
    return gen


def gen_vectors(texts: list[str], embedder=None, log=print) -> np.ndarray:
    """생성 글 그대로(제목 경로 없이) 임베딩. 디스크 캐시를 쓰고 모델은 필요할 때만 적재한다."""
    cache = S.VectorDiskCache(S.cache_dir(), "bge-m3", S.BGE_MODEL, S.BGE_REVISION)
    emb = embedder or S.LazyEmbedder("bge-m3", cache)
    uniq = list(dict.fromkeys(texts))
    miss = [t for t in uniq if cache.get(t) is None]
    for k in range(0, len(miss), 16):
        grp = miss[k:k + 16]
        for t, v in zip(grp, emb.embed(grp)):
            cache.put(t, v)
        cache.flush()
    if miss:
        log(f"생성 글 임베딩: 캐시 {len(uniq) - len(miss)}개, 새로 계산 {len(miss)}개")
    return np.array([cache.get(t) for t in texts], dtype=np.float32)


def unit_rows(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


# ---------------------------------------------------------------- 순위

def rank_notes_first(segs, cand: list[tuple[int, float]]) -> list[int]:
    """cand(코사인 내림차순)에서 노트(path)마다 가장 높은 문단만 남긴다. 노트 점수 = 그 노트 문단들의 최대 코사인."""
    seen, out = set(), []
    for si, _ in cand:
        p = segs[si]["path"]
        if p not in seen:
            seen.add(p)
            out.append(si)
    return out


def rank_gen(segs, vecs, qi, gen_unit: np.ndarray, cand_ids: list[int]) -> list[int]:
    """후보 c 의 s_gen = 생성 글들과 c 의 코사인 최댓값. 내림차순, 동점은 문단 순서."""
    rows = S.embedded_rows(segs)
    row_of = {si: r for r, si in enumerate(rows)}
    unit = unit_rows(vecs)
    sims = unit[[row_of[c] for c in cand_ids]] @ gen_unit.T
    s_gen = sims.max(axis=1)
    order = sorted(range(len(cand_ids)), key=lambda k: (-float(s_gen[k]), cand_ids[k]))
    return [cand_ids[k] for k in order]


def rrf_fuse(orig: list[int], gen: list[int], k: int = RRF_K) -> list[int]:
    """점수 = 1/(k+rank_orig) + 1/(k+rank_gen), 내림차순, 동점은 rank_orig 가 앞선 쪽."""
    ro = {c: r for r, c in enumerate(orig, 1)}
    rg = {c: r for r, c in enumerate(gen, 1)}
    return sorted(orig, key=lambda c: (-(1 / (k + ro[c]) + 1 / (k + rg[c])), ro[c]))


class Ranker:
    """질의 문단(segs 인덱스)마다 방법별 후보 순서를 만들어 둔다."""

    def __init__(self, segs, vecs, gen_texts: dict[str, list[str]] | None = None, embed_fn=None):
        self.segs, self.vecs = segs, vecs
        self.gen_texts = gen_texts or {}
        self.embed_fn = embed_fn or gen_vectors
        self.gen_units: dict[str, np.ndarray] = {}
        self._cache: dict[int, dict] = {}

    def prepare(self, query_indices):
        want = [qid_of(self.segs[i]) for i in query_indices if self.gen_texts.get(qid_of(self.segs[i]))]
        texts = [t for q in dict.fromkeys(want) for t in self.gen_texts[q]]
        if texts:
            mat = unit_rows(np.asarray(self.embed_fn(texts), dtype=np.float32))
            pos = 0
            for q in dict.fromkeys(want):
                n = len(self.gen_texts[q])
                self.gen_units[q] = mat[pos:pos + n]
                pos += n

    def lists(self, qi: int) -> dict:
        if qi not in self._cache:
            cand = S.rank_candidates(self.segs, self.vecs, qi)
            m0 = [si for si, _ in cand]
            d = {"M0": m0, "R1": rank_notes_first(self.segs, cand), "has_gen": False}
            g = self.gen_units.get(qid_of(self.segs[qi]))
            if g is not None:
                gl = rank_gen(self.segs, self.vecs, qi, g, m0)
                d.update({"R2-gen": gl, "R2-fused": rrf_fuse(m0, gl), "has_gen": True})
            else:
                d.update({"R2-gen": m0, "R2-fused": m0})
            self._cache[qi] = d
        return self._cache[qi]


def rank_of(order: list[int], target: int):
    try:
        return order.index(target) + 1
    except ValueError:
        return None


# ---------------------------------------------------------------- 지표

def hit(ranks, k):
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else float("nan")


def summarize_method(rows, method: str) -> dict:
    ranks = [r["ranks"][method][d] for r in rows for d in DIRS]
    out = {"n_pairs": len(rows), "n_queries": len(ranks), "hit": {str(k): hit(ranks, k) for k in KS}}
    out["primary_hit_at_10"] = hit(ranks, TOP_K)
    out["pair_any"] = sum(1 for r in rows if any(r["ranks"][method][d] is not None and r["ranks"][method][d] <= TOP_K for d in DIRS)) / len(rows) if rows else float("nan")
    out["pair_both"] = sum(1 for r in rows if all(r["ranks"][method][d] is not None and r["ranks"][method][d] <= TOP_K for d in DIRS)) / len(rows) if rows else float("nan")
    med = statistics.median([x if x is not None else float("inf") for x in ranks]) if ranks else None
    out["median_rank"] = None if med is None or med == float("inf") else med
    has_family = any("same_family" in r["pair"] for r in rows)
    groups = {
        "lexical_overlap": lambda r: str(r["pair"].get("lexical_overlap", "unknown")),
        "confidence": lambda r: str(r["pair"].get("confidence", "unknown")),
    }
    if has_family:
        groups["same_family"] = lambda r: str(r["pair"].get("same_family", "unknown")).lower()
    out["by"] = {}
    for key, fn in groups.items():
        g = defaultdict(list)
        for r in rows:
            g[fn(r)].extend(r["ranks"][method][d] for d in DIRS)
        out["by"][key] = {k: {"queries": len(v), "hit_at_10": hit(v, TOP_K)} for k, v in sorted(g.items())}
    sel = [r for r in rows if str(r["pair"].get("lexical_overlap")) == "low" and (not has_family or r["pair"].get("same_family") is False)]
    label = "same_family=false & lexical_overlap=low" if has_family else "lexical_overlap=low"
    v = [r["ranks"][method][d] for r in sel for d in DIRS]
    out["hard_subset"] = {"label": label, "queries": len(v), "hit_at_10": hit(v, TOP_K)}
    return out


def fmt(x, nd=3):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def print_methods(res: dict, methods):
    w = 11
    print(f"\n{'':<42}" + "".join(f"{m:>{w}}" for m in methods))

    def line(label, fn):
        print(f"{label:<42}" + "".join(f"{fmt(fn(res[m])):>{w}}" for m in methods))

    for k in KS:
        line(f"hit@{k}", lambda s, k=k: s["hit"][str(k)])
    line("쌍: 한 방향이라도 10위 안", lambda s: s["pair_any"])
    line("쌍: 양방향 모두 10위 안", lambda s: s["pair_both"])
    line("순위 중앙값", lambda s: s["median_rank"])
    any_m = res[methods[0]]
    for key, groups in any_m["by"].items():
        for g in groups:
            line(f"hit@10 {key}={g} (질의 {groups[g]['queries']})", lambda s, key=key, g=g: s["by"][key][g]["hit_at_10"])
    line(f"hit@10 {any_m['hard_subset']['label']} (질의 {any_m['hard_subset']['queries']})", lambda s: s["hard_subset"]["hit_at_10"])


# ---------------------------------------------------------------- measure

def run_measure(pairs, segs, vecs, root, gen_texts, embed_fn, warnings, rerank_top=None):
    sides = pair_sides(pairs, segs, root, warnings)
    qidx = gold_query_indices(sides, segs)
    ranker = Ranker(segs, vecs, gen_texts, embed_fn)
    ranker.prepare(qidx)
    if gen_texts is not None:
        for i in qidx:
            if qid_of(segs[i]) not in ranker.gen_units:
                warnings.append(f"생성 글이 없는 질의: {qid_of(segs[i])} (기준 순위로 처리)")
    rows = []
    for sd in sides:
        row = {"id": sd["pair"].get("id", "?"), "idea": sd["pair"].get("idea", ""), "pair": sd["pair"], "status": sd["status"],
               "ranks": {m: {d: None for d in DIRS} for m in METHODS}}
        if sd["status"] == "ok":
            for d, q, t in (("a->b", sd["ia"], sd["ib"]), ("b->a", sd["ib"], sd["ia"])):
                lists = ranker.lists(q)
                for m in METHODS:
                    row["ranks"][m][d] = rank_of(lists[m], t)
        rows.append(row)
    methods = list(METHODS) if gen_texts else ["M0", "R1"]
    res = {"methods": {m: summarize_method(rows, m) for m in METHODS}, "shown": methods}
    if not gen_texts:
        for m in ("R2-gen", "R2-fused"):
            res["methods"].pop(m)
    res["pairs"] = [{"id": r["id"], "idea": r["idea"], "status": r["status"], "ranks": r["ranks"] if gen_texts else {m: r["ranks"][m] for m in ("M0", "R1")}} for r in rows]
    rerank = None
    if rerank_top:
        rerank = build_rerank(segs, ranker, qidx, rerank_top)
    return res, rerank


def build_rerank(segs, ranker, qidx, top) -> list[dict]:
    items = []
    for qi in qidx:
        order = ranker.lists(qi)["R2-fused"][:top]
        cands = [{"cid": qid_of(segs[c]), "subject": segs[c]["subject"], "heading_path": list(segs[c]["heading_path"]),
                  "text": segs[c]["text"][:CANDIDATE_TEXT_CHARS]} for c in order]
        cands.sort(key=lambda c: hashlib.sha256(c["cid"].encode("utf-8")).hexdigest())
        q = segs[qi]
        items.append({"qid": qid_of(q), "subject": q["subject"], "heading_path": list(q["heading_path"]), "text": q["text"], "candidates": cands})
    items.sort(key=lambda d: d["qid"])
    return items


def write_rerank(items, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    groups = chunked(items, QUERIES_PER_RERANK_FILE)
    for k, g in enumerate(groups, 1):
        w = max(2, len(str(len(groups))))
        (folder / f"rerank-{k:0{w}d}.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(groups)


def resolve(args):
    out = seg_mod.sample_out_dir(args.sample, args.tiers, S.OUT)
    root = seg_mod.load_sample(args.sample, args.tiers)[0] if args.sample else seg_mod.REFERENCES
    return out, root


def cmd_measure(args):
    out, root = resolve(args)
    segs = S.load_segments(out)
    warnings: list[str] = []
    gold, pairs = load_gold(args.gold)
    vecs = S.load_vectors("bge-m3", segs, out, root)
    gen = load_gen(args.gen, warnings) if args.gen else None
    res, rerank = run_measure(pairs, segs, vecs, root, gen, None, warnings, args.rerank_top if args.rerank_out else None)
    res.update({"gold_status": gold.get("status"), "gen": bool(gen), "warnings": warnings})
    print(f"\n정답 쌍 {len(pairs)}개, 방법별 지표 (질의 = 쌍 x 2방향)")
    print_methods(res["methods"], res["shown"])
    if warnings:
        print("\n경고")
        for w in warnings:
            print("  -", w)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n저장: {args.json_out}")
    if rerank is not None:
        n = write_rerank(rerank, args.rerank_out)
        print(f"R4 입력: 질의 {len(rerank)}개, 묶음 {n}개 -> {args.rerank_out}")


# ---------------------------------------------------------------- rerank-measure

def load_picked(folder: Path) -> dict[str, list[str]]:
    picked = {}
    for f in sorted(Path(folder).glob("picked-*.json")):
        for item in json.loads(f.read_text(encoding="utf-8")):
            picked[item["qid"]] = list(item.get("ranked") or [])
    return picked


def load_rerank_in(folder: Path) -> dict[str, set[str]]:
    out = {}
    for f in sorted(Path(folder).glob("rerank-*.json")):
        for item in json.loads(f.read_text(encoding="utf-8")):
            out[item["qid"]] = {c["cid"] for c in item["candidates"]}
    return out

def run_rerank_measure(pairs, segs, root, picked, warnings, allowed=None):
    sides = pair_sides(pairs, segs, root, warnings)
    rows = []
    for sd in sides:
        row = {"id": sd["pair"].get("id", "?"), "idea": sd["pair"].get("idea", ""), "pair": sd["pair"], "status": sd["status"],
               "ranks": {"R4": {d: None for d in DIRS}}}
        if sd["status"] == "ok":
            for d, q, t in (("a->b", sd["ia"], sd["ib"]), ("b->a", sd["ib"], sd["ia"])):
                qid = qid_of(segs[q])
                if qid not in picked:
                    warnings.append(f"고른 순서가 없는 질의: {qid}")
                    continue
                seen, ranked = set(), []
                for cid in picked[qid]:
                    ok = cid in allowed[qid] if allowed is not None and qid in allowed else None
                    if ok is None:
                        ok = any(qid_of(s) == cid and s["embedded"] and s["subject"] != segs[q]["subject"] for s in segs)
                    if not ok:
                        warnings.append(f"{qid}: 입력에 없던 cid {cid} 는 무시한다")
                    elif cid not in seen:
                        seen.add(cid)
                        ranked.append(cid)
                ranked = ranked[:10]
                tid = qid_of(segs[t])
                row["ranks"]["R4"][d] = ranked.index(tid) + 1 if tid in ranked else None
        rows.append(row)
    return {"methods": {"R4": summarize_method(rows, "R4")}, "shown": ["R4"],
            "pairs": [{"id": r["id"], "idea": r["idea"], "status": r["status"], "ranks": r["ranks"]} for r in rows]}


def cmd_rerank_measure(args):
    out, root = resolve(args)
    segs = S.load_segments(out)
    warnings: list[str] = []
    gold, pairs = load_gold(args.gold)
    allowed = load_rerank_in(args.rerank_in) if args.rerank_in else None
    res = run_rerank_measure(pairs, segs, root, load_picked(args.picked), warnings, allowed)
    res.update({"gold_status": gold.get("status"), "warnings": warnings})
    print(f"\n정답 쌍 {len(pairs)}개, R4 지표")
    print_methods(res["methods"], res["shown"])
    if warnings:
        print("\n경고")
        for w in warnings:
            print("  -", w)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n저장: {args.json_out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queries")
    q.add_argument("gold", type=Path)
    seg_mod.add_sample_args(q)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--batch-size", type=int, default=None)
    m = sub.add_parser("measure")
    m.add_argument("gold", type=Path)
    seg_mod.add_sample_args(m)
    m.add_argument("--gen", type=Path, default=None)
    m.add_argument("--json", type=Path, dest="json_out")
    m.add_argument("--rerank-out", type=Path, default=None)
    m.add_argument("--rerank-top", type=int, default=50)
    r = sub.add_parser("rerank-measure")
    r.add_argument("gold", type=Path)
    seg_mod.add_sample_args(r)
    r.add_argument("--picked", type=Path, required=True)
    r.add_argument("--rerank-in", type=Path, default=None, help="rerank-XX.json 폴더. 주면 거기 없던 cid 를 무시한다")
    r.add_argument("--json", type=Path, dest="json_out")
    args = ap.parse_args(argv)
    {"queries": cmd_queries, "measure": cmd_measure, "rerank-measure": cmd_rerank_measure}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
