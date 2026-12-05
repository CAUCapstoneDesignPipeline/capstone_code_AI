import hashlib
import json

import numpy as np

from experiments.analogy import measure as M
from experiments.analogy import redesign as R
from experiments.analogy import search as S


def seg(i, subject, path, text="본문 " * 40, line=None, embedded=True, heading=("제목",)):
    line = line or i * 10 + 1
    return {"id": f"s{i:05d}", "subject": subject, "path": path, "heading_path": list(heading), "start_line": line,
            "end_line": line + 5, "text": text, "chars": 100, "part": 0, "parts": 1, "embedded": embedded,
            "excluded_reason": None if embedded else "short"}


def world():
    # 질의 s0(A, 노트 a.md); 후보: s1,s2(B, b.md), s3(B, c.md), s4(C, d.md), s5(제외됨)
    segs = [seg(0, "A", "a.md"), seg(1, "B", "b.md"), seg(2, "B", "b.md"), seg(3, "B", "c.md"),
            seg(4, "C", "d.md"), seg(5, "C", "d.md", embedded=False), seg(6, "A", "a2.md")]
    rows = S.embedded_rows(segs)
    v = {0: [1, 0, 0], 1: [0.8, 0.6, 0], 2: [0.9, 0.1, 0.3], 3: [0.5, 0.5, 0.5], 4: [0.1, 0.9, 0], 6: [0, 0, 1]}
    vecs = np.array([v[i] for i in rows], dtype=np.float32)
    return segs, vecs


def test_m0_matches_measure_ranks(tmp_path):
    segs, vecs = world()
    cand = S.rank_candidates(segs, vecs, 0)
    lists = R.Ranker(segs, vecs).lists(0)
    assert lists["M0"] == [si for si, _ in cand]
    assert 6 not in lists["M0"] and 5 not in lists["M0"]
    # measure.evaluate 와 같은 순위
    pairs = [{"id": "p", "a": {"path": "a.md", "line": 3, "subject": "A"}, "b": {"path": "d.md", "line": 41, "subject": "C"}}]
    rows = M.evaluate(pairs, segs, vecs, tmp_path, 10, [])
    mine = R.pair_sides(pairs, segs, tmp_path, [])
    r = R.Ranker(segs, vecs)
    assert rows[0]["ranks"]["a->b"] == R.rank_of(r.lists(mine[0]["ia"])["M0"], mine[0]["ib"])
    assert rows[0]["ranks"]["b->a"] == R.rank_of(r.lists(mine[0]["ib"])["M0"], mine[0]["ia"])


def test_r1_keeps_best_segment_per_note():
    segs, vecs = world()
    lists = R.Ranker(segs, vecs).lists(0)
    r1 = lists["R1"]
    assert len(r1) == 3                                       # b.md, c.md, d.md
    best_b = min((1, 2), key=lists["M0"].index)
    assert best_b in r1
    worse = ({1, 2} - {best_b}).pop()
    assert R.rank_of(r1, worse) is None                       # 노트 최고 문단이 아니면 실패


def test_rrf_tie_prefers_orig_rank():
    # a 는 orig 1 / gen 2, b 는 orig 2 / gen 1 → 점수 같음, orig 앞선 a 가 먼저
    assert R.rrf_fuse([10, 20], [20, 10]) == [10, 20]
    # 한쪽에서 크게 앞서면 뒤집힌다
    assert R.rrf_fuse([1, 2, 3], [2, 3, 1])[0] == 2


def test_gen_ranking_and_fused():
    segs, vecs = world()
    gen = {"s00000": ["요약", "유사 개념"]}
    # 생성 글 벡터: 둘 다 C 과목 문단(s4) 방향
    emb = lambda texts: np.array([[0.1, 0.9, 0.0]] * len(texts), dtype=np.float32)
    r = R.Ranker(segs, vecs, gen, emb)
    r.prepare([0])
    l = r.lists(0)
    assert l["R2-gen"][0] == 4 and l["has_gen"]
    assert R.rank_of(l["R2-fused"], 4) <= R.rank_of(l["M0"], 4)
    # 생성 글이 없는 질의는 기준 순위
    r2 = R.Ranker(segs, vecs, {}, emb)
    r2.prepare([0])
    assert r2.lists(0)["R2-fused"] == r2.lists(0)["M0"]


def test_queries_no_pair_info_sorted_deduped(tmp_path):
    segs, _ = world()
    pairs = [{"id": "p1", "idea": "비밀", "mapping": "x", "a": {"path": "d.md", "line": 41, "subject": "C"}, "b": {"path": "a.md", "line": 3, "subject": "A"}},
             {"id": "p2", "idea": "또", "a": {"path": "a.md", "line": 3, "subject": "A"}, "b": {"path": "b.md", "line": 13, "subject": "B"}}]
    sides = R.pair_sides(pairs, segs, tmp_path, [])
    items = R.build_queries(segs, R.gold_query_indices(sides, segs))
    assert [i["qid"] for i in items] == ["s00000", "s00001", "s00004"]
    assert items[0]["other_subjects"] == ["B", "C"]
    blob = json.dumps(items, ensure_ascii=False)
    assert "비밀" not in blob and "idea" not in blob and "mapping" not in blob and "p1" not in blob
    assert set(items[0]) == {"qid", "subject", "heading_path", "text", "other_subjects"}


def test_rerank_input_has_no_scores_and_order_is_rank_independent():
    segs = [seg(0, "A", "a.md")] + [seg(i, "B", f"n{i}.md", text="x" * 900) for i in range(1, 9)]
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(9, 8)).astype(np.float32)
    r = R.Ranker(segs, vecs)
    items = R.build_rerank(segs, r, [0], 6)
    cands = items[0]["candidates"]
    assert len(cands) == 6 and all(len(c["text"]) == 700 for c in cands)
    assert all(set(c) == {"cid", "subject", "heading_path", "text"} for c in cands)
    assert [c["cid"] for c in cands] == sorted((c["cid"] for c in cands), key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    assert set(items[0]) == {"qid", "subject", "heading_path", "text", "candidates"}


def test_rerank_measure_ranks(tmp_path):
    segs, _ = world()
    pairs = [{"id": "p", "a": {"path": "a.md", "line": 3, "subject": "A"}, "b": {"path": "d.md", "line": 41, "subject": "C"}}]
    w: list[str] = []
    picked = {"s00000": ["s00001", "ghost", "s00004"], "s00004": ["s00009", "s00002"]}
    res = R.run_rerank_measure(pairs, segs, tmp_path, picked, w)
    r4 = res["pairs"][0]["ranks"]["R4"]
    assert r4 == {"a->b": 2, "b->a": None}                    # ghost 는 무시되어 s00004 가 2번째
    assert any("ghost" in x for x in w)
    s = res["methods"]["R4"]
    assert s["hit"]["1"] == 0 and s["hit"]["3"] == 0.5 and s["pair_any"] == 1.0 and s["pair_both"] == 0.0


def test_measure_summary_breakdown_and_failures(tmp_path):
    segs, vecs = world()
    pairs = [{"id": "p", "lexical_overlap": "low", "same_family": False, "confidence": "high",
              "a": {"path": "a.md", "line": 3, "subject": "A"}, "b": {"path": "d.md", "line": 41, "subject": "C"}},
             {"id": "q", "lexical_overlap": "high", "same_family": True, "confidence": "low",
              "a": {"path": "a.md", "line": 3, "subject": "A"}, "b": {"path": "d.md", "line": 51, "subject": "C"}}]   # 후자는 제외 문단
    res, _ = R.run_measure(pairs, segs, vecs, tmp_path, None, None, [])
    m0 = res["methods"]["M0"]
    assert m0["by"]["lexical_overlap"]["high"]["hit_at_10"] == 0.0
    assert m0["hard_subset"]["queries"] == 2
    assert m0["hit"]["10"] == 0.5 and res["methods"]["R1"]["pair_any"] == 0.5
    assert set(m0["by"]) == {"lexical_overlap", "confidence", "same_family"}
