"""비슷한 개념 검색 실험: 임베딩 글 해시 → 벡터 디스크 캐시. 모델 없이 가짜 임베더로 확인한다."""

import hashlib
from pathlib import Path

import numpy as np

from experiments.analogy import search as S
from experiments.analogy import segment as seg_mod


class FakeEmbedder:
    dims = 8
    model = "fake/model"

    def __init__(self, revision="r1"):
        self.revision, self.calls = revision, []

    def embed(self, texts):
        self.calls.extend(texts)
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            v = np.array([b + 1 for b in h[:8]], dtype=np.float64)
            out.append([round(float(x), 6) for x in v / np.linalg.norm(v)])
        return out


def mk(i):
    text = f"문단 {i} 의 내용이다 " * 5
    return {"id": f"s{i}", "path": "a.md", "start_line": i, "end_line": i, "subject": "과목", "heading_path": [f"h{i}"],
            "text": text, "embedded": True}


def run(emb, segs, tmp, name="fake", revision="r1"):
    cache = S.VectorDiskCache(tmp, name, "fake/model", revision)
    return S.embed_segments(emb, segs, Path("."), batch=4, log=lambda *_: None, cache=cache)[1]


def test_second_run_does_not_call_embedder(tmp_path):
    segs = [mk(i) for i in range(10)]
    e1, e2 = FakeEmbedder(), FakeEmbedder()
    run(e1, segs, tmp_path)
    run(e2, segs, tmp_path)
    assert len(e1.calls) == 10 and e2.calls == []


def test_vectors_same_with_or_without_cache(tmp_path):
    segs = [mk(i) for i in range(10)]
    plain = S.embed_segments(FakeEmbedder(), segs, Path("."), batch=4, log=lambda *_: None)[1]
    first = run(FakeEmbedder(), segs, tmp_path)
    again = run(FakeEmbedder(), segs, tmp_path)
    assert plain.dtype == first.dtype == again.dtype == np.float32
    assert np.array_equal(plain, first) and np.array_equal(plain, again)


def test_subset_then_full_only_computes_new_texts(tmp_path):
    segs = [mk(i) for i in range(12)]
    e1, e2 = FakeEmbedder(), FakeEmbedder()
    run(e1, segs[:7], tmp_path)
    full = run(e2, segs, tmp_path)
    assert len(e2.calls) == 5 and set(e2.calls).isdisjoint(e1.calls)
    assert np.array_equal(full, S.embed_segments(FakeEmbedder(), segs, Path("."), log=lambda *_: None)[1])


def test_different_embedder_or_revision_does_not_share(tmp_path):
    segs = [mk(i) for i in range(5)]
    run(FakeEmbedder(), segs, tmp_path)
    for kw in ({"revision": "r2"}, {"name": "other"}):
        e = FakeEmbedder()
        run(e, segs, tmp_path, **kw)
        assert len(e.calls) == 5


def test_lazy_embedder_not_loaded_when_all_cached(tmp_path):
    segs = [mk(i) for i in range(6)]
    cache = S.VectorDiskCache(tmp_path, "bge-m3", S.BGE_MODEL, S.BGE_REVISION)
    loads = []

    def factory():
        loads.append(1)
        return FakeEmbedder("real-rev")

    S.embed_segments(S.LazyEmbedder("bge-m3", cache, factory), segs, Path("."), log=lambda *_: None, cache=cache)
    cache2 = S.VectorDiskCache(tmp_path, "bge-m3", S.BGE_MODEL, S.BGE_REVISION)
    lazy = S.LazyEmbedder("bge-m3", cache2, factory)
    S.embed_segments(lazy, segs, Path("."), log=lambda *_: None, cache=cache2)
    assert loads == [1] and not lazy.loaded and lazy.revision == "real-rev" and lazy.dims == 8


def test_flush_midway_survives_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "FLUSH_EVERY", 4)
    segs = [mk(i) for i in range(12)]

    class Dying(FakeEmbedder):
        def embed(self, texts):
            if len(self.calls) >= 8:
                raise RuntimeError("죽음")
            return super().embed(texts)

    try:
        run(Dying(), segs, tmp_path)
    except RuntimeError:
        pass
    e = FakeEmbedder()
    run(e, segs, tmp_path)
    assert 0 < len(e.calls) < 12 and not list(tmp_path.glob("*.tmp"))
