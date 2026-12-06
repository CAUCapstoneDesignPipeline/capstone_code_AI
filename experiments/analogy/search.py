"""문단 임베딩을 만들어 디스크에 캐시하고, 다른 과목의 가까운 문단을 찾는다.

  python -m experiments.analogy.search build --embedder bge-m3     # segments.json, vectors-bge-m3.npy
  python -m experiments.analogy.search query --path <상대경로> --line <줄> [--top-k 10]

두 명령 모두 --sample <표본.json> [--tiers core,knowledge_only] 를 받는다. 결과물은 out/<표본 이름>-<tiers 를 +로 이은 것>/ 에 쌓인다.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from app.services.embeddings import EmbeddingError, HashEmbedder, SentenceTransformerEmbedder
from experiments.analogy import segment as seg_mod

OUT = Path(__file__).resolve().parent / "out"
BGE_MODEL, BGE_REVISION = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"   # 운영 프로필 embeddings-bge-m3-1
MIN_RESPLIT_CHARS = 150       # 이보다 작아지면 더 나누지 않는다
CACHE_ENV = "ANALOGY_CACHE_DIR"                 # 시험·대조용으로 캐시 위치를 바꾼다
FLUSH_EVERY = 320             # 새로 계산한 벡터가 이만큼 쌓일 때마다 디스크에 쓴다


def make_embedder(name: str):
    if name == "hash":
        return HashEmbedder(max_chars=10**7)            # 어휘 겹침 기준선. 길이 한도는 두지 않는다
    return SentenceTransformerEmbedder(BGE_MODEL, BGE_REVISION)


def cache_dir() -> Path:
    return Path(os.environ[CACHE_ENV]) if os.environ.get(CACHE_ENV) else OUT / "cache"


class VectorDiskCache:
    """임베딩 글의 SHA-256 → 벡터. 임베더 이름·모델·revision 마다 파일(.npz) 하나. 저장하는 값은 최종 npy 에 들어가는 float32 그대로.
    파일 하나에 키·벡터·정보를 함께 담아 임시 파일에 쓴 뒤 바꿔치기하므로 중간에 죽어도 깨지지 않는다."""

    def __init__(self, directory: Path, name: str, model: str, revision: str):
        self.identity = json.dumps([name, model, revision], ensure_ascii=False)
        tag = hashlib.sha256(self.identity.encode()).hexdigest()[:12]
        self.path = Path(directory) / f"{name}-{tag}.npz"
        self.index: dict[str, int] = {}
        self.vecs: list[np.ndarray] = []
        self.info: dict = {}
        self._dirty = 0
        if self.path.exists():
            try:
                with np.load(self.path, allow_pickle=False) as z:
                    if str(z["identity"]) == self.identity:
                        mat = z["vecs"]
                        self.index = {k: i for i, k in enumerate(z["keys"].tolist())}
                        self.vecs = [mat[i] for i in range(len(mat))]
                        self.info = json.loads(str(z["info"]))
            except Exception:                               # 깨진 캐시는 없는 것으로 친다
                self.index, self.vecs, self.info = {}, [], {}

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str):
        i = self.index.get(self.key(text))
        return None if i is None else self.vecs[i]

    def put(self, text: str, vec) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32)
        k = self.key(text)
        if k not in self.index:
            self.index[k] = len(self.vecs)
            self.vecs.append(v)
            self._dirty += 1
        return v

    def note(self, **info):
        if any(self.info.get(k) != v for k, v in info.items()):
            self.info.update(info)
            self._dirty += 1

    def flush(self, force: bool = False):
        if not self._dirty and not force:
            return
        if not self.vecs:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, identity=np.array(self.identity), keys=np.array(list(self.index), dtype=str),
                         vecs=np.stack(self.vecs), info=np.array(json.dumps(self.info)))
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        self._dirty = 0


class LazyEmbedder:
    """처음 계산이 필요할 때에야 모델을 적재한다. 모델 이름·revision·차원은 적재 전에는 캐시에 적어 둔 값을 쓴다."""

    def __init__(self, name: str, cache: VectorDiskCache | None = None, factory=None):
        self.name, self._cache, self._factory, self._emb = name, cache, factory or (lambda: make_embedder(name)), None

    @property
    def loaded(self):
        return self._emb is not None

    def _real(self):
        if self._emb is None:
            self._emb = self._factory()
            if self._cache is not None:
                self._cache.note(revision=self._emb.revision, dims=self._emb.dims)
        return self._emb

    def embed(self, texts):
        return self._real().embed(texts)

    def _attr(self, key, default):
        if self._emb is not None:
            return getattr(self._emb, key)
        return (self._cache.info.get(key) if self._cache is not None else None) or default

    model = property(lambda self: BGE_MODEL)
    revision = property(lambda self: self._attr("revision", BGE_REVISION))
    dims = property(lambda self: self._attr("dims", None) or self._real().dims)


def digest(segs: list[dict]) -> str:
    h = hashlib.sha1()
    for s in segs:
        h.update(f"{s['id']}|{s['path']}|{s['start_line']}|{s['end_line']}|{int(s['embedded'])}\n".encode())
    return h.hexdigest()


def save_segments(segs: list[dict], out: Path = OUT, extra: dict | None = None):
    out.mkdir(parents=True, exist_ok=True)
    meta = {"min_chars": seg_mod.MIN_CHARS, "max_chars": seg_mod.MAX_CHARS, "digest": digest(segs), **(extra or {})}
    (out / "segments.json").write_text(json.dumps({"meta": meta, "segments": segs}, ensure_ascii=False, indent=1), encoding="utf-8")


def load_segments(out: Path = OUT) -> list[dict]:
    p = out / "segments.json"
    if not p.exists():
        raise SystemExit(f"{p} 가 없다. 먼저 `python -m experiments.analogy.search build` 를 실행한다.")
    return json.loads(p.read_text(encoding="utf-8"))["segments"]


def embedded_rows(segs: list[dict]) -> list[int]:
    return [i for i, s in enumerate(segs) if s["embedded"]]


def embed_segments(embedder, segs: list[dict], root: Path, batch: int = 16, log=print, cache: VectorDiskCache | None = None):
    """임베딩 대상 문단을 임베딩한다. 토큰 한도(too_large)를 넘는 문단은 더 잘게 나눠 다시 시도한다.
    cache 가 있으면 같은 임베딩 글의 벡터는 디스크에서 가져오고, 새로 계산한 것은 묶음마다 디스크에 쓴다.
    나뉜 결과가 반영된 (segs, 행렬)을 돌려준다."""
    out_segs, vecs, queue = [], [], [s for s in segs if s["embedded"]]
    excluded = [s for s in segs if not s["embedded"]]
    queue.reverse()
    done, total, t0, resplit_n = 0, len(queue), time.time(), 0
    hits = fresh = 0
    since_flush = 0

    def compute(group_texts):
        vs = embedder.embed(group_texts)
        return [cache.put(t, v) if cache is not None else v for t, v in zip(group_texts, vs)]

    while queue:
        group = [queue.pop() for _ in range(min(batch, len(queue)))]
        texts = [seg_mod.embed_text(s) for s in group]
        vs = [cache.get(t) if cache is not None else None for t in texts]
        miss = [i for i, v in enumerate(vs) if v is None]
        hits += len(group) - len(miss)
        if miss:
            try:
                got = compute([texts[i] for i in miss])
            except EmbeddingError as e:
                if e.kind != "too_large":
                    raise
                got = []
                for i in miss:                                # 문제의 문단을 찾기 위해 하나씩
                    s = group[i]
                    try:
                        got.append(compute([texts[i]])[0])
                    except EmbeddingError as e2:
                        if e2.kind != "too_large":
                            raise
                        limit = max(MIN_RESPLIT_CHARS, len(s["text"]) // 2)
                        parts = seg_mod.resplit(s, root, limit)
                        if len(parts) < 2:
                            raise SystemExit(f"더 나눌 수 없는 문단이 토큰 한도를 넘는다: {s['path']}:{s['start_line']}")
                        resplit_n += 1
                        queue.extend(reversed(parts))         # 앞 조각이 먼저 나오게
                        total += len(parts) - 1
                        got.append(None)
            for i, v in zip(miss, got):
                vs[i] = v
            fresh += sum(v is not None for v in got)
            since_flush += len(miss)
            if cache is not None and since_flush >= FLUSH_EVERY:
                cache.flush()
                since_flush = 0
        for s, v in zip(group, vs):
            if v is not None:
                out_segs.append(s)
                vecs.append(v)
        done += len(group)
        if (done // batch) % 10 == 0:
            log(f"  {len(out_segs)}/{total} 문단 ({time.time() - t0:.0f}초)")
    if cache is not None:
        cache.flush()
    if resplit_n:
        log(f"토큰 한도로 다시 나눈 문단 {resplit_n}개")
    if cache is not None:
        log(f"캐시 {hits}개, 새로 계산 {fresh}개")
    pos = {s["id"]: i for i, s in enumerate(segs)}
    key = lambda s: (pos[s["id"].split(".")[0]], s["start_line"])     # 원래 순서를 지키고, 나뉜 조각은 그 자리에서 줄 순서로
    allsegs = sorted(out_segs + excluded, key=key)
    order = {id(s): i for i, s in enumerate(allsegs)}
    pairs = sorted(zip(out_segs, vecs), key=lambda t: order[id(t[0])])
    return allsegs, np.array([v for _, v in pairs], dtype=np.float32)


def vec_paths(name: str, out: Path = OUT):
    return out / f"vectors-{name}.npy", out / f"vectors-{name}.json"


def load_vectors(name: str, segs: list[dict], out: Path = OUT, root: Path = seg_mod.REFERENCES, log=print) -> np.ndarray:
    """행 i = 임베딩 대상 문단 중 i번째(segments.json 순서)의 벡터. 문단 목록이 바뀌었으면 hash 는 다시 계산하고 bge-m3 는 오류."""
    npy, meta = vec_paths(name, out)
    d = digest(segs)
    if npy.exists() and meta.exists() and json.loads(meta.read_text())["digest"] == d:
        return np.load(npy)
    if name != "hash":
        raise SystemExit(f"{npy.name} 이 없거나 segments.json 과 맞지 않는다. `search build --embedder {name}` 를 실행한다.")
    log("hash 벡터를 (다시) 계산한다")
    emb = make_embedder("hash")
    v = np.array(emb.embed([seg_mod.embed_text(segs[i]) for i in embedded_rows(segs)]), dtype=np.float32)
    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, v)
    meta.write_text(json.dumps({"digest": d, "embedder": name, "model": emb.model, "revision": emb.revision, "dims": emb.dims}))
    return v


def rank_candidates(segs: list[dict], vecs: np.ndarray, qi: int) -> list[tuple[int, float]]:
    """질의 문단(segs 의 인덱스)과 과목이 다른 임베딩 대상 문단을 코사인 유사도 내림차순으로. [(segs 인덱스, 유사도)]"""
    rows = embedded_rows(segs)
    row_of = {si: r for r, si in enumerate(rows)}
    if qi not in row_of:
        raise ValueError("질의 문단이 임베딩 대상이 아니다")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit = vecs / np.where(norms == 0, 1, norms)
    sims = unit @ unit[row_of[qi]]
    subj = segs[qi]["subject"]
    cand = [(si, float(sims[r])) for r, si in enumerate(rows) if segs[si]["subject"] != subj]
    cand.sort(key=lambda t: (-t[1], t[0]))              # 동점은 순서로 결정해 결과가 흔들리지 않게
    return cand


def build(name: str, resegment: bool, out: Path = OUT, root: Path = seg_mod.REFERENCES, files=None, extra: dict | None = None, cache_root: Path | None = None):
    out.mkdir(parents=True, exist_ok=True)
    if resegment or not (out / "segments.json").exists():
        segs = seg_mod.build_all(root, files=files)
        save_segments(segs, out, extra)
    else:
        segs = load_segments(out)
    print(seg_mod.report(segs))
    npy, meta = vec_paths(name, out)
    if npy.exists() and meta.exists() and json.loads(meta.read_text())["digest"] == digest(segs):
        print(f"{npy.name} 캐시가 최신이다. 건너뜀")
        return
    if name == "hash":
        emb, cache = make_embedder(name), None
    else:
        cache = VectorDiskCache(cache_dir() if cache_root is None else cache_root, name, BGE_MODEL, BGE_REVISION)
        emb = LazyEmbedder(name, cache)
    new_segs, vecs = embed_segments(emb, segs, root, cache=cache)
    print(f"임베딩: {emb.model} @ {emb.revision}, dims={emb.dims}")
    if digest(new_segs) != digest(segs):
        save_segments(new_segs, out, extra)
        print("문단 목록이 바뀌어 segments.json 을 다시 썼다 (다른 임베더의 벡터는 무효)")
    np.save(npy, vecs)
    meta.write_text(json.dumps({"digest": digest(new_segs), "embedder": name, "model": emb.model, "revision": emb.revision, "dims": emb.dims}))
    print(f"저장: {npy} {vecs.shape}")


def query(args, out: Path = OUT):
    segs = load_segments(out)
    vecs = load_vectors(args.embedder, segs, out)
    rel = seg_mod.nfc(args.path)
    qi = next((i for i, s in enumerate(segs) if s["path"] == rel and s["start_line"] <= args.line <= s["end_line"]), None)
    if qi is None:
        raise SystemExit("그 줄을 포함하는 문단이 없다")
    q = segs[qi]
    print(f"질의 [{q['subject']}] {' > '.join(q['heading_path'])} ({q['path']}:{q['start_line']}-{q['end_line']})")
    for rank, (si, sim) in enumerate(rank_candidates(segs, vecs, qi)[:args.top_k], 1):
        s = segs[si]
        print(f"{rank:>3}. {sim:.3f} [{s['subject']}] {' > '.join(s['heading_path'])} ({s['path']}:{s['start_line']}-{s['end_line']})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--embedder", choices=["bge-m3", "hash"], default="bge-m3")
    seg_mod.add_sample_args(b)
    b.add_argument("--resegment", action="store_true", help="segments.json 을 처음부터 다시 만든다")
    q = sub.add_parser("query")
    q.add_argument("--embedder", choices=["bge-m3", "hash"], default="bge-m3")
    seg_mod.add_sample_args(q)
    q.add_argument("--path", required=True)
    q.add_argument("--line", type=int, required=True)
    q.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args(argv)
    out = seg_mod.sample_out_dir(args.sample, args.tiers, OUT)
    if args.cmd == "build":
        if args.sample:
            root, files = seg_mod.load_sample(args.sample, args.tiers)
            build(args.embedder, args.resegment, out, root, files, {"sample": str(args.sample), "tiers": list(args.tiers)})
        else:
            build(args.embedder, args.resegment)
    else:
        query(args, out)


if __name__ == "__main__":
    sys.exit(main())
