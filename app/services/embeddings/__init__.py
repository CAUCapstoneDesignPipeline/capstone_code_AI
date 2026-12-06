"""개념 검색용 임베딩 (계약 createEmbeddings). 저장·cosine·threshold 는 BE 책임이고, 여기서는 벡터만 만든다.

백엔드
  HashEmbedder                 글자 n-gram 해싱. 모델 파일이 필요 없는 개발·테스트용. 다른 언어 표기는 잇지 못한다
  SentenceTransformerEmbedder  고정 revision 의 다국어 문장 임베딩 모델 (예: intfloat/multilingual-e5-small)

결정성: 같은 모델 revision·입력이면 같은 벡터. 소수 여섯째 자리로 반올림해 플랫폼별 미세 오차를 줄인다.
"""

import hashlib
import math
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

ROUND = 6
CACHE_ITEMS = 8192          # 1024차원 float64 벡터 기준 약 64MB


class VectorCache:
    """입력 문자열 → 벡터 LRU. 분석마다 같은 개념 이름(바뀌지 않은 노트의 개념)을 다시 보내므로 모델 계산을 건너뛴다.
    모델·revision 이 프로세스 안에서 고정이라 key 는 문자열뿐이다. 벡터는 float64 로 두어 캐시 여부와 관계없이 같은 값을 돌려준다."""

    def __init__(self, capacity: int = CACHE_ITEMS):
        self.capacity, self._items, self._lock = capacity, OrderedDict(), threading.Lock()

    def get(self, text: str):
        with self._lock:
            vec = self._items.get(text)
            if vec is not None:
                self._items.move_to_end(text)
            return vec

    def put(self, text: str, vec):
        with self._lock:
            self._items[text] = vec
            self._items.move_to_end(text)
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)


class EmbeddingError(Exception):
    """kind: too_large | invalid_output"""

    def __init__(self, kind: str, index: int | None = None):
        self.kind, self.index = kind, index
        super().__init__(kind)


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0 or not math.isfinite(norm):
        raise EmbeddingError("invalid_output")
    return [round(v / norm, ROUND) for v in vec]


@dataclass
class HashEmbedder:
    dims: int = 256
    provider: str = "local"
    model: str = "char-ngram-hash"
    max_chars: int = 2000
    preprocessing_version: str = "nfc-lower-ngram1-3-v1"

    @property
    def revision(self) -> str:
        return f"hash-sha256-d{self.dims}-v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for i, t in enumerate(texts):
            if len(t) > self.max_chars:
                raise EmbeddingError("too_large", i)
            s = unicodedata.normalize("NFC", t).lower()
            vec = [0.0] * self.dims
            for n in (1, 2, 3):
                for k in range(len(s) - n + 1):
                    h = hashlib.sha256(s[k:k + n].encode()).digest()   # Python hash() 는 실행마다 달라 쓰지 않는다
                    idx = int.from_bytes(h[:4], "big") % self.dims
                    vec[idx] += 1.0 if h[4] & 1 else -1.0
            if not any(vec):
                vec[0] = 1.0
            out.append(_normalize(vec))
        return out


class SentenceTransformerEmbedder:
    """sentence-transformers 백엔드. `uv sync --extra embeddings` 로 설치하고, 처음 쓸 때 모델 파일을 내려받는다."""

    provider = "local"

    def __init__(self, model: str, revision: str, prefix: str = "", device: str = "cpu"):
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        # 실행에 필요한 파일만 받는다 (ONNX 사본·다른 형식의 같은 가중치는 받지 않는다). safetensors 가 없을 때만 .bin
        base = ["*.json", "*.txt", "*.model", "1_Pooling/*"]
        path = snapshot_download(model, revision=revision, allow_patterns=[*base, "model.safetensors"])
        if not (Path(path) / "model.safetensors").exists():
            path = snapshot_download(model, revision=revision, allow_patterns=[*base, "pytorch_model.bin"])
        self.model = model
        self.revision = path.rstrip("/").rsplit("/", 1)[-1]     # 실제로 받은 commit hash
        self.prefix = prefix
        self._st = SentenceTransformer(path, device=device)
        self.dims = int(self._st.get_sentence_embedding_dimension())
        self.max_tokens = int(self._st.max_seq_length)
        self.preprocessing_version = f"prefix:{prefix.strip() or 'none'}-normalized-v1"
        self.cache = VectorCache()
        self.last_tokens: int | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np
        # 이번 호출에서 토큰을 센 글(캐시에 없던 글)의 토큰 합. 한도 검사에서 이미 센 값을 모은 것이라 토크나이저를 더 돌리지 않는다.
        # 호출자가 embed_lock 안에서 읽는다 (호출이 한 번에 하나라 섞이지 않는다).
        self.last_tokens = 0
        found = [self.cache.get(t) for t in texts]
        todo = sorted({t for t, v in zip(texts, found) if v is None})
        if todo:
            inputs = [self.prefix + t for t in todo]
            for t, inp in zip(todo, inputs):
                # 토큰 한도를 넘으면 모델이 몰래 잘라 의미가 바뀐다. 잘라서 성공하지 않고 413 으로 거절한다.
                n_tokens = len(self._st.tokenizer(inp)["input_ids"])
                self.last_tokens += n_tokens
                if n_tokens > self.max_tokens:
                    raise EmbeddingError("too_large", texts.index(t))
            vectors = self._st.encode(inputs, normalize_embeddings=False, convert_to_numpy=True, batch_size=32)
            new = {t: np.array(_normalize([float(v) for v in vec]), dtype=np.float64) for t, vec in zip(todo, vectors)}
            for t, vec in new.items():
                self.cache.put(t, vec)
            found = [v if v is not None else new[t] for t, v in zip(texts, found)]
        return [v.tolist() for v in found]
