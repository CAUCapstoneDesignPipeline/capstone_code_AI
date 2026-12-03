import numpy as np
import pytest

from app.services.embeddings import EmbeddingError, SentenceTransformerEmbedder, VectorCache


class FakeST:
    """글자 수로 만든 벡터. encode 에 들어온 문자열을 센다."""

    def __init__(self):
        self.encoded = []

    def tokenizer(self, text):
        return {"input_ids": list(text)}

    def encode(self, inputs, **kw):
        self.encoded.append(list(inputs))
        return np.array([[len(t), 1.0, 2.0] for t in inputs], dtype=np.float32)


def embedder(capacity=8192, max_tokens=50):
    e = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    e.prefix, e._st, e.max_tokens, e.dims, e.cache = "q: ", FakeST(), max_tokens, 3, VectorCache(capacity)
    return e


def test_repeated_texts_are_not_encoded_again_and_vectors_are_identical():
    e = embedder()
    first = e.embed(["힙", "큐", "힙"])
    assert e._st.encoded == [["q: 큐", "q: 힙"]]                     # 같은 요청 안의 중복도 한 번만 계산
    assert first[0] == first[2]
    again = e.embed(["큐", "스택", "힙"])
    assert e._st.encoded[1:] == [["q: 스택"]]                         # 캐시에 없는 것만 계산
    assert again[0] == first[1] and again[2] == first[0]              # 캐시 여부와 관계없이 같은 값
    assert all(isinstance(x, float) for v in again for x in v)


def test_cache_is_bounded_and_too_large_input_still_reports_its_index():
    e = embedder(capacity=2)
    e.embed(["a", "b", "c"])
    assert len(e.cache._items) == 2 and e.cache.get("a") is None
    with pytest.raises(EmbeddingError) as err:
        e.embed(["a", "x" * 100])
    assert err.value.kind == "too_large" and err.value.index == 1
