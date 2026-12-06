import asyncio
import copy
import hashlib
import json
import math
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.embeddings import HashEmbedder

TOKEN = "test-service-token"
STAGE = "332de24b-02f8-5e53-8395-f19b1b89b035"
PROFILE = "embeddings-hash-dev-1"
REQUEST = {
    "context": {
        "analysisJobId": "d551b3d2-8825-5ae9-8e0e-96c4f63b5021", "stageExecutionId": STAGE,
        "userId": "c49bdcd3-9f13-5186-93c2-28eccf386140", "noteId": "10f77e94-6b1f-5e82-b8cd-f6847b0e5479",
        "noteVersion": 3, "inputRevision": 4, "graphRevision": 7, "pipelineVersion": "pipeline-fixture-1",
    },
    "profileVersion": PROFILE,
    "expectedDimensions": 256,
    "items": [{"itemId": "concept-b", "text": "중복: 같은 결과가 두 번 생김"},
              {"itemId": "concept-a", "text": "재시도: 실패한 요청을 다시 보냄"}],
}


@pytest.fixture(scope="module")
def client():
    s = Settings(service_token=TOKEN, concept_idf=Path("does-not-exist.json"))
    with TestClient(create_app(s, embedders={PROFILE: HashEmbedder(dims=256)})) as c:
        yield c


def post(client, body=None):
    raw = json.dumps(body or REQUEST, ensure_ascii=False).encode()
    h = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4()),
         "X-Attempt-Id": str(uuid.uuid4()), "Idempotency-Key": STAGE, "X-Input-SHA256": hashlib.sha256(raw).hexdigest()}
    return client.post("/internal/v1/embeddings", content=raw, headers=h)


def mutate(fn):
    body = copy.deepcopy(REQUEST)
    fn(body)
    return body


def test_embeddings_ok(client):
    r = post(client)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["context"] == REQUEST["context"] and data["dimensions"] == 256
    assert [it["itemId"] for it in data["items"]] == ["concept-b", "concept-a"]   # 요청 순서·id 그대로
    for it in data["items"]:
        v = it["vector"]
        assert len(v) == 256 and all(math.isfinite(x) for x in v)
        assert abs(math.sqrt(sum(x * x for x in v)) - 1) < 1e-3
    assert data["meta"]["promptVersion"] is None and data["meta"]["schemaVersion"] == "1.0"


def test_embeddings_deterministic(client):
    assert post(client).json()["items"] == post(client).json()["items"]


@pytest.mark.parametrize("body,status,err", [
    (mutate(lambda b: b.update(expectedDimensions=384)), 422, "UNSUPPORTED_PROFILE"),
    (mutate(lambda b: b.update(profileVersion="nope-1")), 422, "UNSUPPORTED_PROFILE"),
    (mutate(lambda b: b["items"][1].update(itemId="concept-b")), 422, "INVALID_REFERENCE"),
    (mutate(lambda b: b["items"][0].update(text="한")), 422, "INVALID_REFERENCE"),   # NFD "한"
    (mutate(lambda b: b.update(items=[])), 400, "VALIDATION_FAILED"),
    (mutate(lambda b: b["items"][0].update(itemId="bad id!")), 400, "VALIDATION_FAILED"),
    (mutate(lambda b: b["items"][0].update(text="가" * 2001)), 413, "INPUT_TOO_LARGE"),
    (mutate(lambda b: b.update(profileVersion="embeddings-e5-small-1", expectedDimensions=384)), 503,
     "SERVICE_UNAVAILABLE"),                                                     # 등록됐지만 이 배포에서 꺼짐
])
def test_embeddings_errors(client, body, status, err):
    r = post(client, body)
    assert r.status_code == status and r.json()["error"]["code"] == err, r.text


def test_hash_embedder_similarity():
    e = HashEmbedder(dims=256)
    a, b, c = e.embed(["페이지 캐시", "페이지 캐시와 버퍼", "Bellman equation"])
    cos = lambda x, y: sum(p * q for p, q in zip(x, y))
    assert cos(a, b) > cos(a, c)


def test_embeddings_skip_work_after_deadline(monkeypatch):
    """잠금을 기다리다 마감을 넘긴 요청은 504 로 답하고, 잠금이 풀린 뒤에도 그 요청의 계산은 하지 않는다."""
    import time
    import app.api.v1.embeddings as api

    calls = []

    class Counting(HashEmbedder):
        def embed(self, texts):
            calls.append(len(texts))
            return super().embed(texts)

    monkeypatch.setattr(api, "EMBEDDING_TIMEOUT_S", 0.3)
    s = Settings(service_token=TOKEN, concept_idf=Path("does-not-exist.json"))
    with TestClient(create_app(s, embedders={PROFILE: Counting(dims=256)})) as c:
        lock = c.app.state.embed_lock
        lock.acquire()
        try:
            r = post(c)
            assert r.status_code == 504 and r.json()["error"]["code"] == "MODEL_TIMEOUT"
        finally:
            lock.release()
        time.sleep(0.2)                     # 포기한 요청의 스레드가 남아 있었다면 이때 잠금을 잡아 계산했을 것이다
        assert calls == []
        r = post(c)
        assert r.status_code == 200, r.text
        assert calls == [2]


# --- 끊긴 요청 건너뛰기 · 요청별 기록 (#56) ---

SECRET_TEXTS = ["비밀스러운 노트 문장 하나", "또 다른 비밀 문장 둘"]
SECRET_BODY = {**REQUEST, "items": [{"itemId": f"concept-{i}", "text": t} for i, t in enumerate(SECRET_TEXTS)]}


class Counting(HashEmbedder):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return super().embed(texts)


def _make_app(embedder):
    s = Settings(service_token=TOKEN, concept_idf=Path("does-not-exist.json"))
    return create_app(s, embedders={PROFILE: embedder})


def _headers(raw):
    return [(k.lower().encode(), v.encode()) for k, v in {
        "Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "Content-Length": str(len(raw)),
        "X-Request-Id": str(uuid.uuid4()), "X-Attempt-Id": str(uuid.uuid4()), "Idempotency-Key": STAGE,
        "X-Input-SHA256": hashlib.sha256(raw).hexdigest(), "Host": "test"}.items()]


async def _asgi_post(app, body, disconnect: "asyncio.Event | None" = None):
    """uvicorn 처럼 본문을 한 번 주고, 그 뒤 receive() 는 연결이 끊길 때까지 기다리다 http.disconnect 를 돌려준다."""
    raw = json.dumps(body, ensure_ascii=False).encode()
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/internal/v1/embeddings", "raw_path": b"/internal/v1/embeddings", "query_string": b"",
             "headers": _headers(raw), "client": ("127.0.0.1", 1), "server": ("test", 80), "root_path": ""}
    sent, state = [], {"body_sent": False}
    finished = asyncio.Event()

    async def receive():
        if not state["body_sent"]:
            state["body_sent"] = True
            return {"type": "http.request", "body": raw, "more_body": False}
        waits = [asyncio.ensure_future(finished.wait())]
        if disconnect is not None:
            waits.append(asyncio.ensure_future(disconnect.wait()))
        await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        for w in waits:
            w.cancel()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body"):
            finished.set()

    await app(scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return status, b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


def _disconnect_while_waiting_for_lock(monkeypatch):
    """잠금이 잡혀 있는 동안 요청을 보내고 연결을 끊은 뒤, 잠금을 풀어 준다. 상태·embedder·관찰값을 돌려준다."""
    import time
    import app.api.v1.embeddings as api

    monkeypatch.setattr(api, "EMBEDDING_TIMEOUT_S", 5)
    embedder = Counting(dims=256)
    app = _make_app(embedder)
    seen = {}

    async def scenario():
        disconnect = asyncio.Event()
        app.state.embed_lock.acquire()
        task = asyncio.ensure_future(_asgi_post(app, REQUEST, disconnect))
        await asyncio.sleep(0.3)            # 본문을 읽고 스레드가 잠금을 기다리는 중
        disconnect.set()
        await asyncio.sleep(0.3)            # 연결 끊김을 이벤트 루프가 알아채는 시간
        seen["done_before_release"] = task.done()
        t0 = time.monotonic()
        app.state.embed_lock.release()
        status, _ = await asyncio.wait_for(task, 3)
        seen["after_release_s"] = time.monotonic() - t0
        seen["locked_after"] = app.state.embed_lock.locked()
        return status

    return asyncio.run(scenario()), embedder, seen


def test_disconnected_request_takes_lock_then_releases_without_computing(monkeypatch):
    """끊긴 요청은 잠금을 도착 순서대로 기다리고, 잡은 뒤 embed 를 부르지 않고 곧바로 놓는다."""
    status, embedder, seen = _disconnect_while_waiting_for_lock(monkeypatch)
    assert status == 504 and embedder.calls == []
    assert not seen["done_before_release"]          # 줄에서 빠지지 않고 기다렸다 (재시도로 줄 뒤로 밀리지 않는다)
    assert seen["after_release_s"] < 1 and not seen["locked_after"]


def test_lock_waiters_keep_one_acquire_call_until_deadline(monkeypatch):
    """대기자는 마감까지 acquire 를 한 번만 부른다 (짧은 간격으로 다시 시도하면 줄 맨 뒤로 밀린다)."""
    import app.api.v1.embeddings as api

    monkeypatch.setattr(api, "EMBEDDING_TIMEOUT_S", 5)
    app = _make_app(Counting(dims=256))
    timeouts = []

    class SpyLock:
        def __init__(self, inner):
            self.inner = inner

        def acquire(self, *a, **kw):
            timeouts.append(kw.get("timeout", a[1] if len(a) > 1 else None))
            return self.inner.acquire(*a, **kw)

        def release(self):
            self.inner.release()

        def locked(self):
            return self.inner.locked()

    app.state.embed_lock = SpyLock(app.state.embed_lock)
    status, _ = asyncio.run(_asgi_post(app, REQUEST))
    assert status == 200 and len(timeouts) == 1 and 4 < timeouts[0] <= 5


def test_watcher_failure_does_not_change_the_response():
    """연결 감시가 예외로 끝나도 정상 요청은 그대로 200 이고 벡터도 같다."""
    embedder = Counting(dims=256)
    app = _make_app(embedder)

    async def scenario():
        raw = json.dumps(REQUEST, ensure_ascii=False).encode()
        sent, state = [], {"n": 0}
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": "/internal/v1/embeddings", "raw_path": b"/internal/v1/embeddings", "query_string": b"",
                 "headers": _headers(raw), "client": ("127.0.0.1", 1), "server": ("test", 80), "root_path": ""}

        async def receive():
            state["n"] += 1
            if state["n"] == 1:
                return {"type": "http.request", "body": raw, "more_body": False}
            raise RuntimeError("receive 가 실패했다")

        async def send(message):
            sent.append(message)

        await app(scope, receive, send)
        return (next(m["status"] for m in sent if m["type"] == "http.response.start"),
                b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"))

    status, raw = asyncio.run(scenario())
    assert status == 200 and len(embedder.calls) == 1
    assert [it["vector"] for it in json.loads(raw)["items"]] == HashEmbedder(dims=256).embed([it["text"] for it in REQUEST["items"]])


def test_timed_out_request_is_not_logged_as_computed(monkeypatch, caplog, lane_open):
    """시간 초과로 504 를 준 요청의 스레드가 뒤늦게 계산을 끝내도 기록은 timeout 그대로다."""
    import time
    import app.api.v1.embeddings as api

    monkeypatch.setattr(api, "EMBEDDING_TIMEOUT_S", 0.3)

    class Slow(Counting):
        def embed(self, texts):
            time.sleep(0.6)
            return super().embed(texts)

    with caplog.at_level("INFO", logger="app.embeddings"):
        with TestClient(_make_app(Slow(dims=256))) as c:
            r = post(c)
            time.sleep(0.5)             # 스레드가 계산을 끝낼 시간
    lines = [rec.getMessage() for rec in caplog.records if rec.name == "app.embeddings"]
    assert r.status_code == 504 and len(lines) == 1 and "outcome=timeout" in lines[0]


def test_connected_request_still_computes_after_watching(monkeypatch):
    """연결을 감시해도 정상 요청은 그대로 계산한다 (감시가 끝나지 않아도 응답이 막히지 않는다)."""
    embedder = Counting(dims=256)
    status, raw = asyncio.run(_asgi_post(_make_app(embedder), REQUEST))
    assert status == 200 and len(embedder.calls) == 1
    got = [it["vector"] for it in json.loads(raw)["items"]]
    assert got == HashEmbedder(dims=256).embed([it["text"] for it in REQUEST["items"]])


def test_response_vectors_equal_direct_embed(client):
    """엔드포인트가 돌려준 벡터는 embedder 를 직접 부른 값과 같다 (이번 변경이 벡터를 바꾸지 않는다)."""
    r = post(client)
    assert r.status_code == 200
    direct = HashEmbedder(dims=256).embed([it["text"] for it in REQUEST["items"]])
    assert [it["vector"] for it in r.json()["items"]] == direct
    assert r.json()["items"] == post(client).json()["items"]


@pytest.fixture
def lane_open(monkeypatch):
    """gcp_runtime 이 한 번이라도 불렸으면 (다른 테스트가 불러도 된다) 로깅이 운영 설정으로 바뀌어 있다: app.embeddings 는 전용 통로라
    caplog 에 닿지 않고, 루트 핸들러는 메시지를 고정 문구로 바꾼다. 이 테스트들은 기록 줄 자체를 봐야 하므로 그 설정을 걷어 둔다."""
    import logging
    from app.gcp_runtime import DiagnosticFilter
    lane, root = logging.getLogger("app.embeddings"), logging.getLogger()
    monkeypatch.setattr(lane, "propagate", True)
    monkeypatch.setattr(lane, "handlers", [])
    monkeypatch.setattr(root, "handlers", [h for h in root.handlers if not any(isinstance(f, DiagnosticFilter) for f in h.filters)])


def test_request_log_has_numbers_not_text(caplog, lane_open):
    class WithTokens(Counting):
        last_tokens = 11

    embedder = WithTokens(dims=256)
    with caplog.at_level("INFO", logger="app.embeddings"):
        with TestClient(_make_app(embedder)) as c:
            r = post(c, SECRET_BODY)
    assert r.status_code == 200
    lines = [rec.getMessage() for rec in caplog.records if rec.name == "app.embeddings"]
    assert len(lines) == 1
    line = lines[0]
    chars = sum(len(t) for t in SECRET_TEXTS)
    for expected in ("outcome=computed", "texts=2", "tokens=11", f"chars={chars}", "lock_wait_ms=", "compute_ms="):
        assert expected in line, line
    everything = caplog.text + line
    for t in SECRET_TEXTS:
        assert t not in everything
    for word in ("비밀스러운", "노트 문장", "비밀 문장"):
        assert word not in everything


def test_request_log_for_disconnected_request(monkeypatch, caplog, lane_open):
    with caplog.at_level("INFO", logger="app.embeddings"):
        status, embedder, _ = _disconnect_while_waiting_for_lock(monkeypatch)
    lines = [rec.getMessage() for rec in caplog.records if rec.name == "app.embeddings"]
    assert status == 504 and len(lines) == 1 and "outcome=disconnected" in lines[0] and "compute_ms=na" in lines[0]


def test_sentence_transformer_counts_tokens_without_changing_vectors():
    """토큰 수는 한도 검사에서 이미 센 값을 모은 것이다 (토크나이저 호출 횟수는 그대로, 벡터도 그대로)."""
    np = pytest.importorskip("numpy")
    from app.services.embeddings import SentenceTransformerEmbedder, VectorCache

    class Tok:
        calls = 0

        def __call__(self, text):
            Tok.calls += 1
            return {"input_ids": list(range(len(text.split())))}

    class St:
        tokenizer = Tok()

        def encode(self, inputs, **_):
            return np.array([[float(len(t)), 1.0, 2.0] for t in inputs])

    e = object.__new__(SentenceTransformerEmbedder)
    e.prefix, e.max_tokens, e._st, e.cache, e.last_tokens = "", 5, St(), VectorCache(), None
    first = e.embed(["a b c", "d e", "a b c"])
    assert e.last_tokens == 5 and Tok.calls == 2        # 중복은 한 번만 센다
    again = e.embed(["a b c", "d e"])                    # 캐시에 있는 글은 세지 않는다
    assert e.last_tokens == 0 and Tok.calls == 2
    assert again == [first[0], first[1]]
    with pytest.raises(Exception) as err:
        e.embed(["one two three four five six"])
    assert getattr(err.value, "kind", None) == "too_large"
