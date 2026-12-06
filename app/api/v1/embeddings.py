"""POST /internal/v1/embeddings (createEmbeddings). 벡터만 만든다. 저장·cosine·threshold 는 BE 책임."""

import asyncio
import contextlib
import logging
import math
import re
import threading
import time
import unicodedata

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from app.core.config import EMBEDDING_PROFILES, EMBEDDING_TIMEOUT_S, SCHEMA_VERSION
from app.core.errors import AiError
from app.schemas.embeddings import EmbeddedItem, EmbeddingsRequest, EmbeddingsResponse
from app.schemas.extract import ResponseMeta
from app.services.embeddings import EmbeddingError

from .deps import UUID_RE, common_checks, parse_model, read_json_body, require_uuid_header

router = APIRouter()
log = logging.getLogger("app.embeddings")

# 요청별 기록 한 줄의 형식. 운영(gcp_runtime)은 다른 로그를 가리면서 이 형식의 줄만 그대로 내보내므로, 칸은 숫자·고정 낱말·UUID 뿐이다.
OUTCOMES = ("computed", "disconnected", "expired", "timeout", "too_large", "invalid_output", "cancelled", "error")
REQUEST_LOG_RE = re.compile(
    r"임베딩 요청 request_id=(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|na)"
    rf" outcome=(?:{'|'.join(OUTCOMES)}) lock_wait_ms=(?:\d+|na) compute_ms=(?:\d+|na) texts=\d+ tokens=(?:\d+|na) chars=\d+")

LOCK_POLL_S = 0.05      # 잠금을 기다리는 동안 연결이 끊겼는지 보는 간격


class _Expired(Exception):
    """임베딩 잠금을 기다리다 이 요청의 마감을 넘겼다."""


class _Gone(Exception):
    """이 요청을 보낸 클라이언트가 연결을 끊었다. 받을 사람이 없으니 계산하지 않는다."""


async def _watch_disconnect(request: Request, gone: threading.Event):
    """연결이 끊기면 gone 을 세운다. 계산은 스레드풀 스레드에서 돌아 이벤트 루프의 연결 상태를 직접 볼 수 없다.
    request.is_disconnected() 는 쓰지 않는다: 본문을 읽은 뒤에도 uvicorn 에서는 되지만, 이 앱의 BaseHTTPMiddleware 를
    지나면 늘 False 라 끊김을 못 본다. 대신 receive() 를 기다리면 끊겼을 때 http.disconnect 가 온다 (본문은 이미 읽었다)."""
    while True:
        if (await request.receive())["type"] == "http.disconnect":
            gone.set()
            return


@router.post("/embeddings", response_model=EmbeddingsResponse, operation_id="createEmbeddings")
async def embeddings(request: Request):
    t0 = time.monotonic()
    common_checks(request)
    require_uuid_header(request, "X-Attempt-Id")
    idem = require_uuid_header(request, "Idempotency-Key")
    data = await read_json_body(request)
    req: EmbeddingsRequest = parse_model(EmbeddingsRequest, data)

    if idem.lower() != req.context.stageExecutionId.lower():
        raise AiError("INPUT_IDENTITY_MISMATCH", [("header.Idempotency-Key", "invalid")])
    if req.profileVersion not in EMBEDDING_PROFILES:
        raise AiError("UNSUPPORTED_PROFILE", [("profileVersion", "unknown_reference")])
    embedder = request.app.state.embedders.get(req.profileVersion)
    if embedder is None:                    # 등록은 됐지만 이 배포에서 켜지 않았거나 아직 적재 중
        raise AiError("SERVICE_UNAVAILABLE", retry_after=30)
    if req.expectedDimensions != embedder.dims:
        raise AiError("UNSUPPORTED_PROFILE", [("expectedDimensions", "invalid")])

    ids = [it.itemId for it in req.items]
    dups = sorted({i for i in ids if ids.count(i) > 1})
    if dups:
        raise AiError("INVALID_REFERENCE", [(f"items.{ids.index(d)}.itemId", "duplicate") for d in dups])
    not_nfc = [n for n, it in enumerate(req.items) if unicodedata.normalize("NFC", it.text) != it.text]
    if not_nfc:
        raise AiError("INVALID_REFERENCE", [(f"items.{n}.text", "not_nfc") for n in not_nfc])

    state = request.app.state
    if state.inflight.locked():
        raise AiError("AI_BUSY", retry_after=1)
    chars = sum(len(it.text) for it in req.items)
    # 요청별 기록. 글 내용은 남기지 않는다 (개수·길이·시간·결과만).
    stat = {"outcome": "error", "lock_wait_ms": None, "compute_ms": None, "tokens": None}
    gone = threading.Event()        # 연결이 끊겼거나 응답을 포기했다: 아직 계산을 시작하지 않은 작업은 계산하지 않는다
    watcher = asyncio.create_task(_watch_disconnect(request, gone))
    try:
        async with state.inflight:
            deadline = time.monotonic() + EMBEDDING_TIMEOUT_S

            def work():
                # 마감을 넘기거나 연결이 끊긴 요청은 계산하지 않는다. wait_for 는 기다리기만 그만두고 스레드는 남으므로, 막아 두지
                # 않으면 이미 답한(또는 받을 사람이 없는) 요청이 뒤늦게 잠금을 잡아 계산하고 그 뒤의 요청이 다시 마감을 넘기는 일이 이어진다.
                # 이미 계산을 시작한 것은 끊지 않는다.
                waited = time.monotonic()
                while not state.embed_lock.acquire(timeout=max(0.0, min(LOCK_POLL_S, deadline - time.monotonic()))):
                    if gone.is_set():
                        stat["lock_wait_ms"] = int((time.monotonic() - waited) * 1000)
                        raise _Gone()
                    if time.monotonic() >= deadline:
                        stat["lock_wait_ms"] = int((time.monotonic() - waited) * 1000)
                        raise _Expired()
                try:
                    stat["lock_wait_ms"] = int((time.monotonic() - waited) * 1000)
                    if gone.is_set():
                        raise _Gone()
                    if time.monotonic() >= deadline:
                        raise _Expired()
                    started = time.monotonic()
                    try:
                        out = embedder.embed([it.text for it in req.items])
                        stat["outcome"] = "computed"
                        return out
                    finally:
                        stat["compute_ms"] = int((time.monotonic() - started) * 1000)
                        stat["tokens"] = getattr(embedder, "last_tokens", None)   # 잠금 안에서 읽는다
                finally:
                    state.embed_lock.release()
            try:
                vectors = await asyncio.wait_for(run_in_threadpool(work), max(0.0, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                gone.set()                  # 아직 잠금을 기다리는 스레드가 있다면 계산하지 않고 물러나게 한다
                stat["outcome"] = "timeout"
                raise AiError("MODEL_TIMEOUT")
            except _Expired:
                stat["outcome"] = "expired"
                raise AiError("MODEL_TIMEOUT")
            except _Gone:
                stat["outcome"] = "disconnected"
                raise AiError("MODEL_TIMEOUT")      # 받을 사람이 없는 응답이라 코드는 의미가 없다. 기존 시간 초과와 같게 둔다
            except EmbeddingError as e:
                if e.kind == "too_large":       # 토큰 한도 초과: 잘라서 성공하지 않는다 (§6)
                    stat["outcome"] = "too_large"
                    raise AiError("INPUT_TOO_LARGE", [(f"items.{e.index}.text", "too_large")])
                stat["outcome"] = "invalid_output"
                raise AiError("INVALID_MODEL_OUTPUT")

        # 출력 검증 (§3.6): id 집합·개수 일치, 차원, 유한 실수, norm > 0
        if len(vectors) != len(req.items) or any(
                len(v) != embedder.dims or not all(math.isfinite(x) for x in v) or not any(v) for v in vectors):
            stat["outcome"] = "invalid_output"
            raise AiError("INVALID_MODEL_OUTPUT")
    except asyncio.CancelledError:
        stat["outcome"] = "cancelled"
        raise
    finally:
        gone.set()
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher
        _log_request(request, len(req.items), chars, stat)

    meta = ResponseMeta(
        profileVersion=req.profileVersion, provider=embedder.provider, model=embedder.model,
        modelRevision=embedder.revision, promptVersion=None, schemaVersion=SCHEMA_VERSION,
        preprocessingVersion=embedder.preprocessing_version,
        durationMs=min(120000, int((time.monotonic() - t0) * 1000)),
    )
    items = [EmbeddedItem(itemId=it.itemId, vector=v) for it, v in zip(req.items, vectors)]
    return EmbeddingsResponse(context=data["context"], meta=meta, dimensions=embedder.dims, items=items)


def _log_request(request: Request, texts: int, chars: int, stat: dict):
    ok = stat["outcome"] == "computed"
    # tokens: 이번 요청에서 토큰을 센 글의 합 (캐시에 있던 글은 세지 않는다). 토큰을 세지 않는 embedder 면 na — chars 로 가늠한다.
    lock_wait, compute, tokens = (stat[k] if isinstance(stat[k], int) else "na" for k in ("lock_wait_ms", "compute_ms", "tokens"))
    # request_id 는 클라이언트가 보낸 헤더일 수 있다. UUID 형식일 때만 적는다 (소문자로 통일).
    rid = getattr(request.state, "request_id", None)
    rid = rid.lower() if isinstance(rid, str) and UUID_RE.fullmatch(rid) else "na"
    (log.info if ok else log.warning)(
        "임베딩 요청 request_id=%s outcome=%s lock_wait_ms=%s compute_ms=%s texts=%d tokens=%s chars=%d",
        rid, stat["outcome"], lock_wait, compute, texts, tokens, chars)
