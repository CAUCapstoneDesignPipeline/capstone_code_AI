"""쪽 이미지 변환 operation (계약 ai-openapi.yaml 의 /conversions/pages, 설명은 ai-api.md "convertPageImage", 규칙은 rules.md "필기 변환").

  POST /conversions/pages   convertPageImage   쪽 이미지 한 장(base64) → 그 쪽의 Markdown, 읽지 못한 곳, engineRevision, usage

기본은 꺼져 있다 (AI_CONVERSION_LLM=1 로 켠다). 꺼져 있으면 인증 다음에 다른 검사보다 먼저 503 SERVICE_UNAVAILABLE 이다. 켜져 있어도 모델 설정이나 제공자 키가 없으면 503 이다.
검사 순서: 인증·X-Request-Id → 스위치·준비 → 처리 자리(429) → 헤더·본문(이 경로만 6 MiB)·스키마 → 헤더와 context 의 id → 이미지(머리의 크기를 먼저 본다) → 모델 한 번(115초, 504) → 출력 검사(502).
본문은 수 MiB 라서 읽고 난 뒤의 검사(해시·JSON·스키마·base64·이미지)는 모두 스레드에서 한다. 이벤트 루프를 붙들면 같은 worker 의 다른 요청(챗봇 스트림, health)이 멈춘다.
자리가 없는 요청은 본문을 읽기 전에 429 로 돌려보낸다.
요청에는 사용자 id·원본 파일 정보가 없고, AI 는 이미지와 결과를 저장하지 않는다. 이미지·모델 요청과 응답·markdown 은 로그에 남기지 않는다:
남기는 것은 id, 쪽 번호, 이미지의 크기, 걸린 시간, 토큰 수, 오류 코드다 (INFO. 운영 로그는 WARNING 이상이다).
"""

import logging
import time

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.core.config import CONVERSION_MAX_BODY_BYTES, SCHEMA_VERSION
from app.core.errors import AiError
from app.schemas.conversion import AiConversionPageRequest, AiConversionPageResponse, AiConversionUnreadable, AiConversionUsage
from app.schemas.extract import ResponseMeta
from app.services.conversion.handwriting import PREPROCESSING, PROFILE_ID, ROUTE, PageResult
from app.services.conversion.image import ImageRejected, PageImage, inspect_image
from app.services.reasoning import REASONING_PROFILES

from .deps import common_checks, decode_json_body, parse_model, read_raw_body, require_uuid_header
from .reasoning import build, run

router = APIRouter()
log = logging.getLogger("app.conversion")


def meta(profile, result: PageResult, t0: float) -> ResponseMeta:
    """실제로 호출한 제공자·모델 id. modelRevision 은 모델 id + 코드(지시문) hash."""
    model = result.model[:120]
    return ResponseMeta(profileVersion=profile.id, provider=result.provider[:80], model=model, modelRevision=f"{model}@{profile.revision}"[:120],
                        promptVersion=profile.prompt, schemaVersion=SCHEMA_VERSION, preprocessingVersion=PREPROCESSING,
                        durationMs=min(120000, int((time.monotonic() - t0) * 1000)))


def check_identity(request: Request, ctx):
    """X-Attempt-Id 는 context.attemptId, Idempotency-Key 는 context.pageCallId 와 같아야 한다."""
    for header, value in (("X-Attempt-Id", ctx.attemptId), ("Idempotency-Key", ctx.pageCallId)):
        if request.headers[header].lower() != value.lower():
            raise AiError("INPUT_IDENTITY_MISMATCH", [(f"header.{header}", "invalid")])


def read_request(request: Request, raw: bytes) -> AiConversionPageRequest:
    """스레드에서: 본문 해시·JSON → 스키마 → 헤더와 context 의 id."""
    req = parse_model(AiConversionPageRequest, decode_json_body(request, raw))
    check_identity(request, req.context)
    return req


def open_image(req: AiConversionPageRequest) -> PageImage:
    try:
        return inspect_image(req.image.data, req.image.mediaType)
    except ImageRejected as e:
        raise AiError("INPUT_TOO_LARGE" if e.reason == "too_large" else "VALIDATION_FAILED", [(e.field, e.reason)])


def note(req: AiConversionPageRequest, image: PageImage | None, t0: float, result: str, usage: dict | None = None):
    ctx = req.context
    log.info("conversion page job=%s attempt=%s call=%s page=%d image=%s bytes=%s ms=%d in=%s out=%s result=%s", ctx.jobId, ctx.attemptId, ctx.pageCallId,
             ctx.page, f"{image.width}x{image.height}" if image else "-", image.size if image else "-", (time.monotonic() - t0) * 1000,
             usage["input_tokens"] if usage else "-", usage["output_tokens"] if usage else "-", result)


@router.post("/conversions/pages", response_model=AiConversionPageResponse, operation_id="convertPageImage")
async def convert_page(request: Request):
    t0 = time.monotonic()
    common_checks(request)
    state = request.app.state
    profile = REASONING_PROFILES[PROFILE_ID]
    if not state.settings.conversion_llm or not profile.ready(state):       # 스위치가 꺼졌거나 모델 설정·키가 없다. 본문은 보지 않는다
        raise AiError("SERVICE_UNAVAILABLE", retry_after=30)
    converter = state.conversion_handwriting
    if state.inflight.locked():                                              # 자리가 없으면 큰 본문을 읽기 전에 돌려보낸다 (run 이 자리를 잡을 때 다시 본다)
        raise AiError("AI_BUSY", retry_after=1)
    require_uuid_header(request, "X-Attempt-Id")
    require_uuid_header(request, "Idempotency-Key")
    raw = await read_raw_body(request, CONVERSION_MAX_BODY_BYTES)
    req = await run_in_threadpool(read_request, request, raw)
    image = None
    try:
        image = await run_in_threadpool(open_image, req)
        result = await run(request, profile, lambda: converter.convert(image))
        usage = None if result.usage is None else build(AiConversionUsage, inputTokens=result.usage["input_tokens"], outputTokens=result.usage["output_tokens"])
        response = build(AiConversionPageResponse, context=req.context, route=ROUTE, meta=meta(profile, result, t0), engineRevision=converter.engine_revision,
                         markdown=result.markdown, unreadable=[build(AiConversionUnreadable, reason=r, hint=h) for r, h in result.unreadable], usage=usage)
    except AiError as e:
        note(req, image, t0, e.code)
        raise
    note(req, image, t0, "ok", result.usage)
    out = response.model_dump(mode="json")
    if out.get("usage") is None:                    # 셀 수 없으면 null 이 아니라 칸을 넣지 않는다 (계약)
        out.pop("usage", None)
    return JSONResponse(out)
