"""알림 후보 쌍의 다른 뜻 판정 operation (계약 ai-openapi.yaml 의 /reminder/sense-decisions, 설명은 ai-api.md "decideReminderSenses", 규칙은 rules.md "다른 뜻 판정").

  POST /reminder/sense-decisions   decideReminderSenses   후보 쌍 1~40개 → 쌍마다 sense·explains 확률 (OpenAI Decisions 요청 하나)

기본은 꺼져 있다 (AI_REMINDER_SENSE_LLM=1 로 켠다). 꺼져 있으면 인증 다음에 다른 검사보다 먼저 503 SERVICE_UNAVAILABLE 이다. 켜져 있어도 OPENAI_API_KEY 가 없으면 503 이다.
검사 순서: 인증·X-Request-Id → 스위치·준비 → 헤더·본문(2 MiB)·스키마 → 헤더와 context 의 id(409) → 글자(400) → 겹치는 pairId·keyword(400) → 처리 자리(429)
→ Decisions 한 번(504) → 출력 검사(502).
스키마의 길이·개수 제한(쌍 40개, 문장 600자 등)을 넘는 것은 413 이 아니라 400 VALIDATION_FAILED 다 (계약의 오류 표).
계약보다 엄격한 검사 셋(400): 글에 줄 구분 문자·탭이 아닌 제어 문자가 있음(계약은 CR·LF 만 적었다), keyword 에 곧은 큰따옴표가 있음(질문 문구의 "{k}" 를 닫는다),
대소문자와 공백을 접으면 같은 keyword(질문이 keyword 표기로만 블록을 가리킨다). 한 keyword 가 다른 keyword 의 일부인 것은 막지 않는다.
전체 처리 제한은 이 경로만 30초다 (REMINDER_SENSE_TIMEOUT_S). 확률은 반올림하지 않고 그대로 싣는다. 문턱은 BE 가 정한다.
AI 는 문장과 결과를 저장하지 않는다. 키워드·주제 이름·제목·문장·제공자 요청과 응답은 로그에 남기지 않는다:
남기는 것은 id, 쌍의 수, 걸린 시간, 토큰 수, 오류 코드다 (INFO. 운영 로그는 WARNING 이상이다).
"""

import logging
import re
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.config import REMINDER_SENSE_TIMEOUT_S, SCHEMA_VERSION
from app.core.errors import AiError
from app.schemas.extract import ResponseMeta
from app.schemas.reminder import AiReminderSenseDecision, AiReminderSenseRequest, AiReminderSenseResponse, AiReminderSenseUsage
from app.services.reasoning import REASONING_PROFILES
from app.services.reminder.sense import PREPROCESSING, PROFILE_ID, Pair, SenseResult, Side

from .deps import common_checks, parse_model, read_json_body, require_uuid_header
from .reasoning import build, run

router = APIRouter()
log = logging.getLogger("app.reminder")
# 탭은 받는다: 노트 문장에 흔하고 실험도 그대로 보냈다 (clip 은 줄바꿈만 바꾼다). CR·LF 는 스키마가 먼저 거절한다
# 줄 구분 문자와 제어 문자: 탭·LF 를 뺀 C0(VT·FF 포함), NEL(U+0085), 줄 구분자(U+2028), 문단 구분자(U+2029). BE 는 줄바꿈을 공백으로 바꿔 보내므로 정상 요청에는 없다
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x85\u2028\u2029]")


def parse_request(data: dict) -> AiReminderSenseRequest:
    """스키마 검증. 길이·개수 제한을 넘는 것도 400 이다 (공통 parse_model 은 413 으로 답한다)."""
    try:
        return parse_model(AiReminderSenseRequest, data)
    except AiError as e:
        if e.code == "INPUT_TOO_LARGE":
            raise AiError("VALIDATION_FAILED", e.details)
        raise


def check_identity(request: Request, ctx):
    """X-Attempt-Id 는 context.attemptId, Idempotency-Key 는 context.callId 와 같아야 한다."""
    for header, value in (("X-Attempt-Id", ctx.attemptId), ("Idempotency-Key", ctx.callId)):
        if request.headers[header].lower() != value.lower():
            raise AiError("INPUT_IDENTITY_MISMATCH", [(f"header.{header}", "invalid")])


def check_text(req: AiReminderSenseRequest):
    """입력 글에 들어가는 값에 줄 구분·제어 문자가 없고 keyword 에 곧은 큰따옴표가 없다. 값은 오류에 담지 않는다."""
    details = []
    for i, p in enumerate(req.pairs):
        if _CONTROL.search(p.keyword) or '"' in p.keyword:
            details.append((f"pairs.{i}.keyword", "invalid"))
        for side in ("current", "earlier"):
            note_ = getattr(p, side)
            for name in ("topicName", "title", "sentence"):
                if _CONTROL.search(getattr(note_, name)):
                    details.append((f"pairs.{i}.{side}.{name}", "invalid"))
    if details:
        raise AiError("VALIDATION_FAILED", details)


def folded(keyword: str) -> str:
    """겹침을 볼 때의 keyword: 대소문자를 접고(casefold) 앞뒤 공백을 떼고 이어진 공백을 한 칸으로."""
    return " ".join(keyword.split()).casefold()


def check_unique(req: AiReminderSenseRequest):
    """pairId 와 keyword 는 한 요청 안에서 겹치지 않는다 (질문이 keyword 표기로 입력 글 속의 쌍을 가리킨다). keyword 는 접은 값으로 본다. 값은 오류에 담지 않는다."""
    seen_ids, seen_keywords, details = set(), set(), []
    for i, p in enumerate(req.pairs):
        if p.pairId.lower() in seen_ids:
            details.append((f"pairs.{i}.pairId", "duplicate"))
        if folded(p.keyword) in seen_keywords:
            details.append((f"pairs.{i}.keyword", "duplicate"))
        seen_ids.add(p.pairId.lower())
        seen_keywords.add(folded(p.keyword))
    if details:
        raise AiError("VALIDATION_FAILED", details)


def pairs_of(req: AiReminderSenseRequest) -> list[Pair]:
    """요청의 순서 그대로. context 와 pairId 는 제공자에게 보내지 않는다."""
    return [Pair(p.keyword, Side(p.current.topicName, p.current.title, p.current.sentence),
                 Side(p.earlier.topicName, p.earlier.title, p.earlier.sentence)) for p in req.pairs]


def meta(profile, model: str, returned: str, t0: float) -> ResponseMeta:
    """model 은 이 경로가 부른 Decisions 모델(AI_DECISIONS_MODEL), modelRevision 은 제공자가 알려 준 모델 id + 코드(질문 문구·입력 글·확률 읽기) hash."""
    return ResponseMeta(profileVersion=profile.id, provider="openai", model=model[:120], modelRevision=f"{returned}@{profile.revision}"[:120],
                        promptVersion=profile.prompt, schemaVersion=SCHEMA_VERSION, preprocessingVersion=PREPROCESSING,
                        durationMs=min(120000, int((time.monotonic() - t0) * 1000)))


def note(req: AiReminderSenseRequest, t0: float, result: str, usage: dict | None = None):
    ctx = req.context
    log.info("reminder sense run=%s attempt=%s call=%s pairs=%d ms=%d in=%s out=%s result=%s", ctx.runId, ctx.attemptId, ctx.callId, len(req.pairs),
             (time.monotonic() - t0) * 1000, usage["input_tokens"] if usage else "-", usage["output_tokens"] if usage else "-", result)


@router.post("/reminder/sense-decisions", response_model=AiReminderSenseResponse, operation_id="decideReminderSenses")
async def sense_decisions(request: Request):
    t0 = time.monotonic()
    common_checks(request)
    state = request.app.state
    profile = REASONING_PROFILES[PROFILE_ID]
    if not state.settings.reminder_sense_llm or not profile.ready(state):    # 스위치가 꺼졌거나 키가 없다. 본문은 보지 않는다
        raise AiError("SERVICE_UNAVAILABLE", retry_after=30)
    judge = state.reminder_sense
    require_uuid_header(request, "X-Attempt-Id")
    require_uuid_header(request, "Idempotency-Key")
    req = parse_request(await read_json_body(request))
    check_identity(request, req.context)
    check_text(req)
    check_unique(req)
    pairs = pairs_of(req)
    deadline = t0 + REMINDER_SENSE_TIMEOUT_S                                    # 요청이 도착한 때부터 30초. 제공자 호출도 이때까지로 묶는다
    try:
        result: SenseResult = await run(request, profile, lambda: judge.decide(pairs, deadline),
                                        timeout=max(0.0, deadline - time.monotonic()))
        if len(result.probabilities) != len(req.pairs):                         # create_answers 가 이미 보지만 응답을 만들기 전에 한 번 더
            raise AiError("INVALID_MODEL_OUTPUT")
        decisions = [build(AiReminderSenseDecision, pairId=p.pairId, sense=s, explains=e) for p, (s, e) in zip(req.pairs, result.probabilities)]
        usage = None if result.usage is None else build(AiReminderSenseUsage, inputTokens=result.usage["input_tokens"], outputTokens=result.usage["output_tokens"])
        response = build(AiReminderSenseResponse, context=req.context, meta=meta(profile, judge.model, result.model, t0), decisions=decisions, usage=usage)
    except AiError as e:
        note(req, t0, e.code)
        raise
    except Exception:                               # 예상하지 못한 오류(500 INTERNAL)도 호출 기록은 남긴다
        note(req, t0, "INTERNAL")
        raise
    note(req, t0, "ok", result.usage)
    out = response.model_dump(mode="json")
    if out.get("usage") is None:                    # 셀 수 없으면 null 이 아니라 칸을 넣지 않는다 (계약)
        out.pop("usage", None)
    return JSONResponse(out)
