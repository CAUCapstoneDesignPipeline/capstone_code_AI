"""연결형 카드의 앞 두 단계 (계약 ai-openapi.yaml 의 /link-cards/sentences 와 /link-cards/pair-screenings, 설명은 ai-api.md "연결형 카드 operation").

  POST /link-cards/sentences        extractLinkSentences  노트 하나 → 키워드마다 그 개념을 설명하는 원문 문장 하나 (학생 모델, LLM 없음)
  POST /link-cards/pair-screenings  screenLinkPairs       BE 가 고른 문장 쌍마다 선별 라벨 (작은 LLM)

기본은 꺼져 있다 (AI_LINK_CARDS_LLM=1 로 켠다). 꺼져 있으면 두 요청 모두 다른 검사보다 먼저 503 SERVICE_UNAVAILABLE 이다 (인증은 그 앞).
공통 검사·멱등 키·오류 코드·처리 자리·시간 제한은 다른 operation 과 같다 (reasoning.prepare · run). 카드 만들기(/link-cards/cards)는 link_cards.py 다.
노트·문장은 모두 요청에 실려 오고, 노트 폴더·색인·디스크 캐시를 읽거나 쓰지 않는다. 개념 추출은 학생 모델만 쓴다 (OpenAI Decisions 판정을 부르지 않는다).
속(문장 고르기·선별)은 app/services/links/pairing.py note_sentences 와 pair_screen.py 에 있고 /dev 제안 흐름과 같은 함수다.
노트 원문과 모델 요청·응답은 로그에 남기지 않는다.
"""

import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.config import SCHEMA_VERSION
from app.core.errors import AiError
from app.schemas.extract import ResponseMeta
from app.schemas.link_sentences import (LinkScreenRequest, LinkScreenResponse, LinkScreenResult, LinkScreenUsage, LinkSentence,
                                        LinkSentencesExcluded, LinkSentencesRequest, LinkSentencesResponse)
from app.services.links.pairing import note_sentences
from app.services.reasoning import ReasoningProfile

from .deps import common_checks
from .grounding import check_ids, check_snapshot
from .reasoning import build, prepare, run

router = APIRouter()
PREPROCESSING = "markdown-source-map-1"        # 계약의 예시와 같은 값 (비슷한 개념 추천과 같다)
MAX_SENTENCES = 400                            # AiLinkSentencesResponse.sentences maxItems. 넘으면 자르지 않고 502


async def begin(request: Request, model_cls, operation: str):
    """공통 검사 → 스위치 → 헤더·본문·스키마·멱등·profile. 스위치가 꺼져 있으면 다른 검사보다 먼저 503 이다 (인증은 그 앞)."""
    common_checks(request)
    if not request.app.state.settings.link_cards_llm:
        raise AiError("SERVICE_UNAVAILABLE", retry_after=30)
    return await prepare(request, model_cls, operation)


def meta(profile: ReasoningProfile, t0: float, provider: str = "local", model: str | None = None) -> ResponseMeta:
    """LLM profile 은 실제로 호출한 제공자·모델 id 를 적는다. modelRevision 은 모델 id + 코드(프롬프트) hash.
    LLM 이 없는 profile 은 profile 의 model 과 코드 hash 다 (배포 도구가 소스만으로 같은 값을 계산한다)."""
    return ResponseMeta(profileVersion=profile.id, provider=provider, model=model or profile.model,
                        modelRevision=(f"{model}@{profile.revision}" if model else profile.revision)[:120],
                        promptVersion=profile.prompt, schemaVersion=SCHEMA_VERSION, preprocessingVersion=PREPROCESSING,
                        durationMs=min(120000, int((time.monotonic() - t0) * 1000)))


def reply(response) -> JSONResponse:
    """응답 JSON. usage 는 셀 수 없으면 null 이 아니라 칸을 넣지 않는다 (계약)."""
    out = response.model_dump(mode="json")
    if out.get("usage") is None:
        out.pop("usage", None)
    return JSONResponse(out)


# ---- 개념 문장 뽑기 ----

@router.post("/link-cards/sentences", response_model=LinkSentencesResponse, operation_id="extractLinkSentences")
async def sentences(request: Request):
    t0, data, req, profile = await begin(request, LinkSentencesRequest, "link-sentences")
    check_snapshot(req.note, "note")
    ctx, note = req.context, req.note               # 노트의 값이 context 에 들어 있다 (ai-api.md §3.1)
    bad = (["context.noteId"] if ctx.noteId.lower() != note.noteId.lower() else []) + \
          [f"context.{f}" for f in ("noteVersion", "inputRevision") if getattr(ctx, f) != getattr(note, f)]
    if bad:
        raise AiError("INVALID_REFERENCE", [(f, "invalid") for f in bad])
    state = request.app.state

    def work():
        with state.kiwi_lock:                       # 형태소 분석기 한 개를 여러 스레드가 동시에 쓰지 않게 (/extract 의 학생 profile 과 같다)
            selected = state.student.select(state.extractor, note.noteId, note.noteVersion, note.body)
            return note_sentences(note.body, selected)

    found, unreadable = await run(request, profile, work)
    if len(found) > MAX_SENTENCES:
        raise AiError("OUTPUT_LIMIT_EXCEEDED")
    rows = [build(LinkSentence, ordinal=i, keyword=s.keyword, aliases=list(s.aliases), text=s.text, startOffset=s.start, endOffset=s.end,
                  quote=s.quote, confidence=round(min(1.0, max(0.0, s.confidence)), 4), terms=list(s.terms))
            for i, s in enumerate(found)]
    return reply(build(LinkSentencesResponse, context=req.context, meta=meta(profile, t0), sentences=rows,
                       excluded=build(LinkSentencesExcluded, unreadable=unreadable)))


# ---- 쌍 선별 ----

@router.post("/link-cards/pair-screenings", response_model=LinkScreenResponse, operation_id="screenLinkPairs")
async def pair_screenings(request: Request):
    t0, data, req, profile = await begin(request, LinkScreenRequest, "link-screen")
    check_ids([p.pairId for p in req.pairs], "pairs.pairId")
    screen = request.app.state.link_screen
    pairs = [{"id": p.pairId, "a": {"keyword": p.a.keyword, "text": p.a.text}, "b": {"keyword": p.b.keyword, "text": p.b.text}}
             for p in req.pairs]
    stats: dict = {}
    found = await run(request, profile, lambda: screen.screen(pairs, stats=stats))
    rows = []
    for p in req.pairs:
        r = found[p.pairId]
        rows.append(build(LinkScreenResult, pairId=p.pairId, label=r["label"],
                          conclusion=r["conclusion"] if r["label"] == "useful" else ""))     # 결론은 useful 일 때만 (계약)
    u = stats.get("usage") if stats.get("calls") else None
    usage = build(LinkScreenUsage, inputTokens=u["input_tokens"], outputTokens=u["output_tokens"]) if u else None
    return reply(build(LinkScreenResponse, context=req.context, meta=meta(profile, t0, screen.llm.provider, stats.get("model") or screen.model),
                       results=rows, usage=usage))
