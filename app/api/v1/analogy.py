"""비슷한 개념 추천 operation (계약 ai-openapi.yaml 의 /analogy/* 와 /verifications/analogies, 설명은 ai-api.md "비슷한 개념 추천 operation").

  POST /analogy/paragraphs        segmentNoteParagraphs     노트 → 제목 단위 문단 (결정적, 모델 없음)
  POST /analogy/hypotheses        generateAnalogHypotheses  문단마다 구조 요약과 다른 주제의 대응 개념 글 (LLM)
  POST /analogy/rankings          rankAnalogCandidates      질의 문단마다 후보에서 구조가 같은 순서 (LLM)
  POST /analogy/mappings          generateAnalogyMapping    문단 쌍의 대응 카드, 근거를 원문과 대조 (LLM + 규칙)
  POST /verifications/analogies   verifyAnalogyMapping      대응을 쓴 것과 다른 모델의 판정 (LLM)

기본은 꺼져 있다 (AI_ANALOGY_LLM=1 로 켠다). 꺼져 있으면 다섯 요청 모두 503 SERVICE_UNAVAILABLE 이다. 공통 검사·멱등 키·오류 코드·처리 자리·시간 제한은 다른 operation 과 같다 (reasoning.prepare · run).
한 요청에 문단·질의가 여럿이면 문단마다 LLM 을 동시에 부른다. 한 문단의 모델 출력만 어긋나면(모양이 깨짐, 모델의 거절, 중간에 끊긴 답) 그 문단만 status=failed 로 답하고,
제공자 오류·한도·시간 초과는 요청 전체의 오류다. 동시에 내보내는 LLM 호출 수는 프로세스 전체에서 AI_ANALOGY_LLM_MAX_CONCURRENCY 로 묶는다 (자리를 기다리는 시간도 요청 시간 제한에 든다).
대응 작성과 검사의 속(지시문·근거 대조)은 app/services/analogy/mapping.py · verify.py 에 있고, 여기서는 요청을 그 값으로 바꿔 부르고 결과를 응답으로 바꾼다.
노트 원문과 모델 요청·응답은 로그에 남기지 않는다.
"""

import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.config import SCHEMA_VERSION
from app.core.errors import AiError
from app.schemas.analogy import (AnalogyAnalog, AnalogyCard, AnalogyEvidence, AnalogyExcluded, AnalogyHypothesesRequest,
                                 AnalogyHypothesesResponse, AnalogyHypothesis, AnalogyItemVerdict, AnalogyMappingItem,
                                 AnalogyMappingRequest, AnalogyMappingResponse, AnalogyParagraph, AnalogyRanking,
                                 AnalogyRankingsRequest, AnalogyRankingsResponse, AnalogySegmentRequest, AnalogySegmentResponse,
                                 AnalogyUsage, AnalogyVerdict, AnalogyVerifyRequest, AnalogyVerifyResponse)
from app.schemas.extract import ResponseMeta
from app.services.analogy import mapping as mapping_service
from app.services.analogy import verify as verify_service
from app.services.analogy.client import Meter
from app.services.analogy.hypotheses import write_hypothesis
from app.services.analogy.mapping import Card, Evidence, MappingItem, Side
from app.services.analogy.rank import Candidate, rank_candidates
from app.services.analogy.segment import segment_note
from app.services.reasoning import ReasoningProfile

from . import reasoning as reasoning_api
from .deps import common_checks
from .grounding import check_documents, check_ids, check_snapshot, utf16_slice
from .reasoning import build, prepare, run

router = APIRouter()
PREPROCESSING = "markdown-source-map-1"        # 계약의 예시와 같은 값
MAX_PARAGRAPHS = 400                           # AnalogySegmentResponse.paragraphs maxItems. 넘으면 자르지 않고 502
UNCLASSIFIED = "미분류"
NO_REASON = "판정 이유를 받지 못했다."          # 검사 단계가 이유를 주지 않았을 때 (계약의 reason 은 비울 수 없다)
NONE_REASONS = {"declined", "invalid_format", "empty_idea", "empty_difference", "too_few_items"}
OUTCOMES = ("pass", "fail", "uncertain")


async def begin(request: Request, model_cls, operation: str):
    """공통 검사 → 스위치 → 헤더·본문·스키마·멱등·profile. 스위치가 꺼져 있으면 다른 검사보다 먼저 503 이다 (인증은 그 앞)."""
    common_checks(request)
    if not request.app.state.settings.analogy_llm:
        raise AiError("SERVICE_UNAVAILABLE", retry_after=30)
    return await prepare(request, model_cls, operation)


def meta(profile: ReasoningProfile, t0: float, provider: str = "local", model: str | None = None) -> ResponseMeta:
    """LLM profile 은 실제로 호출한 제공자·모델 id 를 적는다. modelRevision 은 모델 id + 코드(프롬프트) hash."""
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


def meter_for(request: Request, llm) -> Meter:
    """이 요청의 LLM 호출 계수기. 프로세스 전체의 동시 호출 자리를 함께 쓰고, 자리를 기다리는 것도 요청 시간 제한(run 이 쓰는 값) 안에서만 한다."""
    return Meter(llm, request.app.state.analogy_llm_slots, time.monotonic() + reasoning_api.REQUEST_TIMEOUT_S)


def usage_of(meter: Meter) -> AnalogyUsage | None:
    u = meter.usage()
    return build(AnalogyUsage, **u) if u else None


def parallel(fn, items: list) -> list:
    """items 마다 fn 을 동시에 부르고 결과를 입력 순서대로 돌려준다. 하나라도 예외면 모두 끝난 뒤 앞에서부터 첫 예외를 올린다 (제공자 오류·시간 초과는 요청 전체의 오류).
    한 항목의 모델 출력만 어긋난 것은 fn 이 예외가 아니라 실패 결과로 돌려준다 (write_hypothesis · rank_candidates)."""
    if len(items) == 1:
        return [fn(items[0])]
    with ThreadPoolExecutor(len(items)) as pool:
        futures = [pool.submit(fn, it) for it in items]
    out, error = [], None
    for f in futures:
        try:
            out.append(f.result())
        except Exception as e:            # noqa: BLE001 - 아래에서 그대로 다시 올린다
            error = error or e
    if error is not None:
        raise error
    return out


def check_unique(values: list[str], field: str):
    seen = set()
    for i, v in enumerate(values):
        if v in seen:
            raise AiError("INVALID_REFERENCE", [(f"{field}.{i}", "duplicate")])
        seen.add(v)


def topic_name(note) -> str:
    """최상위 주제 이름. 미분류(id 가 null)는 빈 글이다."""
    return "" if note.topic.id is None else note.topic.name


# ---- 문단 분할 ----

@router.post("/analogy/paragraphs", response_model=AnalogySegmentResponse, operation_id="segmentNoteParagraphs")
async def paragraphs(request: Request):
    t0, data, req, profile = await begin(request, AnalogySegmentRequest, "analogy-segment")
    check_snapshot(req.note, "note")
    ctx, note = req.context, req.note               # 색인하는 노트의 값이 context 에 들어 있다 (ai-api.md §3.1)
    bad = (["context.noteId"] if ctx.noteId.lower() != note.noteId.lower() else []) + \
          [f"context.{f}" for f in ("noteVersion", "inputRevision") if getattr(ctx, f) != getattr(note, f)]
    if bad:
        raise AiError("INVALID_REFERENCE", [(f, "invalid") for f in bad])
    seg = await run(request, profile, lambda: segment_note(req.note.body))
    if len(seg.paragraphs) > MAX_PARAGRAPHS:
        raise AiError("OUTPUT_LIMIT_EXCEEDED")
    items = [build(AnalogyParagraph, ordinal=i, headingPath=list(p.heading_path), headingOccurrence=p.heading_occurrence,
                   part=p.part, parts=p.parts, startOffset=p.start_offset, endOffset=p.end_offset, quote=p.quote,
                   startLine=p.start_line, endLine=p.end_line, text=p.text, embeddingText=p.embedding_text, charCount=p.char_count)
             for i, p in enumerate(seg.paragraphs)]
    return reply(build(AnalogySegmentResponse, context=req.context, meta=meta(profile, t0), paragraphs=items,
                       excluded=build(AnalogyExcluded, short=seg.short, empty=seg.empty)))


# ---- 가상 대응 ----

@router.post("/analogy/hypotheses", response_model=AnalogyHypothesesResponse, operation_id="generateAnalogHypotheses")
async def hypotheses(request: Request):
    t0, data, req, profile = await begin(request, AnalogyHypothesesRequest, "analogy-hypotheses")
    check_ids([p.paragraphId for p in req.paragraphs], "paragraphs.paragraphId")
    check_unique(req.otherTopics, "otherTopics")
    for i, t in enumerate(req.otherTopics):                      # 이 노트의 주제와 미분류는 넣지 않는다 (계약)
        if t == req.topicName or t == UNCLASSIFIED:
            raise AiError("INVALID_REFERENCE", [(f"otherTopics.{i}", "invalid")])
    llm = request.app.state.analogy_hypotheses
    meter = meter_for(request, llm)

    def work():
        return parallel(lambda p: write_hypothesis(meter.complete, req.topicName, req.otherTopics, p.headingPath, p.text), req.paragraphs)

    found = await run(request, profile, work)
    rows = [build(AnalogyHypothesis, paragraphId=p.paragraphId, status=h.status, summary=h.summary,
                  analogs=[build(AnalogyAnalog, topic=a.topic, text=a.text) for a in h.analogs])
            for p, h in zip(req.paragraphs, found)]
    return reply(build(AnalogyHypothesesResponse, context=req.context, meta=meta(profile, t0, llm.provider, meter.model),
                       hypotheses=rows, usage=usage_of(meter)))


# ---- 고르기 ----

@router.post("/analogy/rankings", response_model=AnalogyRankingsResponse, operation_id="rankAnalogCandidates")
async def rankings(request: Request):
    t0, data, req, profile = await begin(request, AnalogyRankingsRequest, "analogy-rank")
    check_ids([q.paragraphId for q in req.queries], "queries.paragraphId")
    for i, q in enumerate(req.queries):
        check_ids([c.candidateId for c in q.candidates], f"queries.{i}.candidates.candidateId")
    llm = request.app.state.analogy_rank
    meter = meter_for(request, llm)

    def one(q):
        cands = [Candidate(c.candidateId, c.topicName, tuple(c.headingPath), c.text) for c in q.candidates]
        return rank_candidates(meter.complete, req.topicName, q.headingPath, q.text, cands)

    found = await run(request, profile, lambda: parallel(one, req.queries))
    rows = [build(AnalogyRanking, paragraphId=q.paragraphId, status=r.status, ranked=list(r.ranked)) for q, r in zip(req.queries, found)]
    return reply(build(AnalogyRankingsResponse, context=req.context, meta=meta(profile, t0, llm.provider, meter.model),
                       rankings=rows, usage=usage_of(meter)))


# ---- 대응 작성 · 검사의 공통 검사 ----

def check_pair(req) -> dict:
    """documents 와 문단 a·b 의 교차 검사. a 는 지금 노트(context.noteId)의 문단, b 는 다른 노트의 문단이다. noteId(소문자) → NoteSnapshot."""
    docs = check_documents(req.context, req.documents)
    a_id, b_id = req.a.noteId.lower(), req.b.noteId.lower()
    if a_id != req.context.noteId.lower():
        raise AiError("INVALID_REFERENCE", [("a.noteId", "invalid")])
    if a_id == b_id:
        raise AiError("INVALID_REFERENCE", [("b.noteId", "duplicate")])
    if set(docs) != {a_id, b_id}:
        raise AiError("INVALID_REFERENCE", [("documents", "invalid")])
    for side in ("a", "b"):
        p, doc = getattr(req, side), docs[getattr(req, side).noteId.lower()]
        if p.noteVersion != doc.noteVersion:
            raise AiError("INVALID_REFERENCE", [(f"{side}.noteVersion", "invalid")])
        if p.bodySha256 != doc.bodySha256:
            raise AiError("INVALID_REFERENCE", [(f"{side}.bodySha256", "invalid")])
        _same_slice(doc.body, p.startOffset, p.endOffset, p.quote, side)
    return docs


def _same_slice(body: str, start: int, end: int, quote: str, field: str):
    try:
        got = utf16_slice(body, start, end)
    except UnicodeDecodeError:
        raise AiError("INVALID_SPAN", [(field, "surrogate_boundary")])
    if got is None:
        raise AiError("INVALID_SPAN", [(field, "out_of_range")])
    if got != quote:
        raise AiError("INVALID_SPAN", [(field, "quote_mismatch")])


def sides(req, docs):
    return tuple(Side(topic_name(docs[p.noteId.lower()]), tuple(p.headingPath), p.quote) for p in (req.a, req.b))


def evidence_of(p, e) -> AnalogyEvidence:
    """대응 작성이 돌려준 근거(문단 quote 안의 위치) → 노트 기준 UTF-16 위치. 한 줄이고 quote 안의 원문 그대로가 아니면 출력 오류다."""
    start, end, text = e.start, e.end, e.text
    try:
        ok = (isinstance(start, int) and isinstance(end, int) and 0 <= start < end and p.startOffset + end <= p.endOffset
              and isinstance(text, str) and utf16_slice(p.quote, start, end) == text and "\n" not in text and "\r" not in text)
    except UnicodeDecodeError:
        ok = False
    if not ok:
        raise AiError("INVALID_MODEL_OUTPUT")
    return build(AnalogyEvidence, noteId=p.noteId, noteVersion=p.noteVersion, bodySha256=p.bodySha256,
                 startOffset=p.startOffset + start, endOffset=p.startOffset + end, quote=text)


# ---- 대응 작성 ----

@router.post("/analogy/mappings", response_model=AnalogyMappingResponse, operation_id="generateAnalogyMapping")
async def mappings(request: Request):
    t0, data, req, profile = await begin(request, AnalogyMappingRequest, "analogy-map")
    docs = check_pair(req)
    llm = request.app.state.analogy_map
    meter = meter_for(request, llm)

    def work():
        a, b = sides(req, docs)
        try:
            return mapping_service.write_card(meter.complete, a, b)
        except ValueError:                                  # 모델 출력에서 JSON 객체를 읽지 못했다 (모양만 어긋난 것은 status=none · invalid_format 으로 온다)
            raise AiError("INVALID_MODEL_OUTPUT")

    out = await run(request, profile, work)
    m = meta(profile, t0, llm.provider, meter.model)
    if out.card is None:
        if out.none_reason not in NONE_REASONS:
            raise AiError("INVALID_MODEL_OUTPUT")
        return reply(build(AnalogyMappingResponse, context=req.context, meta=m, status="none", card=None, noneReason=out.none_reason,
                           droppedItems=out.dropped_items, usage=usage_of(meter)))
    items = [build(AnalogyMappingItem, itemRef=f"m-{i}", aItem=it.a_item, bItem=it.b_item,
                   aEvidence=evidence_of(req.a, it.a_evidence), bEvidence=evidence_of(req.b, it.b_evidence))
             for i, it in enumerate(out.card.items, 1)]
    card = build(AnalogyCard, idea=out.card.idea, items=items, difference=out.card.difference)
    return reply(build(AnalogyMappingResponse, context=req.context, meta=m, status="card", card=card, noneReason=None,
                       droppedItems=out.dropped_items, usage=usage_of(meter)))


# ---- 검사 ----

def check_independence(model: str, provenance):
    """검사 모델은 대응을 쓴 모델과 달라야 한다. prompt 만 다른 것으로는 부족하다 (계약)."""
    for i, p in enumerate(provenance):
        if p.model == model:
            raise AiError("UNSUPPORTED_PROFILE", [(f"generationProvenance.{i}", "invalid")])


def check_card(req):
    """카드의 항목과 근거가 두 문단 구간 안의 원문 한 줄인가."""
    check_ids([it.itemRef for it in req.card.items], "card.items.itemRef")
    for i, it in enumerate(req.card.items):
        for side, p, e in (("a", req.a, it.aEvidence), ("b", req.b, it.bEvidence)):
            f = f"card.items.{i}.{side}Evidence"
            if e.noteId.lower() != p.noteId.lower():
                raise AiError("INVALID_REFERENCE", [(f"{f}.noteId", "invalid")])
            if e.noteVersion != p.noteVersion:
                raise AiError("INVALID_REFERENCE", [(f"{f}.noteVersion", "invalid")])
            if e.bodySha256 != p.bodySha256:
                raise AiError("INVALID_REFERENCE", [(f"{f}.bodySha256", "invalid")])
            if e.startOffset < p.startOffset or e.endOffset > p.endOffset:
                raise AiError("INVALID_SPAN", [(f, "out_of_range")])
            if "\n" in e.quote or "\r" in e.quote:
                raise AiError("INVALID_SPAN", [(f, "invalid")])
            _same_slice(p.quote, e.startOffset - p.startOffset, e.endOffset - p.startOffset, e.quote, f)


def verdict_of(outcome, reason):
    """검사 단계의 판정 하나 → (outcome, reason). 판정 값이 셋 밖이면 출력 오류다."""
    if outcome not in OUTCOMES or not isinstance(reason, str):
        raise AiError("INVALID_MODEL_OUTPUT")
    return outcome, (reason or NO_REASON)[:500]


@router.post("/verifications/analogies", response_model=AnalogyVerifyResponse, operation_id="verifyAnalogyMapping")
async def verify(request: Request):
    t0, data, req, profile = await begin(request, AnalogyVerifyRequest, "analogy-verify")
    docs = check_pair(req)
    check_card(req)
    llm = request.app.state.analogy_verify
    if llm is not None:                                     # 쓰지 않을 모델이면 부르기 전에 거절한다 (준비되지 않았으면 run 이 503)
        check_independence(llm.model, req.generationProvenance)
    meter = meter_for(request, llm)

    def work():
        a, b = sides(req, docs)

        def rel(p, e):
            return Evidence(e.startOffset - p.startOffset, e.endOffset - p.startOffset, e.quote)

        card = Card(req.card.idea, tuple(MappingItem(it.aItem, it.bItem, rel(req.a, it.aEvidence), rel(req.b, it.bEvidence))
                                         for it in req.card.items), req.card.difference)
        try:
            return verify_service.verify_card(meter.complete, a, b, card)
        except ValueError:                                  # 모델 출력이 깨졌다
            raise AiError("INVALID_MODEL_OUTPUT")

    out = await run(request, profile, work)
    check_independence(meter.model, req.generationProvenance)       # 제공자가 알려 준 실제 모델 id 로도 본다
    idea = verdict_of(out.idea_verdict, out.idea_reason)
    diff = verdict_of(out.difference_verdict, out.difference_reason)
    if len(out.item_verdicts) != len(req.card.items):
        raise AiError("INVALID_MODEL_OUTPUT")
    reasons = (*out.item_reasons, *[""] * len(out.item_verdicts))        # 이유가 모자라면 빈 글로 본다 (아래에서 기본 문구로 바꾼다)
    items = [verdict_of(v, r) for v, r in zip(out.item_verdicts, reasons)]
    outcomes = [idea[0], diff[0], *(o for o, _ in items)]
    overall = "fail" if "fail" in outcomes else "pass" if all(o == "pass" for o in outcomes) else "uncertain"
    if out.overall != overall:                              # 계약: 모두 pass 일 때만 pass, 하나라도 fail 이면 fail, 그 밖은 uncertain
        raise AiError("INVALID_MODEL_OUTPUT")
    return reply(build(
        AnalogyVerifyResponse, context=req.context, meta=meta(profile, t0, llm.provider, meter.model), overall=overall,
        ideaVerdict=build(AnalogyVerdict, outcome=idea[0], reason=idea[1]),
        differenceVerdict=build(AnalogyVerdict, outcome=diff[0], reason=diff[1]),
        itemVerdicts=[build(AnalogyItemVerdict, itemRef=it.itemRef, outcome=o, reason=r) for it, (o, r) in zip(req.card.items, items)],
        usage=usage_of(meter)))
