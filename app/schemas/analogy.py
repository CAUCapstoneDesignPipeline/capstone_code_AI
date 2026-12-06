"""비슷한 개념 추천 operation 의 요청·응답 (계약 ai-openapi.yaml 의 AiAnalogy*).

  POST /analogy/paragraphs        segmentNoteParagraphs     AnalogySegmentRequest / Response
  POST /analogy/hypotheses        generateAnalogHypotheses  AnalogyHypothesesRequest / Response
  POST /analogy/rankings          rankAnalogCandidates      AnalogyRankingsRequest / Response
  POST /analogy/mappings          generateAnalogyMapping    AnalogyMappingRequest / Response
  POST /verifications/analogies   verifyAnalogyMapping       AnalogyVerifyRequest / Response

BE 가 이 모델의 스키마를 뽑아 간다(deploy/gcp/ai_schema_export.py). 그 도구는 app/schemas 의 모듈을 이름순으로 읽고 같은 이름이면 처음 나온 클래스를 쓴다.
그래서 이 모듈에 정의하는 클래스는 모두 이름에 Analogy 가 들어가야 한다(BE 가 고정한 이름과 겹치면 그 이름의 출력이 바뀐다).
Context · NoteSnapshot · ResponseMeta · ModelStamp 는 다른 모듈에서 가져다 쓰기만 한다(가져온 클래스는 세지 않는다).
"""

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from .common import Closed, Context, EndOffset, NoteVersion, Offset, Ref, Sha256, Uuid, Version
from .extract import NoteSnapshot, ResponseMeta
from .reasoning import ModelStamp

HeadingPath = Annotated[list[Annotated[str, StringConstraints(min_length=1, max_length=200)]], Field(min_length=0, max_length=6)]
TopicName = Annotated[str, StringConstraints(min_length=1, max_length=50)]
ParagraphText = Annotated[str, StringConstraints(min_length=1, max_length=2000)]
Outcome = Literal["pass", "fail", "uncertain"]


class AnalogyUsage(Closed):
    """한 요청이 쓴 LLM 토큰 합. 셀 수 없으면 이 객체를 응답에 넣지 않는다."""
    inputTokens: Annotated[int, Field(ge=0)]
    outputTokens: Annotated[int, Field(ge=0)]


# ---- 문단 분할 ----

class AnalogySegmentRequest(Closed):
    context: Context
    profileVersion: Version
    note: NoteSnapshot


class AnalogyParagraph(Closed):
    ordinal: Annotated[int, Field(ge=0, le=399)]
    headingPath: HeadingPath
    headingOccurrence: Annotated[int, Field(ge=0, le=100000)]
    part: Annotated[int, Field(ge=0, le=399)]
    parts: Annotated[int, Field(ge=1, le=400)]
    startOffset: Offset
    endOffset: EndOffset
    quote: Annotated[str, StringConstraints(min_length=1, max_length=50000)]
    startLine: Annotated[int, Field(ge=1, le=50001)]
    endLine: Annotated[int, Field(ge=1, le=50001)]
    text: ParagraphText
    embeddingText: ParagraphText
    charCount: Annotated[int, Field(ge=80, le=2000)]


class AnalogyExcluded(Closed):
    short: Annotated[int, Field(ge=0, le=100000)]
    empty: Annotated[int, Field(ge=0, le=100000)]


class AnalogySegmentResponse(Closed):
    context: Context
    meta: ResponseMeta
    paragraphs: Annotated[list[AnalogyParagraph], Field(min_length=0, max_length=400)]
    excluded: AnalogyExcluded


# ---- 가상 대응 ----

class AnalogyQueryParagraph(Closed):
    paragraphId: Uuid
    headingPath: HeadingPath
    text: ParagraphText


class AnalogyHypothesesRequest(Closed):
    context: Context
    profileVersion: Version
    topicName: TopicName
    otherTopics: Annotated[list[TopicName], Field(min_length=0, max_length=30)]
    paragraphs: Annotated[list[AnalogyQueryParagraph], Field(min_length=1, max_length=8)]


class AnalogyAnalog(Closed):
    topic: TopicName
    text: Annotated[str, StringConstraints(min_length=1, max_length=1000)]


class AnalogyHypothesis(Closed):
    paragraphId: Uuid
    status: Literal["generated", "failed"]
    summary: Annotated[str, StringConstraints(min_length=0, max_length=600)]
    analogs: Annotated[list[AnalogyAnalog], Field(min_length=0, max_length=6)]


class AnalogyHypothesesResponse(Closed):
    context: Context
    meta: ResponseMeta
    hypotheses: Annotated[list[AnalogyHypothesis], Field(min_length=1, max_length=8)]
    usage: AnalogyUsage | None = None


# ---- 고르기 ----

class AnalogyCandidate(Closed):
    candidateId: Uuid
    topicName: TopicName
    headingPath: HeadingPath
    text: Annotated[str, StringConstraints(min_length=1, max_length=700)]


class AnalogyRankingQuery(Closed):
    paragraphId: Uuid
    headingPath: HeadingPath
    text: ParagraphText
    candidates: Annotated[list[AnalogyCandidate], Field(min_length=1, max_length=50)]


class AnalogyRankingsRequest(Closed):
    context: Context
    profileVersion: Version
    topicName: TopicName
    queries: Annotated[list[AnalogyRankingQuery], Field(min_length=1, max_length=8)]


class AnalogyRanking(Closed):
    paragraphId: Uuid
    status: Literal["ranked", "failed"]
    ranked: Annotated[list[Uuid], Field(min_length=0, max_length=10)]


class AnalogyRankingsResponse(Closed):
    context: Context
    meta: ResponseMeta
    rankings: Annotated[list[AnalogyRanking], Field(min_length=1, max_length=8)]
    usage: AnalogyUsage | None = None


# ---- 대응 작성 · 검사 ----

class AnalogyNoteParagraph(Closed):
    noteId: Uuid
    noteVersion: NoteVersion
    bodySha256: Sha256
    headingPath: HeadingPath
    startOffset: Offset
    endOffset: EndOffset
    quote: Annotated[str, StringConstraints(min_length=1, max_length=50000)]


class AnalogyEvidence(Closed):
    noteId: Uuid
    noteVersion: NoteVersion
    bodySha256: Sha256
    startOffset: Offset
    endOffset: EndOffset
    quote: Annotated[str, StringConstraints(min_length=1, max_length=1000)]


class AnalogyMappingItem(Closed):
    itemRef: Ref
    aItem: Annotated[str, StringConstraints(min_length=1, max_length=80)]
    bItem: Annotated[str, StringConstraints(min_length=1, max_length=80)]
    aEvidence: AnalogyEvidence
    bEvidence: AnalogyEvidence


class AnalogyCard(Closed):
    idea: Annotated[str, StringConstraints(min_length=1, max_length=300)]
    items: Annotated[list[AnalogyMappingItem], Field(min_length=2, max_length=3)]
    difference: Annotated[str, StringConstraints(min_length=1, max_length=500)]


class AnalogyMappingRequest(Closed):
    context: Context
    profileVersion: Version
    documents: Annotated[list[NoteSnapshot], Field(min_length=2, max_length=2)]
    a: AnalogyNoteParagraph
    b: AnalogyNoteParagraph


class AnalogyMappingResponse(Closed):
    context: Context
    meta: ResponseMeta
    status: Literal["card", "none"]
    card: AnalogyCard | None
    noneReason: Literal["declined", "invalid_format", "empty_idea", "empty_difference", "too_few_items"] | None
    droppedItems: Annotated[int, Field(ge=0, le=10)]
    usage: AnalogyUsage | None = None


class AnalogyVerdict(Closed):
    outcome: Outcome
    reason: Annotated[str, StringConstraints(min_length=1, max_length=500)]


class AnalogyItemVerdict(Closed):
    itemRef: Ref
    outcome: Outcome
    reason: Annotated[str, StringConstraints(min_length=1, max_length=500)]


class AnalogyVerifyRequest(Closed):
    context: Context
    profileVersion: Version
    documents: Annotated[list[NoteSnapshot], Field(min_length=2, max_length=2)]
    a: AnalogyNoteParagraph
    b: AnalogyNoteParagraph
    card: AnalogyCard
    generationProvenance: Annotated[list[ModelStamp], Field(min_length=1, max_length=8)]


class AnalogyVerifyResponse(Closed):
    context: Context
    meta: ResponseMeta
    overall: Outcome
    ideaVerdict: AnalogyVerdict
    differenceVerdict: AnalogyVerdict
    itemVerdicts: Annotated[list[AnalogyItemVerdict], Field(min_length=2, max_length=3)]
    usage: AnalogyUsage | None = None
