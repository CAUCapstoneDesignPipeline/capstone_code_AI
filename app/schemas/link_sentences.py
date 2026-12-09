"""연결형 카드의 개념 문장 뽑기와 쌍 선별 요청·응답 (계약 ai-openapi.yaml 의 AiLinkSentences* · AiLinkScreen*).

  POST /link-cards/sentences         extractLinkSentences  LinkSentencesRequest / Response
  POST /link-cards/pair-screenings   screenLinkPairs       LinkScreenRequest / Response

BE 가 이 모델의 스키마를 뽑아 간다(deploy/gcp/ai_schema_export.py). 그 도구는 app/schemas 의 모듈을 이름순으로 읽고 같은 이름이면 처음 나온 클래스를 쓴다.
그래서 이 모듈의 클래스는 모두 이름이 LinkSentence 나 LinkScreen 으로 시작한다(BE 가 고정한 이름이나 카드 만들기 모듈의 이름과 겹치지 않게).
Context · NoteSnapshot · ResponseMeta 는 다른 모듈에서 가져다 쓰기만 한다.
"""

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from .common import Closed, Context, EndOffset, Offset, Uuid, Version
from .extract import NoteSnapshot, ResponseMeta

Name = Annotated[str, StringConstraints(min_length=1, max_length=100)]


# ---- 개념 문장 뽑기 ----

class LinkSentencesRequest(Closed):
    context: Context
    profileVersion: Version
    note: NoteSnapshot


class LinkSentence(Closed):
    ordinal: Annotated[int, Field(ge=0, le=399)]
    keyword: Name
    aliases: Annotated[list[Name], Field(max_length=10)]
    text: Annotated[str, StringConstraints(min_length=20, max_length=300)]
    startOffset: Offset
    endOffset: EndOffset
    quote: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    confidence: Annotated[float, Field(ge=0, le=1)]
    terms: Annotated[list[Annotated[str, StringConstraints(min_length=3, max_length=100)]], Field(max_length=80)]


class LinkSentencesExcluded(Closed):
    unreadable: Annotated[int, Field(ge=0)]


class LinkSentencesResponse(Closed):
    context: Context
    meta: ResponseMeta
    sentences: Annotated[list[LinkSentence], Field(max_length=400)]
    excluded: LinkSentencesExcluded


# ---- 쌍 선별 ----

class LinkScreenSide(Closed):
    keyword: Name
    text: Annotated[str, StringConstraints(min_length=1, max_length=600)]


class LinkScreenPair(Closed):
    pairId: Uuid
    a: LinkScreenSide
    b: LinkScreenSide


class LinkScreenRequest(Closed):
    context: Context
    profileVersion: Version
    pairs: Annotated[list[LinkScreenPair], Field(min_length=1, max_length=90)]


class LinkScreenResult(Closed):
    pairId: Uuid
    label: Literal["useful", "vague", "redundant", "unrelated", "unusable", "unsure"]
    conclusion: Annotated[str, StringConstraints(max_length=500)]


class LinkScreenUsage(Closed):
    """한 요청이 쓴 LLM 토큰 합. 셀 수 없으면 이 객체를 응답에 넣지 않는다."""
    inputTokens: Annotated[int, Field(ge=0)]
    outputTokens: Annotated[int, Field(ge=0)]


class LinkScreenResponse(Closed):
    context: Context
    meta: ResponseMeta
    results: Annotated[list[LinkScreenResult], Field(min_length=1, max_length=90)]
    usage: LinkScreenUsage | None = None
