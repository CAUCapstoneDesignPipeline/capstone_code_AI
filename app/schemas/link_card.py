"""연결형 카드 만들기 operation 의 요청·응답 (계약 ai-openapi.yaml 의 AiLinkCard*, AiLinkCheckStamp).

  POST /link-cards/cards   generateLinkCard   LinkCardRequest / LinkCardResponse

BE 가 app/schemas 의 모델 스키마를 뽑아 갈 때 같은 이름이면 먼저 나온 클래스를 쓰므로, 이 모듈의 클래스는 이름이 모두 LinkCard 로 시작한다.
Context · ResponseMeta · ExternalKnowledgeItem 은 다른 모듈에서 가져다 쓰기만 한다.
"""

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from .common import Closed, Context, Sha256, Uuid, Version
from .external import ExternalKnowledgeItem
from .extract import ResponseMeta

LinkCardReason = Literal["no_new_knowledge", "conflict", "conclusion_too_short", "quote_a_mismatch", "quote_b_mismatch", "no_sources",
                         "off_topic", "one_sided", "no_new_info", "not_self_contained", "unsupported_sources", "check_unavailable", "same_as_note"]


def _short(n: int, low: int = 0):
    return Annotated[str, StringConstraints(min_length=low, max_length=n)]


class LinkCardSide(Closed):
    sentenceId: Uuid
    noteId: Uuid
    noteTitle: _short(200, 1)
    keyword: _short(100, 1)
    text: _short(600, 1)


class LinkCardRequest(Closed):
    context: Context
    profileVersion: Version
    a: LinkCardSide
    b: LinkCardSide


class LinkCardCheckStamp(Closed):
    provider: _short(80, 1)
    model: _short(120, 1)
    modelRevision: _short(120, 1)
    promptVersion: _short(80, 1)


class LinkCardUsage(Closed):
    """생성과 확인을 더한 사용량. 셀 수 없으면 이 객체를 응답에 넣지 않는다."""
    searches: Annotated[int, Field(ge=0, le=1)]
    inputTokens: Annotated[int, Field(ge=0)]
    outputTokens: Annotated[int, Field(ge=0)]


class LinkCardResponse(Closed):
    context: dict           # 요청 context 를 그대로 돌려준다 (§3.10)
    meta: ResponseMeta
    status: Literal["ready", "held", "known"]
    reasons: Annotated[list[LinkCardReason], Field(max_length=13)]
    newKeyword: _short(100)
    conclusion: _short(2000)
    fromA: _short(600)
    fromB: _short(600)
    sources: Annotated[list[ExternalKnowledgeItem], Field(max_length=3)]
    droppedSources: Annotated[int, Field(ge=0, le=10)]
    reach: Literal["derived", "extended", "hop"] | None
    warnings: Annotated[list[Literal["conclusion_may_be_wrong", "note_may_be_wrong"]], Field(max_length=2)]
    reason: _short(300)
    check: LinkCardCheckStamp | None
    fingerprint: Sha256
    basisHash: Sha256
    usage: LinkCardUsage | None = None


__all__ = ["LinkCardCheckStamp", "LinkCardReason", "LinkCardRequest", "LinkCardResponse", "LinkCardSide", "LinkCardUsage"]
