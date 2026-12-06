"""쪽 이미지 변환 operation 의 요청·응답 (계약 ai-openapi.yaml 의 AiConversionPage* · AiConversionUnreadable · AiConversionUsage).

  POST /conversions/pages   convertPageImage   AiConversionPageRequest / AiConversionPageResponse

BE 가 이 모델의 스키마를 뽑아 간다(deploy/gcp/ai_schema_export.py). 그 도구는 app/schemas 의 모듈을 이름순으로 읽고 같은 이름이면 처음 나온 클래스를 쓴다.
그래서 이 모듈에 정의하는 클래스는 모두 이름이 AiConversion 으로 시작한다(BE 가 고정한 이름과 겹치면 그 이름의 출력이 바뀐다).
ResponseMeta 는 다른 모듈에서 가져다 쓰기만 한다(가져온 클래스는 세지 않는다). 다른 operation 의 Context(사용자 id 가 든다)는 쓰지 않는다.
"""

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from .common import Closed, Uuid
from .extract import ResponseMeta


class AiConversionPageContext(Closed):
    """추적용 id. 모두 BE 가 발급한 불투명 UUID 이고 AI 는 이 값으로 파일·사용자·작업을 찾지 않는다."""
    jobId: Uuid
    attemptId: Uuid
    pageCallId: Uuid
    page: Annotated[int, Field(ge=1, le=60)]


class AiConversionPageImage(Closed):
    """쪽 하나를 그린 이미지. data 는 이미지 바이트의 표준 base64 (4 MiB 의 base64 길이가 5,592,408자)."""
    mediaType: Literal["image/png", "image/jpeg"]
    data: Annotated[str, StringConstraints(min_length=1, max_length=5592408, pattern=r"^[A-Za-z0-9+/]+={0,2}$")]


class AiConversionPageRequest(Closed):
    context: AiConversionPageContext
    route: Literal["handwriting"]
    image: AiConversionPageImage


class AiConversionUnreadable(Closed):
    """읽지 못한 곳 하나. markdown 안의 [읽지 못함] 표시 하나에 대응하며 위치(좌표)는 없다."""
    reason: Annotated[str, StringConstraints(min_length=1, max_length=40)]
    hint: Annotated[str, StringConstraints(min_length=0, max_length=200)]


class AiConversionUsage(Closed):
    """이 요청이 쓴 LLM 토큰. 출력에는 모델의 생각 토큰이 들어 있을 수 있다. 셀 수 없으면 응답에 이 객체를 넣지 않는다."""
    inputTokens: Annotated[int, Field(ge=0)]
    outputTokens: Annotated[int, Field(ge=0)]


class AiConversionPageResponse(Closed):
    context: AiConversionPageContext
    route: Literal["handwriting"]
    meta: ResponseMeta
    engineRevision: Annotated[str, StringConstraints(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9._:@+-]+$")]
    markdown: Annotated[str, StringConstraints(min_length=0, max_length=50000)]
    unreadable: Annotated[list[AiConversionUnreadable], Field(min_length=0, max_length=200)]
    usage: AiConversionUsage | None = None
