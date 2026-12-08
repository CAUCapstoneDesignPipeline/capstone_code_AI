"""알림 후보 쌍의 다른 뜻 판정 operation 의 요청·응답 (계약 ai-openapi.yaml 의 AiReminderSense*).

  POST /reminder/sense-decisions   decideReminderSenses   AiReminderSenseRequest / AiReminderSenseResponse

BE 가 이 모델의 스키마를 뽑아 간다. 그 도구는 app/schemas 의 모듈을 이름순으로 읽고 같은 이름이면 처음 나온 클래스를 쓴다.
그래서 이 모듈에 정의하는 클래스는 모두 이름이 AiReminderSense 로 시작한다. ResponseMeta 는 다른 모듈에서 가져다 쓰기만 한다.
다른 operation 의 Context(사용자 id 가 든다)는 쓰지 않는다.
"""

from typing import Annotated

from pydantic import Field, StringConstraints

from .common import Closed, Uuid
from .extract import ResponseMeta

_Text = Annotated[str, StringConstraints(min_length=1, max_length=400, pattern=r"^[^\r\n]*$")]
_Sentence = Annotated[str, StringConstraints(min_length=1, max_length=600, pattern=r"^[^\r\n]*$")]
_Probability = Annotated[float, Field(ge=0, le=1)]


class AiReminderSenseContext(Closed):
    """추적용 id. 모두 BE 가 발급한 불투명 UUID 이고 AI 는 이 값으로 사용자·노트·작업을 찾지 않는다."""
    runId: Uuid
    attemptId: Uuid
    callId: Uuid


class AiReminderSenseNote(Closed):
    """쌍의 한쪽: 최상위 주제 이름, 제목, 문장 하나. 줄바꿈은 BE 가 공백으로 바꿔 보내고 문장은 600자(코드 포인트)까지다."""
    topicName: _Text
    title: _Text
    sentence: _Sentence


class AiReminderSensePair(Closed):
    pairId: Uuid
    keyword: _Text
    current: AiReminderSenseNote
    earlier: AiReminderSenseNote


class AiReminderSenseRequest(Closed):
    context: AiReminderSenseContext
    pairs: Annotated[list[AiReminderSensePair], Field(min_length=1, max_length=40)]


class AiReminderSenseDecision(Closed):
    pairId: Uuid
    sense: _Probability
    explains: _Probability


class AiReminderSenseUsage(Closed):
    """이 요청이 쓴 제공자 토큰의 합. 셀 수 없으면 응답에 이 객체를 넣지 않는다."""
    inputTokens: Annotated[int, Field(ge=0)]
    outputTokens: Annotated[int, Field(ge=0)]


class AiReminderSenseResponse(Closed):
    context: AiReminderSenseContext
    meta: ResponseMeta
    decisions: Annotated[list[AiReminderSenseDecision], Field(min_length=1, max_length=40)]
    usage: AiReminderSenseUsage | None = None
