"""알림 후보 쌍의 다른 뜻 판정 (profile reminder-sense-decisions-1, 계약 ai-api.md "decideReminderSenses").

한 요청의 쌍 전부를 OpenAI Decisions 요청 하나로 묻는다. 입력 글은 쌍마다의 세 줄 블록(KEYWORD, CURRENT NOTE, EARLIER NOTE)을 쌍의 순서대로
빈 줄 하나로 이은 것이고, 질문은 쌍마다 sense·explains 둘을 같은 순서로 이은 것이다 (쌍이 n 개면 2n 개).

입력 글의 모양과 질문 문구의 정본은 이 모듈이다. 실험(experiments/reminder/sense.py · sense_batch.py · items.py)이 여기의 것을 가져다 쓰므로
실험이 보낸 요청과 서버가 보내는 요청은 글자 그대로 같다. 문구나 블록의 모양을 한 글자라도 바꾸면 PROMPT_VERSION 과 profile id 를 함께 올린다
(확률이 문구에 민감해 BE 의 문턱 sense.decision.min_sense · min_explains 를 다시 재야 한다).
호출은 키워드 추출의 Decisions 판정과 같은 create_answers 를 쓰고 확률 읽기도 같다 (거절이면 0).
"""

import math
import os
from dataclasses import dataclass

PROFILE_ID = "reminder-sense-decisions-1"
PROMPT_VERSION = "reminder-sense-1"
PREPROCESSING = "reminder-sense-input-1"
MODEL_ENV = "AI_DECISIONS_MODEL"
SENTENCE_LIMIT = 600
MAX_PAIRS = 40                          # 한 요청의 쌍 수 상한 (계약). 질문은 80개로 Decisions 한도 400개 안이다
SEPARATOR = "\n\n"
# 요청 하나의 지연은 측정에서 중앙값 0.38초, 가장 긴 것 0.81초였다. 전체 처리 30초 안에 끝나야 하므로 SDK 가 안에서 다시 부르지 않고
# (제공자 한도를 기다리다 30초를 넘기지 않게. 다시 부르는 것은 BE 가 한다) 한 번의 시간 제한을 25초로 둔다
CLIENT_TIMEOUT_S = 25.0
CLIENT_RETRIES = 0

SENSE_QUESTION = (
    'In the study-note excerpt above, decide whether the keyword "{k}" refers to the SAME concept in the CURRENT NOTE sentence and in the EARLIER NOTE sentence. '
    'TRUE only if both use it as the same technical notion, so that the earlier sentence would help a student recall what the keyword means in the current sentence. '
    'FALSE if the two notes use the word for different notions that merely share the name (for example "정규화" in a database course vs. in statistics, '
    'or "프로세스" as an OS execution unit vs. a development procedure), if one of them uses it as an ordinary word rather than the technical term, '
    'or if the earlier sentence is not actually about that concept.')
EXPLAINS_QUESTION = (
    'In the study-note excerpt above, decide whether the EARLIER NOTE sentence itself explains the keyword "{k}". '
    'TRUE only if that sentence states its definition, what it does, how it works, why it is used, or one of its properties, '
    'so that a student who reads only that sentence would recall what it is. '
    'FALSE if the sentence only names it, lists it among other items, is a heading or a source line, or mentions it in passing while explaining something else.')
QUESTION_NAMES = ("sense", "explains")
QUESTION_TEMPLATES = (SENSE_QUESTION, EXPLAINS_QUESTION)


def clip(sentence: str) -> str:
    """줄바꿈을 공백으로 바꾸고 600자에서 자른다. 서버는 줄바꿈이 든 문장과 600자를 넘는 문장을 400 으로 거절하므로 서버에서는 늘 그대로다."""
    return sentence.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")[:SENTENCE_LIMIT]


@dataclass(frozen=True)
class Side:
    """쌍의 한쪽: 그 노트의 최상위 주제 이름, 제목, 문장 하나."""
    topic: str
    title: str
    sentence: str


@dataclass(frozen=True)
class Pair:
    keyword: str
    current: Side
    earlier: Side


def block(pair: Pair) -> str:
    """쌍 하나의 세 줄."""
    c, e = pair.current, pair.earlier
    return (f"KEYWORD: {pair.keyword}\n"
            f"CURRENT NOTE ({c.topic} / {c.title}): {clip(c.sentence)}\n"
            f"EARLIER NOTE ({e.topic} / {e.title}): {clip(e.sentence)}")


def questions_for(keyword: str) -> list[dict]:
    """쌍 하나의 질문 둘 (sense, explains 차례)."""
    return [{"type": "predicate", "instructions": t.format(k=keyword)} for t in QUESTION_TEMPLATES]


def batch_input(pairs: list[Pair]) -> str:
    return SEPARATOR.join(block(p) for p in pairs)


def batch_questions(pairs: list[Pair]) -> list[dict]:
    return [q for p in pairs for q in questions_for(p.keyword)]


def read_probability(answer) -> float:
    """키워드 추출의 Decisions 판정(concepts.judge)과 같다: 거절이면 0.0, 아니면 predicate 의 확률."""
    from app.services.concepts.judge import _criteria_probability
    return 0.0 if answer.type == "refusal" else float(_criteria_probability(answer))


def usage_of(response) -> dict | None:
    """응답에 토큰 사용량이 있으면 {"input", "output"} (있는 것만), 없으면 None."""
    u = getattr(response, "usage", None)
    if u is None:
        return None
    d = u if isinstance(u, dict) else (u.model_dump() if hasattr(u, "model_dump") else vars(u))
    out = {}
    for name, names in (("input", ("input_tokens", "prompt_tokens")), ("output", ("output_tokens", "completion_tokens"))):
        v = next((d[n] for n in names if isinstance(d.get(n), int) and not isinstance(d.get(n), bool)), None)
        if v is not None:
            out[name] = v
    return out or None


class _Tap:
    """client.decisions.create 의 응답을 받아 둔다 (create_answers 는 answers 만 돌려준다). 요청마다 새로 만든다."""

    def __init__(self, client):
        self._client, self.response = client, None
        self.decisions = self

    def create(self, **kwargs):
        self.response = self._client.decisions.create(**kwargs)
        return self.response


@dataclass(frozen=True)
class SenseResult:
    probabilities: list[tuple[float, float]]      # 쌍마다 (sense, explains), 요청의 쌍 순서
    model: str                                    # 제공자가 알려 준 모델 id (없으면 요청한 모델)
    usage: dict | None                            # {"input_tokens", "output_tokens"}. 둘 다 셀 수 있을 때만


class SenseJudge:
    """쌍 묶음 → 쌍마다 두 확률. client 는 openai.OpenAI 처럼 decisions.create 가 있는 것."""

    provider = "openai"

    def __init__(self, client, model: str):
        self.client, self.model = client, model

    def decide(self, pairs: list[Pair]) -> SenseResult:
        """Decisions 요청 하나. 제공자 오류·답의 수가 질문의 수와 다름·확률을 읽지 못함은 LLMError."""
        from app.services.concepts.judge import create_answers
        from app.services.llm import LLMError
        tap = _Tap(self.client)
        answers = create_answers(tap, self.model, batch_input(pairs), batch_questions(pairs))
        try:
            probs = [read_probability(a) for a in answers]
        except (TypeError, ValueError, AttributeError) as e:
            raise LLMError("invalid_output", type(e).__name__) from e
        if not all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs):
            raise LLMError("invalid_output", "probability out of range")
        n = len(QUESTION_NAMES)
        returned = getattr(tap.response, "model", None)
        tokens = usage_of(tap.response)
        usage = {"input_tokens": tokens["input"], "output_tokens": tokens["output"]} if tokens and len(tokens) == 2 else None
        return SenseResult([tuple(probs[i:i + n]) for i in range(0, len(probs), n)],
                           returned if isinstance(returned, str) and returned else self.model, usage)


def judge_from_env(environ=None) -> SenseJudge:
    """OPENAI_API_KEY 와 AI_DECISIONS_MODEL (없으면 키워드 추출의 Decisions 기본 모델)로 만든다. 키가 없으면 ValueError.
    키워드 추출의 Decisions 판정(AI_DECISIONS_JUDGE)과 클라이언트를 같이 쓰지 않는다: 이 경로의 시간 제한과 재시도는 따로다."""
    env = os.environ if environ is None else environ
    key = env.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY 가 없다")
    import openai

    from app.services.concepts.judge import DEFAULT_MODEL
    client = openai.OpenAI(api_key=key, max_retries=CLIENT_RETRIES, timeout=CLIENT_TIMEOUT_S)
    return SenseJudge(client, env.get(MODEL_ENV) or DEFAULT_MODEL)
