"""쪽 이미지 변환의 handwriting 길: 멀티모달 LLM 을 한 번 불러 쪽의 Markdown 과 읽지 못한 곳을 받고, 출력을 계약대로 검사한다 (profile conversion-handwriting-llm-1).

요청은 실험에서 잰 조합과 같다: 지시문(prompts.HANDWRITING_PROMPT)과 이미지 한 장을 한 사용자 메시지로, 응답 스키마(prompts.HANDWRITING_SCHEMA)와 설정한 추론량으로 보낸다.
쪽 번호와 context 의 값은 지시문에 넣지 않는다. 호출은 한 번이고 다른 모델로 물러나지 않는다 (재시도는 BE).
이미지·지시문·모델 응답·markdown 은 로그에 남기지 않는다.

출력 검사 (실패하면 AiError)
  모양이 스키마와 다름(칸이 모자라거나 더 있음, 글이 아님), lone surrogate, \n · \t 밖의 C0 제어 문자  INVALID_MODEL_OUTPUT
  markdown 이 NFC 로 맞춘 뒤 50,000자(코드 포인트)를 넘음, unreadable 이 200개를 넘음  OUTPUT_LIMIT_EXCEEDED (자르지 않는다)
  unreadable 의 수가 markdown 의 [읽지 못함] 수와 달라도 오류가 아니다 (모델이 낸 대로 싣는다)
  reason 은 40자, hint 는 200자를 넘으면 잘라 싣는다
"""

import os
import re
import unicodedata
from dataclasses import dataclass

from app.core.errors import AiError
from app.services.llm import PROVIDERS, LLMConfig, make_llm

from .image import PageImage
from .prompts import HANDWRITING_PROMPT, HANDWRITING_PROMPT_VERSION, HANDWRITING_SCHEMA

ROUTE = "handwriting"
PROFILE_ID = "conversion-handwriting-llm-1"
PREPROCESSING = "page-image-1"
SCHEMA_NAME = "conversion"             # openai 구조화 출력의 이름. 실험(experiments/ocr/engines.py)과 같다
MAX_MARKDOWN = 50000
MAX_UNREADABLE = 200
MAX_REASON, MAX_HINT = 40, 200
NO_REASON = "이유 없음"                  # 모델이 이유를 비워 보냈을 때 (계약의 reason 은 비울 수 없다)
EFFORTS = ("low", "medium", "high")    # release manifest 가 받는 값
ENV_PREFIX = "AI_CONVERSION_HANDWRITING_LLM_"
KEY_ENV = {"anthropic": ("ANTHROPIC_API_KEY",), "openai": ("OPENAI_API_KEY",), "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY")}


@dataclass(frozen=True)
class PageResult:
    markdown: str
    unreadable: tuple[tuple[str, str], ...]     # (reason, hint)
    usage: dict | None                          # {"input_tokens", "output_tokens"} 또는 셀 수 없으면 None
    provider: str
    model: str                                  # 제공자가 알려 준 실제 모델 id


class PageConverter:
    """llm 은 complete_json_image 를 가진 제공자 어댑터(app.services.llm)이고 provider · model · config.effort 를 갖는다."""

    def __init__(self, llm):
        self.llm = llm

    @property
    def engine_revision(self) -> str:
        """길, 모델, 추론량, 지시문 판 가운데 하나라도 바뀌면 달라지는 문자열 (계약 engineRevision: [A-Za-z0-9._:@+-], 120자 이하)."""
        model = re.sub(r"[^A-Za-z0-9._:@+-]", "_", self.llm.model)
        effort = re.sub(r"[^A-Za-z0-9._:@+-]", "_", self.llm.config.effort or "default")
        head, tail = f"{ROUTE}:", f":{effort}:{HANDWRITING_PROMPT_VERSION}"
        return head + model[:120 - len(head) - len(tail)] + tail

    def convert(self, image: PageImage) -> PageResult:
        result = self.llm.complete_json_image(HANDWRITING_PROMPT, image.data, image.media_type, HANDWRITING_SCHEMA, SCHEMA_NAME)
        markdown, unreadable = read_output(result.data)
        return PageResult(markdown, unreadable, result.usage, result.provider, result.model)


_UNUSABLE = re.compile("[\ud800-\udfff\x00-\x08\x0b-\x1f]")      # lone surrogate 와 \n · \t 밖의 C0 제어 문자


def unusable(text: str) -> bool:
    return _UNUSABLE.search(text) is not None


def read_output(data) -> tuple[str, tuple[tuple[str, str], ...]]:
    """모델의 JSON 객체 → (NFC 로 맞춘 markdown, unreadable). 스키마와 다르면 INVALID_MODEL_OUTPUT, 상한을 넘으면 OUTPUT_LIMIT_EXCEEDED."""
    if not isinstance(data, dict) or set(data) != {"markdown", "unreadable"} or not isinstance(data["markdown"], str) \
            or not isinstance(data["unreadable"], list):
        raise AiError("INVALID_MODEL_OUTPUT")
    items = data["unreadable"]
    for item in items:
        if not isinstance(item, dict) or set(item) != {"reason", "hint"} or not all(isinstance(item[k], str) for k in item):
            raise AiError("INVALID_MODEL_OUTPUT")
    if unusable(data["markdown"]) or any(unusable(item[k]) for item in items for k in item):
        raise AiError("INVALID_MODEL_OUTPUT")
    markdown = unicodedata.normalize("NFC", data["markdown"])
    if len(markdown) > MAX_MARKDOWN or len(items) > MAX_UNREADABLE:
        raise AiError("OUTPUT_LIMIT_EXCEEDED")
    rows = []
    for item in items:
        reason = unicodedata.normalize("NFC", item["reason"])
        hint = unicodedata.normalize("NFC", item["hint"])
        rows.append(((reason if reason.strip() else NO_REASON)[:MAX_REASON], hint[:MAX_HINT]))
    return markdown, tuple(rows)


def converter_from_env(environ=None) -> PageConverter:
    """AI_CONVERSION_HANDWRITING_LLM_PROVIDER · _MODEL (둘 다 있어야 한다) · _EFFORT (기본 medium) 와 제공자의 API 키로 만든다. 모자라면 ValueError.

    다른 역할의 설정(AI_LLM_*)이나 코드의 기본 모델로 물러나지 않는다: 이 길은 실험에서 잰 모델과 지시문의 짝으로만 쓴다 (docs/eval/handwriting-conversion.md).
    제한 시간은 다른 LLM 역할과 같은 AI_LLM_TIMEOUT_SECONDS (기본 90초)다.
    """
    env = (environ if environ is not None else os.environ).get
    provider = (env(ENV_PREFIX + "PROVIDER") or "").strip().lower()
    model = (env(ENV_PREFIX + "MODEL") or "").strip()
    effort = (env(ENV_PREFIX + "EFFORT") or "medium").strip().lower()
    if not provider or not model:
        raise ValueError(f"쪽 변환 LLM 의 제공자와 모델이 없다 ({ENV_PREFIX}PROVIDER, {ENV_PREFIX}MODEL)")
    if provider not in PROVIDERS:
        raise ValueError(f"알 수 없는 쪽 변환 LLM 제공자 {provider!r}. {', '.join(PROVIDERS)} 중 하나")
    if effort not in EFFORTS:
        raise ValueError(f"쪽 변환 LLM 의 추론량은 {', '.join(EFFORTS)} 중 하나")
    key = next((env(name) for name in KEY_ENV[provider] if env(name)), None)
    if not key:
        raise ValueError(f"쪽 변환 LLM 제공자 {provider} 의 API 키가 없다 ({' 또는 '.join(KEY_ENV[provider])})")
    if provider == "google":
        from google.genai import types
        if effort.upper() not in types.ThinkingLevel.__members__:
            raise ValueError(f"google 이 받지 않는 추론량 {effort}")
    return PageConverter(make_llm(LLMConfig(provider, model, float(env("AI_LLM_TIMEOUT_SECONDS") or "90"), effort=effort, api_key=key)))
