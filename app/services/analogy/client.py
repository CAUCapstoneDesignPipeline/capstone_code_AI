"""비슷한 개념 추천의 LLM 단계가 쓰는 글 → 글 호출. 구조화 출력 없이 프롬프트 하나를 보내고 모델이 쓴 글을 받는다 (JSON 은 단계마다 직접 뽑고 검사한다).

제공자 어댑터(app/services/llm)와 같은 규칙: 각 회사의 공식 SDK, SDK 자동 재시도 0, 자동 모델 fallback 없음, 오류는 LLMError(kind) 하나로 통일.
어댑터와 달리 토큰 사용량도 돌려준다(계약 응답의 usage).
호출한 글(프롬프트)과 받은 글은 로그에 남기지 않는다.

추론량(effort): 단계별 설정(AI_ANALOGY_<단계>_LLM_EFFORT, 기본 medium)을 세 제공자 모두에 넘긴다. 넘기지 않으면 제공자의 기본 생각량으로 돌아
호출 하나가 수십 초씩 걸린다.
  anthropic   messages.create(output_config={"effort": 값})
  openai      responses.create(reasoning={"effort": 값})
  google      GenerateContentConfig(thinking_config=ThinkingConfig(thinking_level=값의 대문자))
값은 그대로 넘기고 받아들일지는 제공자가 정한다. 제공자가 요청을 400 으로 거절하면(추론량을 받지 않는 모델, 그 제공자에 없는 값) 추론량 없이
한 번 더 보낸다. 그 호출이 되면 이 모델은 추론량을 받지 않는 것이므로 그 뒤로는 보내지 않고 경고를 한 번 남긴다(제공자와 모델 이름만).
400 은 모델이 글을 쓰기 전에 돌아오는 거절이라 다시 보내도 계약의 "재시도 없음"(실패한 생성을 되풀이하지 않는다)과 어긋나지 않는다.
출력 상한(max_output_tokens, 기본 16000)은 세 제공자 모두 생각에 쓴 토큰을 포함한다. 이 단계들의 답은 2천 토큰 안쪽이라 나머지가 생각의 몫이다.

시간 초과: SDK 의 시간 초과 예외와 HTTP 408·504 를 timeout 으로 분류한다(계약의 504 MODEL_TIMEOUT). google SDK 는 제한 시간을 서버에도
알리므로(X-Server-Timeout) 제한을 넘기면 서버가 504 DEADLINE_EXCEEDED 로 답한다.

동시 호출 상한: 한 요청이 문단마다 LLM 을 동시에 부르므로, 프로세스 전체에서 동시에 나가는 호출 수를 Meter 가 받는 자리(slots)로 묶는다.
자리를 기다리다 요청의 마감(deadline)을 넘기면 부르지 않고 LLMError("timeout") 이다 (요청 전체의 시간 초과와 같은 오류).
"""

import logging
import threading
import time
from dataclasses import dataclass

from app.services.llm import LLMConfig, LLMError

# LLMError.kind 가운데 그 호출의 모델 출력만 어긋난 것 (모델의 거절, 출력 한도 등으로 중간에 끊긴 답). 묶음 요청에서는 그 항목만 실패로 답한다.
# 나머지(timeout · rate_limit · auth · provider)는 제공자 쪽 문제라 요청 전체의 오류다
OUTPUT_ERRORS = ("invalid_output", "refusal")
TIMEOUT_STATUS = (408, 504)                     # HTTP 상태로 온 시간 초과 (요청 시간 초과, 게이트웨이·제공자 쪽 마감)

log = logging.getLogger("app.analogy")


class _BadRequest(LLMError):
    """제공자가 요청을 400 으로 거절했다. 추론량을 함께 보냈다면 그 매개변수 때문일 수 있다 (AnalogyLLM.complete 가 추론량 없이 다시 보낸다)."""

    def __init__(self):
        super().__init__("provider", "400")


def _status_error(status) -> LLMError:
    """HTTP 상태로 온 제공자 오류 → LLMError (한도·인증은 부르는 쪽이 먼저 가른다)."""
    if status in TIMEOUT_STATUS:
        return LLMError("timeout", f"{status}")
    return _BadRequest() if status == 400 else LLMError("provider", f"{status}")


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None        # 제공자가 알려 주지 않으면 None
    output_tokens: int | None
    model: str                      # 제공자가 알려 준 실제 모델 id (없으면 요청 모델)


class AnalogyLLM:
    """complete(prompt) → Completion. provider·model 은 설정의 값이다."""

    def __init__(self, config: LLMConfig, client=None, effort: str = "medium"):
        if client is None:
            client = _make_client(config)
        self.client, self.config, self.provider, self.model = client, config, config.provider, config.model
        self.effort = config.effort or effort
        self._send_effort = True                # 이 모델이 추론량을 받지 않는 것이 드러나면 False

    def complete(self, prompt: str) -> Completion:
        call = {"anthropic": self._anthropic, "openai": self._openai, "google": self._google}.get(self.provider)
        if call is None:
            raise ValueError(self.provider)
        if not self._send_effort:
            return call(prompt, None)
        try:
            return call(prompt, self.effort)
        except _BadRequest:
            done = call(prompt, None)           # 다시 400 이면 추론량 때문이 아니다. 그 오류가 그대로 올라간다
        if self._send_effort:
            self._send_effort = False
            log.warning("비슷한 개념 LLM %s · %s 가 추론량 %s 를 받지 않는다. 추론량 없이 부른다", self.provider, self.model, self.effort)
        return done

    def _anthropic(self, prompt: str, effort: str | None) -> Completion:
        import anthropic

        extra = {"output_config": {"effort": effort}} if effort else {}
        try:
            r = self.client.messages.create(model=self.model, max_tokens=self.config.max_output_tokens,
                                            messages=[{"role": "user", "content": prompt}], **extra)
        except anthropic.APITimeoutError as e:          # APIConnectionError 의 하위 클래스라 먼저 잡는다
            raise LLMError("timeout", str(e))
        except anthropic.RateLimitError as e:
            raise LLMError("rate_limit", str(e))
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise LLMError("auth", str(e))
        except anthropic.APIStatusError as e:
            raise _status_error(e.status_code)
        except anthropic.APIConnectionError as e:
            raise LLMError("provider", str(e))
        if r.stop_reason == "refusal":
            raise LLMError("refusal", f"category={getattr(getattr(r, 'stop_details', None), 'category', None)}")
        if r.stop_reason != "end_turn":                 # max_tokens 등
            raise LLMError("invalid_output", f"stop_reason={r.stop_reason}")
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return Completion(text, _count(r, "usage", "input_tokens"), _count(r, "usage", "output_tokens"),
                          getattr(r, "model", None) or self.model)

    def _openai(self, prompt: str, effort: str | None) -> Completion:
        import openai

        extra = {"reasoning": {"effort": effort}} if effort else {}
        try:
            r = self.client.responses.create(model=self.model, input=prompt, max_output_tokens=self.config.max_output_tokens, store=False,
                                             **extra)
        except openai.APITimeoutError as e:
            raise LLMError("timeout", str(e))
        except openai.RateLimitError as e:
            raise LLMError("rate_limit", str(e))
        except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
            raise LLMError("auth", str(e))
        except openai.APIStatusError as e:
            raise _status_error(e.status_code)
        except openai.APIConnectionError as e:
            raise LLMError("provider", str(e))
        if r.status != "completed":
            raise LLMError("invalid_output", f"status={r.status} {getattr(r.incomplete_details, 'reason', None) or ''}".strip())
        return Completion(r.output_text or "", _count(r, "usage", "input_tokens"), _count(r, "usage", "output_tokens"),
                          getattr(r, "model", None) or self.model)

    def _google(self, prompt: str, effort: str | None) -> Completion:
        from google.genai import errors, types

        timeouts, transports = _http_errors()
        extra = {"thinking_config": types.ThinkingConfig(thinking_level=effort.upper())} if effort else {}
        try:
            r = self.client.models.generate_content(
                model=self.model, contents=prompt,
                config=types.GenerateContentConfig(max_output_tokens=self.config.max_output_tokens,
                                                   automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True), **extra))
        except errors.APIError as e:
            if e.code == 429:
                raise LLMError("rate_limit", e.message or "")
            if e.code in (401, 403):
                raise LLMError("auth", e.message or "")
            if e.status == "DEADLINE_EXCEEDED":         # SDK 가 알린 제한 시간을 서버가 넘겼다 (보통 504)
                raise LLMError("timeout", f"{e.code}")
            raise _status_error(e.code)
        except timeouts as e:
            raise LLMError("timeout", str(e))
        except transports as e:
            raise LLMError("provider", str(e))
        if not r.candidates:
            raise LLMError("invalid_output", "no candidates (blocked?)")
        finish = r.candidates[0].finish_reason
        finish = getattr(finish, "value", str(finish))
        if finish != "STOP":
            raise LLMError("invalid_output", f"finish_reason={finish}")
        u = getattr(r, "usage_metadata", None)
        out = None if u is None else (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        return Completion(r.text or "", getattr(u, "prompt_token_count", None) if u is not None else None, out,
                          getattr(r, "model_version", None) or self.model)


def _http_errors() -> tuple[tuple, tuple]:
    """google SDK 가 쓰는 HTTP 클라이언트의 (시간 초과 예외들, 전송 예외들). SDK 는 httpx2 가 있으면 그것을 쓰기도 한다."""
    import httpx
    timeouts, transports = [httpx.TimeoutException], [httpx.TransportError]
    try:
        import httpx2
    except ImportError:
        pass
    else:
        timeouts.append(httpx2.TimeoutException)
        transports.append(httpx2.TransportError)
    return tuple(timeouts), tuple(transports)


def _count(response, holder: str, name: str) -> int | None:
    value = getattr(getattr(response, holder, None), name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _make_client(config: LLMConfig):
    """제공자 SDK 의 client. 키는 각 SDK 표준 환경 변수에서 읽는다."""
    if config.provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=config.api_key, max_retries=0, timeout=config.timeout)
    if config.provider == "openai":
        import openai
        return openai.OpenAI(api_key=config.api_key, max_retries=0, timeout=config.timeout)
    if config.provider == "google":
        from google import genai
        from google.genai import types
        return genai.Client(api_key=config.api_key, http_options=types.HttpOptions(
            timeout=int(config.timeout * 1000), retry_options=types.HttpRetryOptions(attempts=1)))
    raise ValueError(config.provider)


class Meter:
    """한 요청 안의 호출을 센다. 단계 함수에는 complete 만 넘기고, 요청 전체의 토큰 합과 실제 모델 id 는 여기서 읽는다.
    스레드 여러 개가 같은 Meter 로 부를 수 있다.

    slots 는 프로세스 전체가 함께 쓰는 동시 호출 자리(threading 세마포어)다. 호출마다 자리를 하나 잡고, deadline(time.monotonic 기준)까지
    자리가 나지 않으면 부르지 않는다. 오류로 끝난 호출은 토큰을 셀 수 없으므로 usage 를 내지 않는다."""

    def __init__(self, llm, slots=None, deadline: float | None = None):
        self._llm, self._lock = llm, threading.Lock()
        self._slots, self._deadline = slots, deadline
        self.calls = 0
        self.input_tokens = self.output_tokens = 0
        self.uncounted = False
        self.models: list[str] = []

    def _call(self, prompt: str) -> Completion:
        if self._slots is None:
            return self._llm.complete(prompt)
        wait = None if self._deadline is None else self._deadline - time.monotonic()
        if wait is not None and wait <= 0 or not self._slots.acquire(timeout=wait):
            raise LLMError("timeout", "no free analogy LLM slot before the request deadline")
        try:
            return self._llm.complete(prompt)
        finally:
            self._slots.release()

    def complete(self, prompt: str) -> str:
        try:
            c = self._call(prompt)
        except LLMError:
            with self._lock:
                self.uncounted = True
            raise
        with self._lock:
            self.calls += 1
            if c.input_tokens is None or c.output_tokens is None:
                self.uncounted = True
            else:
                self.input_tokens += c.input_tokens
                self.output_tokens += c.output_tokens
            if c.model and c.model not in self.models:
                self.models.append(c.model)
        return c.text

    @property
    def model(self) -> str:
        """제공자가 알려 준 실제 모델 id (호출이 없었거나 알려 주지 않았으면 설정의 모델)."""
        return self.models[0] if self.models else self._llm.model

    def usage(self) -> dict | None:
        """계약 응답의 usage. 셀 수 없는 호출이 있었거나 호출이 없었으면 None."""
        if self.uncounted or not self.calls:
            return None
        return {"inputTokens": self.input_tokens, "outputTokens": self.output_tokens}
