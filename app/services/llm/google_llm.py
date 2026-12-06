"""Google (Gemini). 구조화 출력: response_mime_type=application/json + response_json_schema.
SDK 자체 재시도는 끄고 (조용히 멈춘 것처럼 보이므로), 자동 함수 호출도 끈다."""

from . import LLMConfig, LLMError, LLMResult, parse_object, status_error, token_usage


class GoogleLLM:
    provider = "google"

    def __init__(self, config: LLMConfig, client=None):
        if client is None:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=config.api_key, http_options=types.HttpOptions(
                timeout=int(config.timeout * 1000), retry_options=types.HttpRetryOptions(attempts=1)))
        self.client, self.config, self.model = client, config, config.model

    def complete_json(self, system: str, user: str, schema: dict, name: str) -> LLMResult:
        import httpx
        from google.genai import errors, types

        try:
            response = self.client.models.generate_content(
                model=self.config.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_json_schema=schema,
                    max_output_tokens=self.config.max_output_tokens,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
            )
        except errors.APIError as e:
            if e.code == 429:
                raise LLMError("rate_limit", e.message or "")
            if e.code in (401, 403):
                raise LLMError("auth", e.message or "")
            raise LLMError("provider", f"{e.code}")
        except httpx.TimeoutException as e:
            raise LLMError("timeout", str(e))
        except httpx.TransportError as e:
            raise LLMError("provider", str(e))

        if not response.candidates:
            raise LLMError("invalid_output", "no candidates (blocked?)")
        finish = response.candidates[0].finish_reason
        finish = getattr(finish, "value", str(finish))
        if finish != "STOP":
            raise LLMError("invalid_output", f"finish_reason={finish}")
        return LLMResult(parse_object(response.text), self.provider, response.model_version or self.model)

    def complete_json_image(self, instruction: str, image: bytes, media_type: str, schema: dict, name: str) -> LLMResult:
        """이미지 한 장과 지시문을 보내고(이미지가 앞) 구조화 출력을 받는다. system_instruction 은 없다.
        추론량은 설정(config.effort)의 값을 thinking_level 로 그대로 넘기고(없으면 넘기지 않는다), 토큰 수는 usage 로 돌려준다.
        출력 토큰에는 생각 토큰(thoughts_token_count)을 더한다."""
        from google.genai import errors, types

        timeouts, transports = _http_errors()
        extra = {"thinking_config": types.ThinkingConfig(thinking_level=types.ThinkingLevel[self.config.effort.upper()])} if self.config.effort else {}
        try:
            response = self.client.models.generate_content(
                model=self.config.model,
                contents=[types.Part.from_bytes(data=image, mime_type=media_type), instruction],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=schema,
                    max_output_tokens=self.config.max_output_tokens,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    **extra,
                ),
            )
        except errors.APIError as e:
            if e.code == 429:
                raise LLMError("rate_limit", e.message or "")
            if e.code in (401, 403):
                raise LLMError("auth", e.message or "")
            if e.status == "DEADLINE_EXCEEDED":         # SDK 가 알린 제한 시간을 서버가 넘겼다 (보통 504)
                raise LLMError("timeout", f"{e.code}")
            raise status_error(e.code)
        except timeouts as e:
            raise LLMError("timeout", str(e))
        except transports as e:
            raise LLMError("provider", str(e))

        if not response.candidates:
            raise LLMError("invalid_output", "no candidates (blocked?)")
        finish = response.candidates[0].finish_reason
        finish = getattr(finish, "value", str(finish))
        if finish != "STOP":
            raise LLMError("invalid_output", f"finish_reason={finish}")
        meta = getattr(response, "usage_metadata", None)
        out = None if meta is None or getattr(meta, "candidates_token_count", None) is None else \
            meta.candidates_token_count + (getattr(meta, "thoughts_token_count", 0) or 0)
        return LLMResult(parse_object(response.text), self.provider, response.model_version or self.model,
                         token_usage(getattr(meta, "prompt_token_count", None), out))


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
