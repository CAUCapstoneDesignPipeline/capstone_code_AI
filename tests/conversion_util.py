"""쪽 이미지 변환 시험의 공용 도우미: 지어낸 PNG·JPEG, 가짜 이미지 LLM, 요청 만들기. 쪽 내용은 모두 지어낸 것이다."""

import base64
import hashlib
import json
import struct
import threading
import time
import uuid
import zlib
from pathlib import Path
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.llm import LLMConfig, LLMError, LLMResult

TEXT = '{"markdown": "글"}'
TOKEN = "t"
PATH = "/internal/v1/conversions/pages"
PROFILE = "conversion-handwriting-llm-1"
IDS = {"jobId": "00000000-0000-4000-8000-000000000201", "attemptId": "00000000-0000-4000-8000-000000000202",
       "pageCallId": "00000000-0000-4000-8000-000000000203"}
# 32x16 JPEG (baseline, 진행형). 지어낸 흰 이미지
JPEG_BASELINE = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAQACADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD9RaKKKACiiigD/9k=")
JPEG_PROGRESSIVE = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wgARCAAQACADASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAj/xAAUAQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIQAxAAAAGogAf/xAAUEAEAAAAAAAAAAAAAAAAAAAAw/9oACAEBAAEFAg//xAAUEQEAAAAAAAAAAAAAAAAAAAAQ/9oACAEDAQE/AT//xAAUEQEAAAAAAAAAAAAAAAAAAAAQ/9oACAECAQE/AT//xAAUEAEAAAAAAAAAAAAAAAAAAAAw/9oACAEBAAY/Ag//xAAUEAEAAAAAAAAAAAAAAAAAAAAw/9oACAEBAAE/IQ//2gAMAwEAAgADAAAAEPPP/8QAFBEBAAAAAAAAAAAAAAAAAAAAEP/aAAgBAwEBPxA//8QAFBEBAAAAAAAAAAAAAAAAAAAAEP/aAAgBAgEBPxA//8QAFBABAAAAAAAAAAAAAAAAAAAAMP/aAAgBAQABPxAP/9k=")


class Client:
    """client.<a>.<b>(**kw) 호출을 기록하고 정해 둔 응답(또는 예외)을 돌려준다."""

    def __init__(self, path, response):
        self.calls, self._path, self._response = [], path, response

    def __getattr__(self, name):
        if name == self._path[0]:
            return Client._Step(self, self._path[1:])
        raise AttributeError(name)

    class _Step:
        def __init__(self, root, rest):
            self._root, self._rest = root, rest

        def __getattr__(self, name):
            if self._rest and name == self._rest[0]:
                return self._root._call
            raise AttributeError(name)

    def _call(self, **kw):
        self.calls.append(kw)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def anthropic_reply(text=TEXT, stop="end_turn", usage=NS(input_tokens=3412, output_tokens=3431)):
    return NS(stop_reason=stop, content=[NS(type="thinking", text="생각"), NS(type="text", text=text)], model="claude-x", usage=usage)


def openai_reply(text=TEXT, status="completed", usage=NS(input_tokens=3412, output_tokens=3431)):
    return NS(status=status, output_text=text, incomplete_details=NS(reason="max_output_tokens"), model="gpt-x", usage=usage)


def google_reply(text=TEXT, finish="STOP", meta=NS(prompt_token_count=3412, candidates_token_count=31, thoughts_token_count=3400)):
    return NS(candidates=[NS(finish_reason=NS(value=finish))], text=text, model_version="gemini-x", usage_metadata=meta)




def chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png(width: int = 32, height: int = 16, color: int = 2, depth: int = 8, interlace: int = 0, raw: bytes | None = None, idat: bytes | None = None,
        plte: bool = True, end: bool = True) -> bytes:
    """지어낸 PNG (흰 바탕). raw 로 압축 전 바이트를, idat 로 압축한 바이트를 직접 줄 수 있다."""
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    if raw is None:
        raw = b"".join(b"\x00" + b"\xff" * (-(-w * channels * depth // 8)) for w, h in rows(width, height, interlace) for _ in range(h))
    body = idat if idat is not None else zlib.compress(raw, 1)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, interlace))
    if color == 3 and plte:
        out += chunk(b"PLTE", b"\xff\xff\xff" * 2)
    out += chunk(b"IDAT", body)
    return out + (chunk(b"IEND", b"") if end else b"")


def rows(width: int, height: int, interlace: int):
    """(그 줄의 너비, 줄 수) 목록. interlace 가 1 이면 Adam7 의 일곱 번에 나누어 그린다."""
    if not interlace:
        return [(width, height)]
    out = []
    for x0, y0, dx, dy in ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)):
        w = len(range(x0, width, dx))
        h = len(range(y0, height, dy))
        if w and h:
            out.append((w, h))
    return out


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def page_png(width: int = 64, height: int = 48) -> bytes:
    return png(width, height)


UNSET = object()


class FakeImageLLM:
    """app.state.conversion_handwriting 가 감싸는 가짜 제공자 어댑터: complete_json_image(...) → LLMResult.
    reply 는 모델의 JSON 객체(dict), 예외, 또는 호출 정보를 받는 함수다."""

    def __init__(self, reply=UNSET, provider="google", model="fake-model", usage=(3412, 3431), effort="medium", reported_model=None, delay=0.0):
        self.reply = {"markdown": "# 큐\n\n큐는 FIFO 순서를 따른다.", "unreadable": []} if reply is UNSET else reply
        self.provider, self.model, self.config = provider, model, LLMConfig(provider, model, effort=effort)
        self.usage = None if usage is None else {"input_tokens": usage[0], "output_tokens": usage[1]}
        self.reported_model, self.delay = reported_model, delay
        self.calls, self.lock = [], threading.Lock()

    def complete_json_image(self, instruction, image, media_type, schema, name):
        with self.lock:
            self.calls.append({"instruction": instruction, "image": image, "media_type": media_type, "schema": schema, "name": name})
        if self.delay:
            time.sleep(self.delay)
        r = self.reply(self.calls[-1]) if callable(self.reply) else self.reply
        if isinstance(r, Exception):
            raise r
        return LLMResult(r, self.provider, self.reported_model or self.model, self.usage)


def make(llm=None, on=True, **settings):
    return create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), conversion_llm=on, max_inflight=settings.pop("max_inflight", 4), **settings),
                      conversion_llm=llm)


def body(image: bytes | None = None, media_type: str = "image/png", **over) -> dict:
    base = {"context": {**IDS, "page": 3}, "route": "handwriting", "image": {"mediaType": media_type, "data": b64(image if image is not None else page_png())}}
    return {**base, **over}


def post(client: TestClient, payload=None, raw: bytes | None = None, **headers):
    raw = raw if raw is not None else json.dumps(payload if payload is not None else body(), ensure_ascii=False).encode()
    h = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4()), "X-Attempt-Id": IDS["attemptId"],
         "Idempotency-Key": IDS["pageCallId"], "X-Input-SHA256": hashlib.sha256(raw).hexdigest(), **headers}
    return client.post(PATH, content=raw, headers={k: v for k, v in h.items() if v is not None})


def code(r) -> str:
    return r.json()["error"]["code"]


__all__ = ["LLMError"]
