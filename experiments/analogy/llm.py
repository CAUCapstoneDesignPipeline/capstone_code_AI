"""실험용 LLM 호출 모듈. 세 제공자(anthropic, openai, google)를 같은 모양으로 부른다.

  from experiments.analogy.llm import LLM, BudgetExceeded, Result
  llm = LLM(run="r0")
  r = llm.call("anthropic", prompt, tag="gen")        # Result(text, json, input_tokens, output_tokens, cached, error)
  rs = llm.map([("anthropic", p1, "gen"), ("google", p2, "judge-pair")])   # 입력 순서대로. 실패한 항목은 Result(error=...)
  llm.total()                                         # 원장 전체 토큰 합
  llm.usage(run=None, tag=None, provider=None)        # {calls, input_tokens, output_tokens}

모델은 experiments.env.model_for, 추론량은 experiments.env.effort() 에서 읽는다.
  anthropic  output_config={"effort": 추론량}          (thinking 은 모델이 켠다. 추론 토큰은 output_tokens 에 들어 있다)
  openai     Responses API reasoning={"effort": 추론량} (output_tokens 가 추론 토큰을 포함한다)
  google     ThinkingConfig(thinking_level=추론량)     (출력 = candidates + thoughts 토큰)
온도 같은 다른 표본 추출 매개변수는 건드리지 않는다.

디스크 캐시: out/llm-cache/<sha256(제공자, 모델, 추론량, prompt)>.json. 오류는 캐시하지 않는다.
원장: out/llm-ledger.jsonl 에 실제 호출마다 한 줄 (본문·키 없음). 합계가 budget 을 넘으면 다음 호출부터 BudgetExceeded.
키 값은 어디에도 남기지 않는다: 오류 글은 종류와 상태 코드만 담고, 알려진 키 모양은 지운다.

  python -m experiments.analogy.llm smoke     세 제공자에 짧은 요청을 한 번씩 (run="smoke")
  python -m experiments.analogy.llm usage     원장을 run·tag·provider 별로 합산
"""

import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from experiments import env as E

OUT = Path(__file__).resolve().parent / "out"
PROVIDERS = ("anthropic", "openai", "google")
DEFAULT_BUDGET = 15_000_000
DEFAULT_MAX_INFLIGHT = 10
DEFAULT_MAX_OUTPUT = 8_000          # 모델이 내는 글의 상한. 추론 토큰이 따로 잡히는 제공자는 THINKING_ROOM 을 더한다
THINKING_ROOM = 8_000
TIMEOUT = 300.0
MAX_RETRIES = 5
BACKOFF_BASE = 2.0
BACKOFF_CAP = 60.0


class BudgetExceeded(Exception):
    pass


class LLMCallError(Exception):
    """call() 이 실패했을 때. 메시지에는 키가 섞일 수 있는 요청 정보를 넣지 않는다."""


@dataclass
class Result:
    text: str = ""
    json: object = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    error: str | None = None
    provider: str = ""
    model: str = ""
    tag: str = ""
    seconds: float = 0.0


# ---------------------------------------------------------------- JSON 뽑기

_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.S)


def _first_json(text: str):
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = dec.raw_decode(text, i)
            except ValueError:
                continue
            if isinstance(value, (dict, list)):
                return value
    return None


def extract_json(text: str):
    """글에서 첫 JSON 객체/배열. 코드 펜스 안의 것을 먼저 보고, 없으면 글 전체에서 찾는다. 못 뽑으면 None."""
    if not text:
        return None
    for m in _FENCE.finditer(text):
        v = _first_json(m.group(1))
        if v is not None:
            return v
    return _first_json(text)


# ---------------------------------------------------------------- 오류 글에서 비밀값 지우기

_KEY_SHAPES = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|AIza[A-Za-z0-9_\-]{10,}|Bearer\s+\S+)")


def _secrets() -> list[str]:
    return [v for v in (os.environ.get(n) for n in E.KEY_NAMES.values()) if v and len(v) >= 6]


def scrub(text: str) -> str:
    for s in _secrets():
        text = text.replace(s, "***")
    return _KEY_SHAPES.sub("***", text)


def status_of(e: BaseException):
    for name in ("status_code", "code"):
        v = getattr(e, name, None)
        if isinstance(v, int):
            return v
    resp = getattr(e, "response", None)
    v = getattr(resp, "status_code", None)
    return v if isinstance(v, int) else None


def describe_error(e: BaseException) -> str:
    """오류의 종류와 상태 코드, 짧은 본문. 키 값과 키 모양은 지운다. URL·헤더는 넣지 않는다."""
    kind = type(e).__name__
    status = status_of(e)
    detail = ""
    body = getattr(e, "message", None) or ""
    if isinstance(body, str) and body:
        detail = scrub(re.sub(r"https?://\S+", "<url>", body))[:300]
    elif not isinstance(e, (OSError,)) and not status:
        detail = scrub(re.sub(r"https?://\S+", "<url>", str(e)))[:300]
    return f"{kind}" + (f" {status}" if status else "") + (f": {detail}" if detail else "")


def is_retryable(e: BaseException) -> bool:
    """한도 초과(429), 과부하(5xx·overloaded), 시간 초과, 연결 끊김."""
    status = status_of(e)
    if status is not None:
        return status == 429 or 500 <= status < 600
    name = type(e).__name__.lower()
    if "timeout" in name or "connection" in name or isinstance(e, (TimeoutError, ConnectionError)):
        return True
    msg = str(e).lower()
    return "overloaded" in msg or "rate limit" in msg or "rate_limit" in msg


# ---------------------------------------------------------------- 제공자 호출 (실제 SDK)

def _anthropic_fn():
    import httpx  # noqa: F401 - 스레드에서 처음 가져오지 않게 미리 가져온다
    import anthropic
    client = anthropic.Anthropic(api_key=E.require_key("anthropic"), max_retries=0, timeout=TIMEOUT)

    def fn(prompt, model, effort, max_output_tokens, timeout):
        r = client.messages.create(model=model, max_tokens=max_output_tokens, timeout=timeout,
                                   messages=[{"role": "user", "content": prompt}], output_config={"effort": effort})
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return {"text": text, "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
                "stop": r.stop_reason}
    return fn


def _openai_fn():
    import httpx  # noqa: F401 - 스레드에서 처음 가져오지 않게 미리 가져온다
    import openai
    client = openai.OpenAI(api_key=E.require_key("openai"), max_retries=0, timeout=TIMEOUT)

    def fn(prompt, model, effort, max_output_tokens, timeout):
        r = client.responses.create(model=model, input=prompt, max_output_tokens=max_output_tokens, store=False,
                                    reasoning={"effort": effort}, timeout=timeout)
        u = r.usage
        return {"text": r.output_text or "", "input_tokens": u.input_tokens if u else 0,
                "output_tokens": u.output_tokens if u else 0, "stop": r.status}
    return fn


def _google_fn():
    import httpx  # noqa: F401 - 스레드에서 처음 가져오지 않게 미리 가져온다
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=E.require_key("google"), http_options=types.HttpOptions(
        timeout=int(TIMEOUT * 1000), retry_options=types.HttpRetryOptions(attempts=1)))

    def fn(prompt, model, effort, max_output_tokens, timeout):
        cfg = types.GenerateContentConfig(
            max_output_tokens=max_output_tokens,
            thinking_config=types.ThinkingConfig(thinking_level=effort.upper()),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        r = client.models.generate_content(model=model, contents=prompt, config=cfg)
        u = r.usage_metadata
        out = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
        text = ""
        if r.candidates:
            parts = getattr(getattr(r.candidates[0], "content", None), "parts", None) or []
            text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        return {"text": text, "input_tokens": (u.prompt_token_count or 0) if u else 0, "output_tokens": out,
                "stop": str(r.candidates[0].finish_reason) if r.candidates else "no_candidates"}
    return fn


_FACTORIES = {"anthropic": _anthropic_fn, "openai": _openai_fn, "google": _google_fn}


# ---------------------------------------------------------------- 원장

class _Ledger:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.rows: list[dict] = []
        self.offset = 0

    def _refresh(self):
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b"\n")
        if end < 0:
            return
        for line in data[:end + 1].splitlines():
            if line.strip():
                try:
                    self.rows.append(json.loads(line))
                except ValueError:
                    pass
        self.offset += end + 1

    def append(self, row: dict):
        line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)

    def snapshot(self) -> list[dict]:
        with self.lock:
            self._refresh()
            return list(self.rows)


def _sum(rows) -> dict:
    return {"calls": len(rows), "input_tokens": sum(r.get("input_tokens", 0) for r in rows),
            "output_tokens": sum(r.get("output_tokens", 0) for r in rows)}


# ---------------------------------------------------------------- LLM

class LLM:
    def __init__(self, run: str = "run", budget: int = DEFAULT_BUDGET, max_inflight: int = DEFAULT_MAX_INFLIGHT,
                 clients: dict | None = None, out_dir: Path | None = None, sleep=time.sleep,
                 backoff: float = BACKOFF_BASE):
        self.run, self.budget, self.max_inflight = run, budget, max_inflight
        self.out_dir = Path(out_dir) if out_dir else OUT
        self.cache_dir = self.out_dir / "llm-cache"
        self.ledger = _Ledger(self.out_dir / "llm-ledger.jsonl")
        self._clients = dict(clients or {})
        self._client_lock = threading.Lock()
        self._gate = threading.BoundedSemaphore(max_inflight)
        self._sleep, self._backoff = sleep, backoff

    # --- 조회
    def total(self) -> int:
        return sum(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in self.ledger.snapshot())

    def usage(self, run=None, tag=None, provider=None) -> dict:
        rows = [r for r in self.ledger.snapshot() if (run is None or r.get("run") == run)
                and (tag is None or r.get("tag") == tag) and (provider is None or r.get("provider") == provider)]
        return _sum(rows)

    # --- 안쪽
    def _client(self, provider: str):
        with self._client_lock:
            if provider not in self._clients:
                if provider not in _FACTORIES:
                    raise LLMCallError(f"알 수 없는 제공자 {provider!r}")
                E.load_env()
                self._clients[provider] = _FACTORIES[provider]()
            return self._clients[provider]

    def _key(self, provider, model, effort, prompt) -> str:
        return hashlib.sha256(json.dumps([provider, model, effort, prompt], ensure_ascii=False).encode("utf-8")).hexdigest()

    def _cache_get(self, key):
        p = self.cache_dir / f"{key}.json"
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _cache_put(self, key, data: dict):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_dir / f".{key}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.cache_dir / f"{key}.json")

    def _attempt(self, fn, prompt, model, effort, max_out):
        with self._gate:                                    # 제공자를 합쳐 동시에 나가는 호출 수
            return fn(prompt, model, effort, max_out, TIMEOUT)

    def call(self, provider: str, prompt: str, tag: str = "", max_output_tokens: int = DEFAULT_MAX_OUTPUT,
             cache: bool = True) -> Result:
        """실패하면 LLMCallError, 상한을 넘었으면 BudgetExceeded 를 던진다."""
        if provider not in PROVIDERS and provider not in self._clients:
            raise LLMCallError(f"알 수 없는 제공자 {provider!r}")
        model = E.model_for(provider) if provider in PROVIDERS else provider
        effort = E.effort()
        key = self._key(provider, model, effort, prompt)
        if cache:
            hit = self._cache_get(key)
            if hit is not None:
                return Result(text=hit["text"], json=extract_json(hit["text"]), input_tokens=hit.get("input_tokens", 0),
                              output_tokens=hit.get("output_tokens", 0), cached=True, provider=provider, model=model,
                              tag=tag, seconds=0.0)
        if self.total() > self.budget:
            raise BudgetExceeded(f"원장 합계가 상한 {self.budget:,} 토큰을 넘었다")
        fn = self._client(provider)
        max_out = max_output_tokens + THINKING_ROOM          # 추론 토큰이 상한 안에 들어가는 제공자를 위해 그만큼 더 준다
        t0 = time.monotonic()
        for attempt in range(MAX_RETRIES + 1):
            try:
                raw = self._attempt(fn, prompt, model, effort, max_out)
                break
            except Exception as e:                           # noqa: BLE001 - SDK 마다 예외 종류가 다르다
                if attempt < MAX_RETRIES and is_retryable(e):
                    wait = min(BACKOFF_CAP, self._backoff * 2 ** attempt) * (0.5 + random.random() / 2)
                    self._sleep(wait)
                    continue
                raise LLMCallError(describe_error(e)) from None
        seconds = time.monotonic() - t0
        text = raw.get("text") or ""
        inp, out = int(raw.get("input_tokens") or 0), int(raw.get("output_tokens") or 0)
        self.ledger.append({"run": self.run, "tag": tag, "provider": provider, "model": model,
                            "input_tokens": inp, "output_tokens": out, "seconds": round(seconds, 2)})
        if not text.strip():
            raise LLMCallError(f"빈 응답 (stop={raw.get('stop')})")
        if cache:
            self._cache_put(key, {"provider": provider, "model": model, "effort": effort, "text": text,
                                  "input_tokens": inp, "output_tokens": out})
        return Result(text=text, json=extract_json(text), input_tokens=inp, output_tokens=out, cached=False,
                      provider=provider, model=model, tag=tag, seconds=seconds)

    def map(self, items) -> list[Result]:
        """items: [(provider, prompt, tag)] (끝에 call 의 키워드 dict 를 더 둘 수 있다). 입력 순서대로 돌려준다."""
        items = list(items)
        results: list[Result | None] = [None] * len(items)
        exceeded = threading.Event()

        def work(i, item):
            if exceeded.is_set():
                return
            provider, prompt, tag = item[:3]
            kwargs = item[3] if len(item) > 3 else {}
            try:
                results[i] = self.call(provider, prompt, tag, **kwargs)
            except BudgetExceeded:
                exceeded.set()
            except Exception as e:                           # noqa: BLE001
                results[i] = Result(error=str(e) or type(e).__name__, provider=provider, tag=tag)

        # SDK 들이 같은 모듈(httpx 등)을 처음 가져오는 일이 스레드에서 겹치면 가져오기가 깨진다. 스레드를 띄우기 전에 클라이언트를 만든다
        for provider in sorted({it[0] for it in items}):
            if provider in PROVIDERS or provider in self._clients:
                try:
                    self._client(provider)
                except Exception:                            # noqa: BLE001 - 키가 없는 제공자는 호출할 때 항목별 오류로 남긴다
                    pass
        with ThreadPoolExecutor(max_workers=max(1, self.max_inflight)) as pool:
            for f in [pool.submit(work, i, it) for i, it in enumerate(items)]:
                f.result()
        if exceeded.is_set():
            raise BudgetExceeded(f"원장 합계가 상한 {self.budget:,} 토큰을 넘어 남은 항목을 시작하지 않았다")
        return results


# ---------------------------------------------------------------- CLI

def cmd_smoke() -> int:
    E.load_env()
    llm = LLM(run="smoke")
    prompt = 'JSON {"ok": true} 만 출력해. 다른 글은 쓰지 마.'
    bad = 0
    print(f"추론량 {E.effort()}")
    for p in PROVIDERS:
        try:
            r = llm.call(p, prompt, tag="smoke", cache=False)
            print(f"{p:10s} {r.model:24s} 입력 {r.input_tokens:6d}  출력 {r.output_tokens:6d}  {r.seconds:5.1f}초  json={r.json}")
        except Exception as e:                               # noqa: BLE001
            bad += 1
            print(f"{p:10s} {E.model_for(p):24s} 실패: {scrub(str(e))}")
    return 1 if bad else 0


def cmd_usage() -> int:
    rows = LLM(run="usage").ledger.snapshot()
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((r.get("run", ""), r.get("tag", ""), r.get("provider", "")), []).append(r)
    print(f"{'run':16s} {'tag':14s} {'provider':10s} {'calls':>6s} {'input':>12s} {'output':>12s}")
    for (run, tag, prov), g in sorted(groups.items()):
        s = _sum(g)
        print(f"{run:16s} {tag:14s} {prov:10s} {s['calls']:6d} {s['input_tokens']:12,d} {s['output_tokens']:12,d}")
    s = _sum(rows)
    print(f"\n전체 {s['calls']}회, 입력 {s['input_tokens']:,} + 출력 {s['output_tokens']:,} = {s['input_tokens'] + s['output_tokens']:,} 토큰"
          f" (상한 {DEFAULT_BUDGET:,})")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in ("smoke", "usage"):
        print("사용: python -m experiments.analogy.llm smoke | usage")
        return 2
    return cmd_smoke() if argv[0] == "smoke" else cmd_usage()


if __name__ == "__main__":
    sys.exit(main())
