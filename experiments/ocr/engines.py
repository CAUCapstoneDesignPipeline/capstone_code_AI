"""변환 후보 호출: 세 제공자의 멀티모달 모델에 쪽 이미지 한 장과 변환 지시문을 보내
Markdown 과 "읽지 못한 곳" 목록을 받는다.

  python -m experiments.ocr.engines --work-dir OUT --check [--providers anthropic openai google]

- 키와 모델은 experiments.env 에서 읽는다. 키 값은 출력하지 않는다.
- 응답은 (모델, 지시문 해시, 이미지 해시, 옵션)으로 캐시한다. 성공한 응답만 캐시한다.
- 호출마다 입력·출력 토큰과 걸린 시간을 calls.jsonl 에, 전체 토큰 합을 usage.json 에 쌓는다.
- 누적 토큰이 --token-budget 을 넘길 것 같으면 호출 전에 멈춘다 (BudgetExceeded).
"""

import argparse
import base64
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments import env
from experiments.ocr import common

TIMEOUT = 120.0
MAX_OUTPUT = 16000
RESERVE = 20000              # 호출 하나가 쓸 수 있는 토큰의 어림 (예약해 두고 예산을 지킨다)
DEFAULT_BUDGET = 10_000_000
PROVIDERS = ("anthropic", "openai", "google")

SCHEMA = {
    "type": "object",
    "properties": {
        "markdown": {"type": "string"},
        "unreadable": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["markdown", "unreadable"],
    "additionalProperties": False,
}


class BudgetExceeded(Exception):
    pass


class CallError(Exception):
    def __init__(self, kind, message=""):
        self.kind = kind
        super().__init__(f"{kind}: {message}")


class Ledger:
    """프로세스 사이에 공유하는 토큰 누적. 예약분(진행 중인 호출)을 더해 예산을 넘기기 전에 멈춘다."""

    def __init__(self, work_dir, budget: int = DEFAULT_BUDGET):
        self.path = Path(work_dir) / "usage.json"
        self.calls_path = Path(work_dir) / "calls.jsonl"
        self.budget = budget
        self._lock = threading.Lock()
        self._inflight = 0

    def used(self) -> int:
        return (common.read_json(self.path, {}) or {}).get("total", 0)

    def reserve(self):
        with self._lock:
            if self.used() + self._inflight + RESERVE > self.budget:
                raise BudgetExceeded(f"토큰 예산 {self.budget} 에 닿을 것 같아 멈춘다 (누적 {self.used()})")
            self._inflight += RESERVE

    def commit(self, provider: str, tokens_in: int, tokens_out: int):
        with self._lock:
            self._inflight -= RESERVE
            with common.file_lock(self.path):
                u = common.read_json(self.path, {"total": 0, "input": 0, "output": 0, "calls": 0, "by_provider": {}})
                u["input"] += tokens_in
                u["output"] += tokens_out
                u["total"] += tokens_in + tokens_out
                u["calls"] += 1
                b = u["by_provider"].setdefault(provider, {"input": 0, "output": 0, "calls": 0})
                b["input"] += tokens_in
                b["output"] += tokens_out
                b["calls"] += 1
                common.write_json(self.path, u)

    def release(self):
        with self._lock:
            self._inflight -= RESERVE

    def log(self, record: dict):
        with self._lock, common.file_lock(self.calls_path):
            with open(self.calls_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


# ---- 제공자별 호출 ----------------------------------------------------------------

def _redact(text: str) -> str:
    for name in env.KEY_NAMES.values():
        v = os.environ.get(name)
        if v:
            text = text.replace(v, "***")
    return text[:200]


def _call_anthropic(model, prompt, png: bytes, effort_level, schema):
    import anthropic
    client = anthropic.Anthropic(api_key=env.require_key("anthropic"), max_retries=0, timeout=TIMEOUT)
    try:
        r = client.messages.create(
            model=model, max_tokens=MAX_OUTPUT,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(png).decode()}},
                {"type": "text", "text": prompt}]}],
            output_config={"effort": effort_level, "format": {"type": "json_schema", "schema": schema}},
        )
    except anthropic.APITimeoutError as e:
        raise CallError("timeout", _redact(str(e)))
    except anthropic.RateLimitError as e:
        raise CallError("rate_limit", _redact(str(e)))
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
        raise CallError("auth", f"{e.status_code}")
    except anthropic.APIStatusError as e:
        raise CallError("provider", f"{e.status_code} {_redact(str(e))}")
    except anthropic.APIConnectionError as e:
        raise CallError("provider", _redact(str(e)))
    if r.stop_reason == "refusal":
        raise CallError("refusal")
    if r.stop_reason == "max_tokens":
        raise CallError("invalid_output", "max_tokens")
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens


def _call_openai(model, prompt, png: bytes, effort_level, schema):
    import openai
    client = openai.OpenAI(api_key=env.require_key("openai"), max_retries=0, timeout=TIMEOUT)
    try:
        r = client.responses.create(
            model=model, max_output_tokens=MAX_OUTPUT, store=False,
            reasoning={"effort": effort_level},
            input=[{"role": "user", "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(png).decode()}]}],
            text={"format": {"type": "json_schema", "name": "conversion", "schema": schema, "strict": True}},
        )
    except openai.APITimeoutError as e:
        raise CallError("timeout", _redact(str(e)))
    except openai.RateLimitError as e:
        raise CallError("rate_limit", _redact(str(e)))
    except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
        raise CallError("auth", f"{e.status_code}")
    except openai.APIStatusError as e:
        raise CallError("provider", f"{e.status_code} {_redact(str(e))}")
    except openai.APIConnectionError as e:
        raise CallError("provider", _redact(str(e)))
    if r.status != "completed":
        raise CallError("invalid_output", f"status={r.status}")
    u = r.usage
    return r.output_text, u.input_tokens, u.output_tokens


def _google_thinking(types, level: str):
    """추론량(low/medium/high/xhigh)을 SDK 의 ThinkingConfig.thinking_level 로 옮긴다 (types.ThinkingLevel 의 이름과 같다)."""
    return types.ThinkingConfig(thinking_level=types.ThinkingLevel[level.upper()])


def _call_google(model, prompt, png: bytes, effort_level, schema):
    from google import genai
    from google.genai import errors, types
    client = genai.Client(api_key=env.require_key("google"), http_options=types.HttpOptions(
        timeout=int(TIMEOUT * 1000), retry_options=types.HttpRetryOptions(attempts=1)))
    try:
        r = client.models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=png, mime_type="image/png"), prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json", response_json_schema=schema,
                thinking_config=_google_thinking(types, effort_level),
                max_output_tokens=MAX_OUTPUT,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)),
        )
    except errors.APIError as e:
        if e.code == 429:
            raise CallError("rate_limit", _redact(e.message or ""))
        if e.code in (401, 403):
            raise CallError("auth", f"{e.code}")
        raise CallError("provider", f"{e.code} {_redact(e.message or '')}")
    except Exception as e:                      # SDK 가 쓰는 HTTP 라이브러리 버전에 기대지 않고 이름으로 가른다
        kind = "timeout" if "timeout" in type(e).__name__.lower() else "provider"
        raise CallError(kind, f"{type(e).__name__} {_redact(str(e))}")
    if not r.candidates:
        raise CallError("invalid_output", "no candidates")
    fin = r.candidates[0].finish_reason
    fin = getattr(fin, "value", str(fin))
    if fin != "STOP":
        raise CallError("invalid_output", f"finish_reason={fin}")
    m = r.usage_metadata
    out = (m.candidates_token_count or 0) + (getattr(m, "thoughts_token_count", 0) or 0)
    return r.text, m.prompt_token_count or 0, out


_CALLERS = {"anthropic": _call_anthropic, "openai": _call_openai, "google": _call_google}


def _parse(text: str) -> dict:
    try:
        d = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        raise CallError("invalid_output", "json")
    if not isinstance(d, dict) or not isinstance(d.get("markdown"), str):
        raise CallError("invalid_output", "schema")
    un = d.get("unreadable", [])
    return {"markdown": d["markdown"], "unreadable": un if isinstance(un, list) else []}


# ---- 이미지 한 장 호출 (캐시 + 기록) ------------------------------------------------

def cache_key(model: str, prompt: str, image: bytes, options: dict, schema: dict | None = None) -> str:
    return common.sha("convert", model, common.sha(prompt, n=16), common.sha(image, n=16),
                      json.dumps(options, sort_keys=True), json.dumps(schema or SCHEMA, sort_keys=True))


def convert_image(provider, image_path, prompt, work_dir, ledger: Ledger, options=None, *, use_cache=True,
                  model=None, retries=2, schema=None) -> dict:
    """결과: {markdown, unreadable, tokens_in, tokens_out, seconds, cached}. 실패하면 CallError."""
    model = model or env.model_for(provider)
    level = env.effort()
    options = dict(options or {}, effort=level)
    png = Path(image_path).read_bytes()
    schema = schema or SCHEMA
    key = cache_key(model, prompt, png, options, schema)
    cpath = Path(work_dir) / "cache" / "convert" / f"{key}.json"
    if use_cache:
        hit = common.read_json(cpath)
        if hit:
            return dict(hit, cached=True)
    last = None
    for attempt in range(retries + 1):
        ledger.reserve()
        t0 = time.monotonic()
        try:
            text, tin, tout = _CALLERS[provider](model, prompt, png, level, schema)
            sec = time.monotonic() - t0
            res = dict(_parse(text), tokens_in=tin, tokens_out=tout, seconds=round(sec, 2))
        except CallError as e:
            sec = time.monotonic() - t0
            ledger.release()
            ledger.log({"provider": provider, "model": model, "image_call": True, "ok": False, "error": e.kind,
                        "seconds": round(sec, 2), "attempt": attempt})
            last = e
            if e.kind in ("rate_limit", "provider") and attempt < retries:
                time.sleep(5 * (attempt + 1))
                continue
            raise
        ledger.commit(provider, tin, tout)
        if use_cache:
            common.write_json(cpath, res)
        return dict(res, cached=False)
    raise last


def convert_page(provider, image_paths, prompt, work_dir, ledger: Ledger, *, unit: str, cfg: dict, options=None, schema=None) -> dict:
    """쪽 하나(이미지 한 장, 반으로 나누면 두 장을 따로 불러 이어 붙인다)를 변환한다.
    결과: {ok, markdown, unreadable, tokens_in, tokens_out, seconds, error}. 쪽 단위 기록을 calls.jsonl 에 남긴다."""
    model = env.model_for(provider)
    parts, err = [], None
    for p in image_paths:
        try:
            parts.append(convert_image(provider, p, prompt, work_dir, ledger, options, schema=schema))
        except CallError as e:
            err = e.kind
            break
    tin = sum(x["tokens_in"] for x in parts)
    tout = sum(x["tokens_out"] for x in parts)
    sec = sum(x["seconds"] for x in parts)
    res = {"ok": err is None, "error": err, "tokens_in": tin, "tokens_out": tout, "seconds": round(sec, 2),
           "markdown": "\n\n".join(x["markdown"] for x in parts),
           "unreadable": [u for x in parts for u in x["unreadable"]],
           "over_limit": err == "timeout" or any(x["seconds"] > TIMEOUT for x in parts)}
    ledger.log({"provider": provider, "model": model, "unit": unit, "cfg": cfg, "ok": res["ok"], "error": err,
                "tokens_in": tin, "tokens_out": tout, "seconds": res["seconds"], "over_limit": res["over_limit"],
                "page_call": True})
    return res


def run_parallel(fn, items, workers: int):
    """items 에 fn 을 동시에 건다. BudgetExceeded 가 나오면 새 일은 시작하지 않고 그 사실을 돌려준다."""
    stop = threading.Event()
    results = [None] * len(items)
    budget_hit = []

    def work(i):
        if stop.is_set():
            return
        try:
            results[i] = fn(items[i])
        except BudgetExceeded as e:
            stop.set()
            budget_hit.append(str(e))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        list(ex.map(work, range(len(items))))
    return results, (budget_hit[0] if budget_hit else None)


def load_schema(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def load_prompt(path) -> tuple[str, str]:
    text = Path(path).read_text(encoding="utf-8")
    return text, common.sha(text, n=12)


# ---- --check ---------------------------------------------------------------------

def _check_image(work_dir) -> Path:
    import pymupdf
    p = Path(work_dir) / "check" / "check.png"
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        doc = pymupdf.open()
        pg = doc.new_page(width=300, height=120)
        pg.insert_text((20, 60), "Check 12345", fontsize=28)
        pg.get_pixmap(dpi=100, alpha=False).save(str(p))
    return p


def check(work_dir, providers, ledger: Ledger) -> int:
    img = _check_image(work_dir)
    prompt = "이미지의 글자를 그대로 Markdown 으로 옮기고, 읽지 못한 곳은 unreadable 에 적는다."
    bad = 0
    for pv in providers:
        t0 = time.monotonic()
        try:
            r = convert_image(pv, img, prompt, work_dir, ledger, {"check": 1}, use_cache=False)
            print(f"{pv} model={env.model_for(pv)} ok in={r['tokens_in']} out={r['tokens_out']} "
                  f"sec={r['seconds']} text_len={len(r['markdown'])}")
        except (CallError, RuntimeError, BudgetExceeded) as e:
            bad += 1
            print(f"{pv} model={env.model_for(pv)} FAIL {_redact(str(e))} sec={time.monotonic() - t0:.1f}")
        except Exception as e:
            bad += 1
            print(f"{pv} model={env.model_for(pv)} FAIL {type(e).__name__} {_redact(str(e))}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--check", action="store_true", help="세 제공자를 작은 이미지로 한 번씩 부른다")
    ap.add_argument("--providers", nargs="+", default=list(PROVIDERS), choices=PROVIDERS)
    ap.add_argument("--token-budget", type=int, default=DEFAULT_BUDGET)
    a = ap.parse_args(argv)
    env.load_env()
    ledger = Ledger(a.work_dir, a.token_budget)
    if a.check:
        return 1 if check(a.work_dir, a.providers, ledger) else 0
    ap.error("--check 만 지원한다. 변환은 run_e2 / run_e3 가 부른다")


if __name__ == "__main__":
    sys.exit(main())
