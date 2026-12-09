"""연결형 카드 operation (계약 ai-openapi.yaml 의 /link-cards/*, 설명은 ai-api.md "연결형 카드 operation").

  POST /link-cards/cards   generateLinkCard   문장 A·B → 결론·인용·웹 출처·확인 결과·상태 (profile link-card-llm-1)

한 요청 안에서 (1) 생성 모델이 웹 검색을 한 번 하고 결론을 쓰고, (2) 코드가 출처 URL·원문 인용·노트와 같은 말인지 검사하고, (3) 생성과 다른 모델이 확인한다.
지시문·검사·확인은 /dev 의 새 지식 만들기와 같다 (app/services/links/generate.py · check.py). 다른 점: 노트·결과·캐시를 디스크에 두지 않고, 받아들인 지식을 읽지 않는다
(이미 답한 쌍은 BE 가 빼고 보낸다).

기본은 꺼져 있다 (AI_LINK_CARDS_LLM=1 로 켠다). 꺼져 있으면 503 SERVICE_UNAVAILABLE. 생성 제공자가 anthropic 이 아니거나 웹 검색이 꺼져 있으면(AI_LINK_WEB_SEARCH=0)
503 WEB_SEARCH_UNAVAILABLE, 확인 모델이 생성 모델과 같으면 422 UNSUPPORTED_PROFILE, 두 문장이 같은 노트면 400 VALIDATION_FAILED.
생성이 답을 내지 않거나 거절하거나 끊기면 502 INVALID_MODEL_OUTPUT (reasoning.run 의 LLM 오류 표). 확인 호출만 실패하면 held + check_unavailable 이다.

돈이 드는 호출의 상한: 요청마다 생성 1번(웹 검색 max_uses 1)과 확인 1번. 다시 부르지 않는다 (SDK 자동 재시도 0, 이 모듈도 재시도하지 않는다).
프로세스 전체에서 동시에 나가는 LLM 호출은 AI_LINK_CARDS_LLM_MAX_CONCURRENCY 자리로 묶고, 자리를 기다리는 시간도 요청 시간 제한 안에서만 쓴다 (비슷한 개념의 Meter 와 같다).
요청 수 자체는 다른 operation 과 같은 처리 자리(AI_MAX_INFLIGHT)를 쓴다.

운영 앱에 붙이는 줄은 app/main.py 에 둔다: app.include_router(link_cards.router, prefix=API_PREFIX). 생성·확인 LLM 은 첫 요청 때 만들고(prepare_state) app.state 에 둔다.
노트 원문과 모델 요청·응답은 로그에 남기지 않는다.
"""

import hashlib
import logging
import os
import threading
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Request

from app.core.errors import ERRORS, AiError
from app.schemas.external import ExternalKnowledgeItem
from app.schemas.link_card import LinkCardCheckStamp, LinkCardRequest, LinkCardResponse, LinkCardUsage
from app.services.links import check as check_service
from app.services.links import generate as generate_service
from app.services.links.check import KnowledgeChecker
from app.services.links.external import MAX_SUMMARY, MAX_TITLE, safe_url
from app.services.llm import LLMError
from app.services.reasoning import REASONING_PROFILES, ReasoningProfile, code_revision

from . import reasoning as reasoning_api
from .analogy import meta, reply
from .deps import common_checks, parse_model, read_json_body, require_uuid_header
from .grounding import check_idempotency
from .reasoning import build, run

router = APIRouter()
log = logging.getLogger("app.link_cards")

# 계약의 오류 코드 (Error503LinkCard). 오류 표(app/core/errors.py)로 옮기면 이 줄은 지운다
ERRORS.setdefault("WEB_SEARCH_UNAVAILABLE", (503, False, "웹 검색을 쓸 수 없는 설정입니다."))

# 생성 지시문·코드 검사·확인 지시문·URL 규칙이 이 profile 의 동작이다. prompt 는 생성 지시문의 판이고, 확인의 판은 응답의 check.promptVersion 에 따로 온다.
# REASONING_PROFILES 로 옮기면 이 표는 비운다 (아래 profile_of 는 그쪽을 먼저 본다)
LINK_CARD = ReasoningProfile("link-card-llm-1", "link-card", "llm", generate_service.PROMPT_VERSION,
                             ("links/generate.py", "links/check.py", "links/external.py"), ("link_generate", "link_check"))
PROFILES = {LINK_CARD.id: LINK_CARD}
CHECK_FILES = ("links/check.py",)
CHECK_DEFAULT_MODEL = "claude-sonnet-5-5"       # /dev 와 같다: 확인 모델을 정하지 않았을 때 (anthropic). 생성 기본(claude-opus-5-5)과 달라야 한다
CALL_LIMITS = {"generate": 1, "check": 1}       # 요청 하나가 부를 수 있는 돈이 드는 호출 수
MAX_REASON = 300

_init = threading.Lock()


# ---- 준비 ----

def _llm(role: str, effort: str, default_model: str | None = None):
    """역할별 LLM. AI_{ROLE}_LLM_* → AI_LLM_* → ANTHROPIC_API_KEY 의 anthropic 기본 모델 (app.main.role_llm_config 와 같은 규칙).
    anthropic 이면 AI_{ROLE}_LLM_MODEL 이 있으면 그것, 없고 AI_LLM_MODEL 도 없으면 default_model (이 역할의 기본 모델)."""
    from dataclasses import replace

    from app.main import role_llm_config
    from app.services.llm import make_llm
    cfg = role_llm_config(role, effort)
    if cfg is None:
        log.error("연결형 카드 %s LLM 제공자가 없다 (AI_%s_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)", role, role.upper())
        return None
    own = (os.environ.get(f"AI_{role.upper()}_LLM_MODEL") or "").strip()
    if cfg.provider == "anthropic" and (own or default_model and not os.environ.get("AI_LLM_MODEL")):
        cfg = replace(cfg, model=own or default_model)     # 제공자를 정하지 않고 ANTHROPIC_API_KEY 로 물러났어도 역할의 모델은 따른다
    log.info("연결형 카드 %s LLM: %s · %s · effort %s", role, cfg.provider, cfg.model, cfg.effort)
    return make_llm(cfg)


def prepare_state(app):
    """생성·확인 LLM 과 동시 호출 자리를 한 번 만든다. 이미 넣어 둔 것(시험의 가짜)은 그대로 둔다. 만들지 못한 LLM 은 None 이고 그 요청은 503 이다."""
    st = app.state
    if getattr(st, "link_card_slots", None) is not None:
        return
    with _init:
        if getattr(st, "link_card_slots", None) is not None:
            return
        settings = st.settings
        for name, role, effort, default in (("link_generate", "link_generate", "medium", None),
                                            ("link_check", "link_check", "low", CHECK_DEFAULT_MODEL)):
            if getattr(st, name, None) is None:
                try:
                    setattr(st, name, _llm(role, effort, default) if settings.link_cards_llm else None)
                except Exception as e:          # 설정이 틀렸다: 이 operation 만 준비되지 않은 상태로 둔다
                    log.error("연결형 카드 %s LLM 을 만들지 못했다: %s", role, e)
                    setattr(st, name, None)
        gen, chk = st.link_generate, st.link_check
        if gen is not None and chk is not None and gen.model == chk.model:
            log.warning("연결형 카드 확인 모델이 생성 모델과 같다. 카드 만들기 요청은 422 UNSUPPORTED_PROFILE 이 된다")
        st.link_card_slots = threading.BoundedSemaphore(max(1, settings.link_cards_llm_max_concurrency))


def profile_of(pid: str):
    return REASONING_PROFILES.get(pid) or PROFILES.get(pid)


async def begin(request: Request):
    """공통 검사 → 스위치 → 헤더·본문·스키마·멱등·profile. 스위치가 꺼져 있으면 다른 검사보다 먼저 503 이다 (인증은 그 앞)."""
    t0 = time.monotonic()
    common_checks(request)
    if not request.app.state.settings.link_cards_llm:
        raise AiError("SERVICE_UNAVAILABLE", retry_after=30)
    require_uuid_header(request, "X-Attempt-Id")
    idem = require_uuid_header(request, "Idempotency-Key")
    data = await read_json_body(request)
    req = parse_model(LinkCardRequest, data)
    check_idempotency(idem, req.context)
    profile = profile_of(req.profileVersion)
    if profile is None or profile.operation != "link-card":
        raise AiError("UNSUPPORTED_PROFILE", [("profileVersion", "unknown_reference")])
    return t0, data, req, profile


# ---- 호출 상한 ----

class Calls:
    """한 요청의 돈이 드는 호출. 종류마다 CALL_LIMITS 를 넘기면 부르지 않는다. 호출마다 프로세스 전체 자리(slots) 하나를 잡고,
    deadline(time.monotonic 기준)까지 자리가 나지 않으면 부르지 않고 LLMError("timeout") 이다."""

    def __init__(self, slots, deadline: float):
        self.slots, self.deadline = slots, deadline
        self.used = dict.fromkeys(CALL_LIMITS, 0)
        self._lock = threading.Lock()

    def __call__(self, kind: str, fn):
        with self._lock:
            if self.used[kind] >= CALL_LIMITS[kind]:
                raise RuntimeError(f"link card {kind} call limit")         # 코드가 상한을 어겼다 (500)
            self.used[kind] += 1
        wait = self.deadline - time.monotonic()
        if wait <= 0 or not self.slots.acquire(timeout=wait):
            raise LLMError("timeout", "no free link card LLM slot before the request deadline")
        try:
            return fn()
        finally:
            self.slots.release()


class Usage:
    """확인 호출이 받은 응답의 토큰 수와 실제 모델 id. 제공자가 알려 주지 않으면 uncounted."""

    def __init__(self):
        self.input_tokens = self.output_tokens = self.calls = 0
        self.uncounted = False
        self.models: list[str] = []

    def add(self, response):
        self.calls += 1
        model = getattr(response, "model", None) or getattr(response, "model_version", None)
        if isinstance(model, str) and model and model not in self.models:
            self.models.append(model)
        u = getattr(response, "usage", None)
        meta_ = getattr(response, "usage_metadata", None)
        if u is not None and _ints(getattr(u, "input_tokens", None), getattr(u, "output_tokens", None)):
            self.input_tokens += u.input_tokens + (_int(getattr(u, "cache_read_input_tokens", None)) or 0)
            self.output_tokens += u.output_tokens
        elif meta_ is not None and _ints(getattr(meta_, "prompt_token_count", None), getattr(meta_, "candidates_token_count", None)):
            self.input_tokens += meta_.prompt_token_count
            self.output_tokens += meta_.candidates_token_count + (_int(getattr(meta_, "thoughts_token_count", None)) or 0)
        else:
            self.uncounted = True


def _int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _ints(*vs) -> bool:
    return all(_int(v) is not None for v in vs)


class _Counting:
    """제공자 SDK client 를 감싸 부른 메서드의 응답을 Usage 에 넘긴다 (어댑터는 확인 호출의 토큰 수를 돌려주지 않는다)."""

    def __init__(self, target, usage: Usage):
        self._target, self._usage = target, usage

    def __getattr__(self, name):
        value = getattr(self._target, name)
        if isinstance(value, (str, bytes, int, float, bool, type(None))):
            return value
        if callable(value):
            def call(*args, **kwargs):
                response = value(*args, **kwargs)
                self._usage.add(response)
                return response
            return call
        return _Counting(value, self._usage)


def counted(llm, usage: Usage):
    """이 요청에서만 쓰는 같은 설정의 어댑터 (SDK client 는 함께 쓴다). 감쌀 수 없는 것이면 그대로 쓰고 토큰은 셀 수 없다."""
    from app.services.llm import make_llm
    if getattr(llm, "config", None) is None or getattr(llm, "client", None) is None:
        usage.uncounted = True
        return llm
    return make_llm(llm.config, _Counting(llm.client, usage))


# ---- 응답 ----

def publishable(item: dict) -> bool:
    """카드에 보일 수 있는 출처: 안전한 URL 이고 요약(모델이 옮긴 한 문장)이 1~300자. 넘는 요약은 자르지 않고 그 출처를 버린다 (외부 지식과 같다)."""
    return safe_url(item["url"]) and 1 <= len(" ".join(item["quote"].split())) <= MAX_SUMMARY


def fingerprints(a, b) -> tuple[str, str]:
    """(fingerprint, basisHash). sentenceId 가 작은 쪽이 앞이라 a·b 순서와 무관하다 (계약)."""
    lo, hi = sorted((a, b), key=lambda s: s.sentenceId)
    pair = hashlib.sha256(f"link-pair-1\x1f{lo.sentenceId}\x1f{hi.sentenceId}".encode()).hexdigest()
    basis = hashlib.sha256(f"link-basis-1\x1f{lo.text}\x1f{hi.text}".encode()).hexdigest()
    return pair, basis


def side(s) -> dict:
    return {"keyword": s.keyword, "note": s.noteTitle, "text": s.text}


def usage_of(res, calls: Calls, used: Usage) -> LinkCardUsage | None:
    """생성 + 확인의 토큰 합. 셀 수 없으면(확인이 실패했거나 제공자가 알려 주지 않음, 검색이 상한을 넘음) None — 응답에 넣지 않는다."""
    u = res.usage or {}
    if res.searches > generate_service.MAX_SEARCHES or not _ints(u.get("input_tokens"), u.get("output_tokens")):
        return None
    if calls.used["check"] and (used.uncounted or not used.calls):
        return None
    return build(LinkCardUsage, searches=res.searches,
                 inputTokens=u["input_tokens"] + (_int(u.get("cache_read_input_tokens")) or 0) + used.input_tokens,
                 outputTokens=u["output_tokens"] + used.output_tokens)


@router.post("/link-cards/cards", response_model=LinkCardResponse, operation_id="generateLinkCard")
async def cards(request: Request):
    t0, data, req, profile = await begin(request)
    if req.a.noteId.lower() == req.b.noteId.lower():
        raise AiError("VALIDATION_FAILED", [("b.noteId", "duplicate")])
    if req.a.noteId.lower() != req.context.noteId.lower():
        raise AiError("INVALID_REFERENCE", [("a.noteId", "invalid")])
    st = request.app.state
    prepare_state(request.app)
    gen, chk = st.link_generate, st.link_check
    if not st.settings.link_web_search or (gen is not None and (gen.provider != "anthropic" or not hasattr(gen, "complete_web"))):
        raise AiError("WEB_SEARCH_UNAVAILABLE")
    if gen is not None and chk is not None and chk.model == gen.model:      # 부르기 전에 거절한다 (준비되지 않았으면 run 이 503)
        raise AiError("UNSUPPORTED_PROFILE", [("profileVersion", "invalid")])
    calls, used = Calls(st.link_card_slots, time.monotonic() + reasoning_api.REQUEST_TIMEOUT_S), Usage()

    def work():
        checker = KnowledgeChecker(counted(chk, used), None)                 # 캐시 없이
        return generate_service.link_card(gen, checker, side(req.a), side(req.b), calls, publishable)

    out = await run(request, profile, work)
    res = out["result"]
    check_model = used.models[0] if used.models else chk.model
    if out["checked"] and check_model == res.model:                          # 제공자가 알려 준 실제 모델 id 로도 본다
        raise AiError("UNSUPPORTED_PROFILE", [("profileVersion", "invalid")])
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sources = [build(ExternalKnowledgeItem, summary=" ".join(s["quote"].split()), sourceUrl=s["url"], title=(s["title"] or "")[:MAX_TITLE] or None,
                     retrievedAt=now, support=s["support"]) for s in out["sources"]]
    stamp = build(LinkCardCheckStamp, provider=chk.provider, model=check_model,
                  modelRevision=f"{check_model}@{code_revision(*CHECK_FILES)}"[:120], promptVersion=check_service.PROMPT_VERSION) if out["checked"] else None
    ready = out["status"] == "ready"
    clip = (lambda t, n: t) if ready else (lambda t, n: t[:n])              # 쓰지 않는 결과(held·known)의 모델 글만 계약 길이에 맞춰 자른다
    fingerprint, basis = fingerprints(req.a, req.b)
    return reply(build(
        LinkCardResponse, context=data["context"], meta=meta(profile, t0, res.provider, res.model), status=out["status"], reasons=out["codes"],
        newKeyword=clip(out["newKeyword"], 100), conclusion=clip(out["conclusion"], 2000), fromA=clip(out["fromA"], 600), fromB=clip(out["fromB"], 600),
        sources=sources, droppedSources=min(out["dropped"], 10), reach=out["reach"], warnings=out["warnings"], reason=out["reason"][:MAX_REASON],
        check=stamp, fingerprint=fingerprint, basisHash=basis, usage=usage_of(res, calls, used)))
