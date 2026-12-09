"""새 지식 만들기: 키워드 A 의 요소 + 키워드 B 의 요소 + 인터넷 지식 → 결론 (회의록 10/30 "사용자가 모르는 지식 생성").

결론을 만드는 주체는 LLM 이고, 웹 검색으로 두 문장을 이어 주는 외부 자료를 찾는다. 모델 말을 그대로 믿지 않고 코드가 확인한다:
  - 외부 출처 URL 은 이 호출의 검색 결과에 실제로 나온 것만 남긴다 (모델이 지어낸 URL 은 버린다). 하나도 안 남으면 가설(held).
  - fromA · fromB 는 노트 문장에서 그대로 옮긴 부분이어야 한다 (결론이 두 노트에 근거를 둔다는 표시). 아니면 가설.
  - 결론이 A 나 B 와 거의 같으면 새 지식이 아니다 (known).
  - 모델이 새로 말할 것이 없다 · 노트와 웹이 다르다고 하면 가설.
통과하면 결과를 `generated` 개념(app/schemas/knowledge.py) 으로 만든다: 소스에 A·B 의 페이지를 넣고, 외부 자료는 external 에 둔다.
결과는 hash(제공자, 모델, 프롬프트 버전, 두 문장) 로 디스크에 캐싱한다.
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

from pydantic import ValidationError

from app.schemas.common import Span
from app.schemas.knowledge import Concept, ExternalSource, PageSource
from app.services.llm import LLMError
from app.services.llm.anthropic_llm import WEB_SEARCH_BASIC          # 카드 만들기의 검색 도구: /dev 의 기본과 같은 기본판

from .check import PROBLEMS

PROMPT_VERSION = "newknowledge-llm-4"      # 4: 결론이 입력 문장을 A·B 라벨로 가리키지 않게 (3 과 결과가 같아 3 의 저장 결과는 그대로 쓴다: COMPATIBLE). 2: 검색 한 번 · url·quote 만 / 1: 검색 3번까지 · title·supports 도 모델이 씀. 3: 결과를 구조화 출력이 아니라 submit_knowledge 도구로 받아 결론이 쓰이는 대로 보인다
COMPATIBLE = ("newknowledge-llm-3",)       # 이 prompt 로 만든 저장 결과도 쓴다 (라벨 문제는 확인 단계가 잡는다). 그래야 저장해 둔 카드를 모두 다시 만들지 않는다
SUBMIT = "submit_knowledge"
MAX_EXTERNAL = 3
MAX_SEARCHES = 1                          # 검색 한 번이 약 9초다. 한 번에 9개쯤 받으므로 두 번째는 대개 같은 내용이다
SIMILAR = 0.85          # 결론이 노트 문장과 이만큼 같으면 새 지식이 아니다

SYSTEM = """너는 공부 노트에서 뽑은 두 문장(A, B)과 웹에서 찾은 자료를 합쳐, 사용자가 아직 모르는 새 지식 하나를 만든다.
새 지식 = A 와 B 어느 한쪽에도 쓰여 있지 않고, 둘을 합친 뒤 외부 자료로 이어야 비로소 말할 수 있는 결론이다.

순서: (1) A 와 B 를 읽고 어떤 결론이 가능한지 정한다. (2) 웹 검색으로 그 결론을 이어 주거나 확인해 주는 자료를 찾는다. 검색은 한 번만 할 수 있으니 검색어를 신중히 고른다.
(3) 아래 규칙대로 결과를 만들어 submit_knowledge 도구를 한 번 호출해 제출한다 (일반 글로 답하지 않는다).

규칙:
- conclusion 은 쉬운 말로 쓴다. 해요체로, "~는 ~에요" 처럼 친절하게, 2~4문장. 전문 용어는 처음 나올 때 풀어 쓴다.
- conclusion 은 혼자 읽혀야 한다. 입력 문장을 "A", "B", "A 문장", "위 문장" 처럼 라벨로 가리키지 말고 키워드 이름이나 내용으로 말한다 (읽는 사람은 이 라벨이 무엇인지 모를 수 있다).
- newKeyword 는 이 결론이 다루는 핵심 키워드 하나 (짧은 명사구).
- fromA, fromB 는 결론에 쓴 부분을 A, B 문장에서 한 글자도 바꾸지 않고 그대로 옮긴 것이다 (문장 일부만 옮겨도 된다).
- external 은 실제로 검색해서 본 페이지만 넣는다 (많아야 3개). url 은 검색 결과에 나온 그대로 쓰고, quote 는 그 페이지가 말한 내용을 한 문장으로 옮긴 것이다.
- 노트의 두 문장과 웹 자료가 서로 맞지 않으면 status 를 conflict 로 하고 reason 에 어디가 다른지 한 문장으로 적는다.
- 합쳐도 새로 말할 수 있는 것이 없으면 status 를 no_new_knowledge 로 한다. 노트에 이미 있는 말을 바꿔 쓰는 것은 새 지식이 아니다.
- 지어내지 않는다. 확실하지 않으면 no_new_knowledge 다. status 가 ok 가 아니면 conclusion·newKeyword 는 빈 문자열, external 은 빈 목록이어도 된다.
- status 가 ok 이면 reason 은 빈 문자열이다 (이유는 conclusion 에 이미 있다). 아니면 한 문장으로 쓴다.
입력은 JSON 이다: {"A": {keyword, note, text}, "B": {keyword, note, text}}."""

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["status", "newKeyword", "conclusion", "fromA", "fromB", "external", "reason"],
    "properties": {
        "status": {"type": "string", "enum": ["ok", "no_new_knowledge", "conflict"]},
        "newKeyword": {"type": "string"}, "conclusion": {"type": "string"},
        "fromA": {"type": "string"}, "fromB": {"type": "string"},
        "external": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["url", "quote"],
            "properties": {k: {"type": "string"} for k in ("url", "quote")}}},
        "reason": {"type": "string"},
    },
}


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\*\*|__|`", "", t)).strip()


def _url(u: str) -> str:
    return u.strip().rstrip("/")


def side_sources(*sides: dict) -> list[dict]:
    """요소(A·B)가 기댄 페이지 구간들, 같은 구간은 한 번만. 노트에서 뽑은 요소는 자기 구간 하나이고, '이해함' 으로 받아들인 새 지식(origin=generated)은
    그것이 기댄 구간들(`sources`)이다. 반환: [{noteId, note, start, end, quote}]."""
    out, seen = [], set()
    for x in sides:
        for r in (x.get("sources") or [x]) if x.get("origin") == "generated" else [x]:
            key = (r["noteId"], r["start"], r["end"])
            if key not in seen:
                seen.add(key)
                out.append({"noteId": r["noteId"], "note": r.get("note", ""), "start": r["start"], "end": r["end"], "quote": r["quote"]})
    return out


def merge_external(external: list[dict], *sides: dict) -> list[dict]:
    """새 외부 자료 뒤에 받아들인 새 지식이 기댄 외부 자료를 덧붙인다 (URL 이 같으면 한 번만, 개념의 상한 10개)."""
    out, seen = [], set()
    for e in [*external, *(e for x in sides if x.get("origin") == "generated" for e in x.get("external") or [])]:
        if e["url"] not in seen:
            seen.add(e["url"])
            out.append(e)
    return out[:10]


# 코드 검사의 이유 코드 (계약 AiLinkCardResponse.reasons 와 같은 이름). /dev 화면은 이 글로 보인다
CODE_REASONS = {
    "no_new_knowledge": "합쳐도 새로 말할 수 있는 것이 없다고 판단했다",
    "conflict": "노트의 문장과 웹 자료가 서로 맞지 않는다",
    "conclusion_too_short": "결론이 비었거나 너무 짧다",
    "quote_a_mismatch": "A 문장에서 쓴 부분을 그대로 옮기지 못했다",
    "quote_b_mismatch": "B 문장에서 쓴 부분을 그대로 옮기지 못했다",
    "no_sources": "검색에서 실제로 본 외부 출처가 없다",
    "same_as_note": "결론이 노트 문장과 거의 같아 새 지식이 아니다",
}


def _text(d: dict, key: str) -> str:
    v = d.get(key)
    return v.strip() if isinstance(v, str) else ""


MIN_QUOTE = 4           # 운영의 인용 하한 (공백을 뺀 글자 수). "는" 같은 한 글자는 어디에나 들어 있어 근거가 되지 않는다


def _spaces(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def _quoted(quote: str, text: str, strict: bool) -> bool:
    """quote 가 text 안에 있는가. strict: 이어진 공백 차이만 허용하고 MIN_QUOTE 글자 이상 (계약). 아니면 마크다운 기호도 지우고 본다 (/dev)."""
    if not quote:
        return False
    if strict:
        return len(re.sub(r"\s", "", quote)) >= MIN_QUOTE and _spaces(quote) in _spaces(text)
    return _norm(quote) in _norm(text)


def code_check(res, a_text: str, b_text: str, accept=None, strict: bool = False) -> dict:
    """생성 결과(res: WebResult)를 코드로 검사한다 (모델을 부르지 않는다). /dev 의 생성과 운영의 카드 만들기(POST /link-cards/cards)가 함께 쓴다.
    accept(item) 가 False 인 출처는 지어낸 URL 처럼 버리고 dropped 에 센다 (운영: 안전하지 않은 URL · 요약이 없거나 너무 긴 것).
    strict: 인용(fromA·fromB)을 계약대로 본다 — 이어진 공백 차이만 허용하고(마크다운 기호를 지우지 않는다) 공백을 뺀 MIN_QUOTE 글자 미만은 받지 않는다 (운영).
            /dev 는 기호를 지우고 비교하는 예전 검사 그대로다.
    반환: {status: candidate|held|known, codes[CODE_REASONS 의 키], newKeyword, conclusion, fromA, fromB, external[{url, title, quote}], dropped, reason}."""
    d = res.data if isinstance(res.data, dict) else {}
    codes: list[str] = []
    seen = {_url(s["url"]): s["url"] for s in res.sources}
    titles = {s["url"]: s.get("title", "") for s in res.sources}            # 제목은 모델이 쓰지 않고 검색 결과에서 가져온다
    external, dropped = [], 0
    proposed = d.get("external")
    for e in (proposed if isinstance(proposed, list) else [])[:MAX_EXTERNAL]:
        e = e if isinstance(e, dict) else {}
        real = seen.get(_url(e.get("url") if isinstance(e.get("url"), str) else ""))
        if real is None:
            dropped += 1
        elif all(real != x["url"] for x in external):
            item = {"url": real, "title": (titles.get(real) or "").strip(), "quote": _text(e, "quote")}
            if accept is not None and not accept(item):
                dropped += 1
            else:
                external.append(item)
    conclusion, from_a, from_b = _text(d, "conclusion"), _text(d, "fromA"), _text(d, "fromB")
    status = "candidate"
    if d.get("status") == "no_new_knowledge":
        status, codes = "held", ["no_new_knowledge"]
    elif d.get("status") == "conflict":
        status, codes = "held", ["conflict"]
    else:
        if len(conclusion) < 15:
            status, codes = "held", ["conclusion_too_short"]
        if not _quoted(from_a, a_text, strict):
            status = "held"
            codes.append("quote_a_mismatch")
        if not _quoted(from_b, b_text, strict):
            status = "held"
            codes.append("quote_b_mismatch")
        if not external:
            status = "held"
            codes.append("no_sources")
        if status == "candidate" and any(SequenceMatcher(None, _norm(conclusion), _norm(x)).ratio() >= SIMILAR for x in (a_text, b_text)):
            status, codes = "known", ["same_as_note"]
    return {"status": status, "codes": codes, "newKeyword": _text(d, "newKeyword"), "conclusion": conclusion, "fromA": from_a, "fromB": from_b,
            "external": external, "dropped": dropped, "reason": _text(d, "reason")}


class KnowledgeGenerator:
    def __init__(self, llm, cache_dir: Path | None, tool: str | None = None, checker=None):
        """llm: AnthropicLLM 처럼 complete_web(system, user, schema, name, max_searches, tool) 가 있는 것.
        tool: 검색 도구. 기본은 기본판(web_search_20250305): 같은 쌍에서 동적 필터링판과 결과가 같았고 호출당 입력 토큰이 6분의 1이다 (3천 대 2만)."""
        self.llm, self.cache_dir, self.tool, self.checker = llm, cache_dir, tool, checker      # checker: check.KnowledgeChecker (없으면 확인 단계를 건너뛴다)
        self.prompt_version = PROMPT_VERSION

    @property
    def model(self) -> str:
        return self.llm.model

    def generate(self, a: dict, b: dict, concept_id: str, on_event=None) -> dict:
        """a, b: {keyword, note, noteId, text, start, end, quote}. 반환: {status: candidate|held|known, reasons, ...}.
        on_event(dict): 진행 상황 — cached · start · (모델이 알리는 thinking · search_start · search · search_results · writing) · validating.
        콜백이 예외를 던지면 모델 호출을 멈춘다."""
        emit = on_event or (lambda e: None)
        key, hit = self._cached(a, b)
        if hit is not None:
            emit({"type": "cached"})
            return {**self._dropped_if_unreadable(self._verify(hit, a, b, concept_id, emit), key), "cached": True}
        emit({"type": "start", "model": self.llm.model, "tool": self.tool or ""})
        user = json.dumps({"A": {k: a[k] for k in ("keyword", "note", "text")}, "B": {k: b[k] for k in ("keyword", "note", "text")}},
                          ensure_ascii=False)
        extra = {"on_event": on_event, "submit": SUBMIT} if on_event else {"submit": SUBMIT}   # 결과는 submit_knowledge 도구로 받는다 (쓰이는 대로 보이게)
        res = (self.llm.complete_web(SYSTEM, user, SCHEMA, "new_knowledge", MAX_SEARCHES, self.tool, **extra) if self.tool
               else self.llm.complete_web(SYSTEM, user, SCHEMA, "new_knowledge", MAX_SEARCHES, **extra))
        emit({"type": "validating", "sources": len(res.sources)})
        out = self._check(res, a, b, concept_id)
        self._cache_put(key, out)                                  # 저장하는 것은 확인 전의 결과다 (확인은 따로 캐시하고, 생성을 다시 돌리지 않고 확인만 바꿀 수 있게)
        return {**self._dropped_if_unreadable(self._verify(out, a, b, concept_id, emit), key), "cached": False}

    def _verify(self, out: dict, a: dict, b: dict, concept_id: str, emit) -> dict:
        """코드 검사를 통과한 결과(candidate)를 check.KnowledgeChecker 로 한 번 더 확인한다. 구조 문제(주제 이탈 등)가 있으면 보류, 무관한 출처는 뺀다.
        확인이 실패(LLM 오류)하면 결과를 막지 않고 check.error 만 남긴다 (확인은 선택 단계라서 새 지식 자체를 잃지 않는다)."""
        if self.checker is None or out["status"] != "candidate":
            return out
        emit({"type": "checking"})
        info = {"model": self.checker.model, "promptVersion": self.checker.prompt_version}
        try:
            r = self.checker.check(a, b, out["newKeyword"], out["conclusion"], out["external"])
        except LLMError as e:
            return {**out, "check": {**info, "error": e.kind}}
        info.update(problems=r["problems"], warnings=r["warnings"], reason=r["reason"], dropped=r["dropped"], reach=r["reach"])
        if not r["ok"]:
            return {**out, "status": "held", "reasons": r["problems"] + ([r["reason"]] if r["reason"] else []), "concept": None, "check": info}
        if r["dropped"]:
            kept = self._concept(concept_id, a, b, out["conclusion"], r["external"])
            return {**out, "external": r["external"], "concept": kept, "check": info}
        return {**out, "check": info}

    @staticmethod
    def _check(res, a: dict, b: dict, concept_id: str) -> dict:
        c = code_check(res, a["text"], b["text"])
        status = c["status"]
        reasons = [CODE_REASONS[k] + (f" (지어낸 URL {c['dropped']}개를 버렸다)" if k == "no_sources" and c["dropped"] else "") for k in c["codes"]]
        concept = None
        if status == "candidate":
            try:
                concept = KnowledgeGenerator._concept(concept_id, a, b, c["conclusion"], c["external"])
            except (ValidationError, ValueError) as err:
                status, reasons = "held", [f"개념 형식을 만들지 못했다: {err.errors()[0]['msg'] if isinstance(err, ValidationError) else err}"]
        return {"status": status, "reasons": reasons, "newKeyword": c["newKeyword"], "conclusion": c["conclusion"],
                "fromA": c["fromA"], "fromB": c["fromB"], "external": c["external"], "reason": c["reason"], "concept": concept,
                "searches": res.searches, "model": res.model, "promptVersion": PROMPT_VERSION}

    @staticmethod
    def _concept(concept_id: str, a: dict, b: dict, conclusion: str, external: list[dict]) -> dict:
        """개념 형식으로. 한쪽이 '이해함' 으로 받아들인 새 지식(generated)이면 그것이 기댄 페이지와 외부 자료도 이 개념의 소스가 된다
        (회의록: generated 의 소스에는 도출에 쓴 개념들의 페이지를 모두 넣는다)."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return Concept(
            conceptId=concept_id, origin="generated", explanation=conclusion[:2000],
            sources=[PageSource(noteId=x["noteId"], noteVersion=1, span=Span(startOffset=x["start"], endOffset=x["end"], quote=x["quote"]))
                     for x in side_sources(a, b)],
            external=[ExternalSource(url=e["url"], title=((e.get("title") or "")[:100] or None), retrievedAt=e.get("retrievedAt") or now,
                                     quote=(e.get("quote") or None))
                      for e in merge_external(external, a, b)]).model_dump(mode="json")

    def _key(self, a: dict, b: dict, version: str | None = None) -> str:
        raw = json.dumps([self.llm.provider, self.llm.model, version or self.prompt_version, a["keyword"], a["text"], b["keyword"], b["text"]],
                         ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _cached(self, a: dict, b: dict) -> tuple[str, dict | None]:
        """(저장할 열쇠, 저장된 결과). 지금 prompt 로 만든 것이 없으면 COMPATIBLE 한 이전 prompt 의 것도 쓴다."""
        for version in (self.prompt_version, *COMPATIBLE):
            hit = self._cache_get(self._key(a, b, version))
            if hit is not None:
                return self._key(a, b, version), hit
        return self._key(a, b), None

    def _dropped_if_unreadable(self, res: dict, key: str) -> dict:
        """확인 단계가 '결론이 A·B 라벨로 가리켜 혼자 읽히지 않는다' 고 보류한 카드는 저장해 둔 생성 결과를 버린다: 같은 결과가 다시 나오지 않고 다시 만들 수 있다."""
        if PROBLEMS["selfContained"] in ((res.get("check") or {}).get("problems") or []) and self.cache_dir:
            (self.cache_dir / f"{key}.json").unlink(missing_ok=True)
        return res

    def _cache_get(self, key: str):
        if self.cache_dir and (self.cache_dir / f"{key}.json").exists():
            return json.loads((self.cache_dir / f"{key}.json").read_text(encoding="utf-8"))
        return None

    def _cache_put(self, key: str, value: dict):
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


# ---- 운영의 카드 만들기 (POST /link-cards/cards, profile link-card-llm-1) ----
# /dev 의 KnowledgeGenerator 와 같은 지시문·검사·확인을 쓰되, 디스크(캐시·받아들인 지식)를 읽거나 쓰지 않고 요청 하나로 끝낸다.
# 돈이 드는 호출은 요청마다 생성 1번(웹 검색 max_uses=MAX_SEARCHES)과 확인 1번뿐이다. 다시 부르지 않는다 (SDK 자동 재시도도 0).

CHECK_CODES = {"onTopic": "off_topic", "bothUsed": "one_sided", "newInfo": "no_new_info", "selfContained": "not_self_contained"}


def link_card(llm, checker, a: dict, b: dict, call=None, accept=None) -> dict:
    """a, b: {keyword, note(노트 제목), text}. llm: complete_web 이 있는 것 (anthropic). checker: check.KnowledgeChecker (cache_dir 없이).
    call(kind, fn): 돈이 드는 호출을 감싼다 (kind = generate | check). fn(남은 초) 를 부른다. 상한·동시 호출 자리·마감은 부르는 쪽이 정한다.
    accept(item): 운영에서 쓸 수 없는 출처를 버린다 (code_check).
    생성의 LLMError 는 그대로 올라간다 (요청 전체의 오류: pause_turn·검색 상한 초과도 invalid_output). 확인의 LLMError 는 held + check_unavailable 이다.
    반환: {status: ready|held|known, codes, newKeyword, conclusion, fromA, fromB, sources[{url, title, quote, support}], dropped, reach, warnings[code],
           reason, checked(확인 단계가 답했나), result(생성의 WebResult)}."""
    call = call or (lambda kind, fn: fn(None))
    user = json.dumps({"A": {k: a[k] for k in ("keyword", "note", "text")}, "B": {k: b[k] for k in ("keyword", "note", "text")}}, ensure_ascii=False)
    # pause_turn 을 이어 보내지 않는다 (resume=False): 이어 보내면 생성 한 번이 모델 요청·검색 여러 번이 된다. 남은 시간을 이 호출의 제한 시간으로 넘긴다
    res = call("generate", lambda left: llm.complete_web(SYSTEM, user, SCHEMA, "new_knowledge", MAX_SEARCHES, WEB_SEARCH_BASIC, submit=SUBMIT,
                                                         resume=False, timeout=left))
    if not isinstance(res.data, dict):
        raise LLMError("invalid_output", "not an object")
    if res.searches > MAX_SEARCHES:                     # 상한을 넘겨 검색한 답은 카드로 내보내지 않는다
        raise LLMError("invalid_output", f"searches={res.searches}")
    c = code_check(res, a["text"], b["text"], accept, strict=True)
    out = {"status": c["status"], "codes": c["codes"], "newKeyword": c["newKeyword"], "conclusion": c["conclusion"], "fromA": c["fromA"],
           "fromB": c["fromB"], "sources": [], "dropped": c["dropped"], "reach": None, "warnings": [], "reason": c["reason"], "checked": False,
           "result": res}
    if c["status"] != "candidate":
        return out
    try:
        r = call("check", lambda left: checker.check(a, b, c["newKeyword"], c["conclusion"], c["external"]))
    except LLMError:
        return {**out, "status": "held", "codes": ["check_unavailable"], "reason": ""}
    codes = [code for k, code in CHECK_CODES.items() if not r["flags"][k]]
    if not r["external"] and c["external"]:
        codes.append("unsupported_sources")
    warnings = (["note_may_be_wrong"] if r["flags"]["noteError"] else []) + (["conclusion_may_be_wrong"] if not r["flags"]["correct"] else [])
    done = {**out, "dropped": c["dropped"] + len(r["dropped"]), "reach": r["reach"], "reason": r["reason"], "checked": True}
    if codes:
        return {**done, "status": "held", "codes": codes}
    ranked = sorted(zip(r["external"], r["supports"]), key=lambda x: 0 if x[1] == "yes" else 1)       # yes → partly (같으면 모델이 낸 순서)
    return {**done, "status": "ready", "codes": [], "warnings": warnings, "sources": [{**e, "support": s} for e, s in ranked]}
