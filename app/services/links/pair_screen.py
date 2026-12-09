"""후보 쌍이 합쳐서 새 지식이 될 만한지 LLM 으로 거른다 (선택). 외부 지식을 찾기 전에 쓴다.

두 문장(A, B)과 일반 상식으로 둘 어느 쪽에도 없는 구체적이고 맞는 결론이 나오는지를 다섯 라벨로 묻는다.
  useful · vague · redundant · unrelated · unusable
실제 노트 275쌍에서 AI 라벨러와 비교했을 때 useful 로 고른 쌍의 35~44% 가 라벨러도 useful 이라 했다 (거르지 않으면 11%).
라벨러가 useful 이라 한 것의 40~50% 만 찾는다 — 놓치는 쌍이 있다. 자동 재시도는 없고, 빠뜨린 쌍만 작은 묶음으로 한 번 더 묻는다.
결과는 hash(제공자, 모델, 프롬프트 버전, 두 문장) 로 디스크에 캐싱한다 (cache_dir 이 있을 때만).

내부 operation(screenLinkPairs, contract_screen)은 캐시 없이 쓰고, 한 묶음의 모델 출력만 어긋난 것(모양이 깨짐·거절·끊긴 답,
useful 인데 결론이 비었거나 max_conclusion 을 넘음)을 오류로 올리지 않고 그 쌍을 다시 묻는다. 그래도 답이 없으면 unsure 다.
제공자 오류·한도·시간 초과는 그대로 올린다. /dev 는 기본값(캐시 있음, 출력 오류를 그대로 올림)으로 쓴다.
"""

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.services.llm import LLMError

PROMPT_VERSION = "pairscreen-llm-1"
LABELS = ["useful", "vague", "redundant", "unrelated", "unusable"]
UNSURE = "unsure"
OUTPUT_ERRORS = ("invalid_output", "refusal")      # 그 호출의 모델 출력만 어긋난 것. 나머지 LLMError 는 제공자 쪽 문제다
CONTRACT_MAX_CONCLUSION = 500                       # AiLinkScreenResult.conclusion maxLength
WORKERS = 8            # 묶음(10쌍)을 동시에 묻는 수. 90쌍이면 묶음 9개: 4개씩이면 3번 기다리고 8개면 2번 (모델 호출 한 번이 2~3초)

SYSTEM = """You screen pairs of statements taken from a student's Korean/English lecture notes (two different notes, two different keywords).
For EACH pair decide whether combining statement A and statement B (plus ordinary well-established general knowledge) can produce a NEW piece of knowledge for the student. Choose exactly one label:
- useful: combining them yields a specific, correct conclusion that is stated in neither statement alone and is non-trivial (e.g. a chain of reasoning A->B->C, a meaningful comparison/contrast, applying a general principle from one to the case in the other, one supplying a missing condition/step for the other).
- vague: they are about related things but the only thing you can say is generic ("both concern X", "X is related to Y"); no specific conclusion.
- redundant: one statement already says (essentially) what the other says or what the combination would conclude; nothing new.
- unrelated: no meaningful connection (shared word only, different senses of a word, different subjects).
- unusable: a statement is a fragment / cannot be understood on its own (e.g. a bare heading, a table cell, a title, a course-admin line), so no judgment is possible.
If the label is useful, also give the new conclusion in ONE short sentence (Korean); if it would be factually wrong or you are unsure it is correct, do not label useful. Be strict: when in doubt between useful and vague, choose vague. Return one result per id."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["results"], "properties": {"results": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["id", "label", "conclusion"],
    "properties": {"id": {"type": "string"}, "label": {"type": "string", "enum": LABELS}, "conclusion": {"type": "string"}}}}}}


class PairScreen:
    def __init__(self, llm, cache_dir: Path | None, batch: int = 10, retry_bad_output: bool = False, max_conclusion: int | None = None):
        self.llm, self.cache_dir, self.batch = llm, cache_dir, batch
        self.prompt_version = PROMPT_VERSION
        self.retry_bad_output = retry_bad_output        # 묶음의 출력 오류를 올리지 않고 그 쌍들을 빠뜨린 것으로 본다
        self.max_conclusion = max_conclusion            # useful 의 결론은 1~이 글자 수여야 받는다 (아니면 빠뜨린 것으로 본다)

    @property
    def model(self) -> str:
        return self.llm.model

    def screen(self, pairs: list[dict], on_event=None, stats: dict | None = None) -> dict[str, dict]:
        """pairs: [{id, a: {keyword, text}, b: {keyword, text}}] → id → {label, conclusion, cached}.
        모델이 빠뜨린 쌍은 한 번만 더 묻고, 그래도 없으면 label 이 unsure 다.
        on_event(dict) (여러 묶음이 병렬이라 여러 스레드에서 불린다): pair(id, field: label|conclusion, delta|value) — 쓰이는 대로,
        pair_done(id, label, conclusion, cached) — 그 쌍이 확정됐을 때. 저장된 쌍은 시작하자마자 pair_done 이다. 콜백이 예외를 던지면 모델 호출을 멈춘다.
        stats (dict) 를 주면 이 호출의 모델 호출을 센다: calls, model(제공자가 알려 준 마지막 모델 id), usage(모든 호출이 토큰 수를 알려 줬을 때만
        {"input_tokens", "output_tokens"} 합, 아니면 None)."""
        emit = on_event or (lambda e: None)
        meter = _Meter(stats)
        out: dict[str, dict] = {}
        todo = []
        for p in pairs:
            hit = self._cache_get(self._key(p))
            if hit is not None:
                out[p["id"]] = {**hit, "cached": True}
                emit({"type": "pair_done", "id": p["id"], "label": hit["label"], "conclusion": hit["conclusion"], "cached": True})
            else:
                todo.append(p)
        for size in (self.batch, 3):
            if not todo:
                break
            chunks = [todo[i:i + size] for i in range(0, len(todo), size)]
            with ThreadPoolExecutor(min(WORKERS, len(chunks))) as ex:
                for part in ex.map(lambda c: self._call(c, on_event, meter), chunks):
                    for p, res in part:
                        if res is not None:
                            self._cache_put(self._key(p), res)
                            out[p["id"]] = {**res, "cached": False}
                            emit({"type": "pair_done", "id": p["id"], "label": res["label"], "conclusion": res["conclusion"], "cached": False})
            todo = [p for p in todo if p["id"] not in out]
        for p in todo:
            out[p["id"]] = {"label": UNSURE, "conclusion": "", "cached": False}
            emit({"type": "pair_done", "id": p["id"], "label": UNSURE, "conclusion": "", "cached": False})
        return out

    def _call(self, chunk: list[dict], on_event=None, meter=None):
        try:
            result = self._ask(chunk, on_event)
        except LLMError as e:
            if self.retry_bad_output and e.kind in OUTPUT_ERRORS:
                return [(p, None) for p in chunk]
            raise
        if meter is not None:
            meter.add(result)
        data = result.data
        got = {r["id"]: r for r in data.get("results", []) if isinstance(r, dict) and r.get("label") in LABELS}
        return [(p, self._accept(got.get(p["id"]))) for p in chunk]

    def _accept(self, r: dict | None) -> dict | None:
        if r is None:
            return None
        res = {"label": r["label"], "conclusion": str(r.get("conclusion", "")).strip()}
        if self.max_conclusion is not None and res["label"] == "useful" and not 1 <= len(res["conclusion"]) <= self.max_conclusion:
            return None
        return res

    def _ask(self, chunk: list[dict], on_event=None):
        user = "\n\n".join(f"id: {p['id']}\nA [{p['a']['keyword']}]: {p['a']['text']}\nB [{p['b']['keyword']}]: {p['b']['text']}" for p in chunk)
        if on_event and hasattr(self.llm, "stream_json"):
            ids: dict[int, str] = {}                             # 결과 배열의 몇 번째가 어느 쌍인지: results.N.id 가 끝나면 안다
            valid = {p["id"] for p in chunk}

            def listener(e):
                parts = e["path"].split(".")
                if len(parts) != 3 or parts[0] != "results" or not parts[1].isdigit():
                    return
                i, field = int(parts[1]), parts[2]
                if field == "id" and "value" in e:
                    ids[i] = e["value"]
                elif field in ("label", "conclusion") and ids.get(i) in valid:
                    on_event({"type": "pair", "id": ids[i], "field": field, **{k: e[k] for k in ("delta", "value") if k in e}})
            return self.llm.stream_json(SYSTEM, user, SCHEMA, "pair_screen", on_event=listener)
        return self.llm.complete_json(SYSTEM, user, SCHEMA, "pair_screen")

    def _key(self, p: dict) -> str:
        raw = json.dumps([self.llm.provider, self.llm.model, self.prompt_version, p["a"]["keyword"], p["a"]["text"],
                          p["b"]["keyword"], p["b"]["text"]], ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _cache_get(self, key: str):
        if self.cache_dir and (self.cache_dir / f"{key}.json").exists():
            return json.loads((self.cache_dir / f"{key}.json").read_text(encoding="utf-8"))
        return None

    def _cache_put(self, key: str, value: dict):
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class _Meter:
    """한 screen 호출의 모델 호출 수·실제 모델 id·토큰 합. 묶음이 여러 스레드에서 끝나므로 잠근다."""

    def __init__(self, stats: dict | None):
        self.stats, self._lock = stats, threading.Lock()
        if stats is not None:
            stats.update(calls=0, model=None, usage={"input_tokens": 0, "output_tokens": 0})

    def add(self, result):
        if self.stats is None:
            return
        with self._lock:
            s = self.stats
            s["calls"] += 1
            s["model"] = getattr(result, "model", None) or s["model"]
            u = getattr(result, "usage", None)
            if s["usage"] is not None and u:
                s["usage"] = {k: s["usage"][k] + u[k] for k in ("input_tokens", "output_tokens")}
            else:
                s["usage"] = None


def contract_screen(llm) -> PairScreen:
    """내부 operation(screenLinkPairs)이 쓰는 선별: 캐시 없음, 출력이 어긋난 쌍은 다시 묻고 끝내 unsure, useful 결론은 계약 길이 안."""
    return PairScreen(llm, None, retry_bad_output=True, max_conclusion=CONTRACT_MAX_CONCLUSION)
