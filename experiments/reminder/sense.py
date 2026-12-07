"""같은 낱말이지만 과목마다 뜻이 다른 키워드를 거르는 방법 셋을 같은 후보로 견준다. 표시 기준의 6번(sense.min_topic_overlap, sense.min_key_context)이 지금의 방법이고,
쌍마다 "같은 개념인가"를 가리는 결정적 규칙과 Decisions 질문이 대안이다.

  python -m experiments.reminder.sense rules    --out OUT --run <회차>
  python -m experiments.reminder.sense decide   --out OUT --run <회차> [--dry-run] [--workers 8]
  python -m experiments.reminder.sense evaluate --out OUT --run <회차> [--arm <이름>] [--baseline-config experiments/reminder/configs/production.json]

입력은 OUT/rounds/<회차>/marks.json 이다. 6번 기준을 끄고 상한 없이(max_marks 1000) 후보를 전부 낸 회차(configs 의 ns-all)를 쓰고,
같은 폴더의 items.json, verdicts-<제공자>.json 에 세 모델의 표시 판정이 붙어 있어야 evaluate 가 돈다. 후보의 문항 id 는 items.item_id 와 같다.

rules     후보마다 app.services.reasoning.identity.judge(left, right, 1.0, strict) 를 strict 가 True·False 로 부른다 (BE 의 verifyBridgeIdentity·decideConceptMerges 가 쓰는 규칙).
          Side 는 api/v1/reasoning.py 의 _identity 와 같게 채운다: label·surface 는 그 노트의 키워드 표기(언급의 원문), topic_id 는 노트의 과목, quote 는 그 문장,
          document 는 노트 본문, context 는 그 노트의 명사구 후보 전체(loose_key). 추출기는 prepare.py 와 같은 설정으로 한 번만 올린다.
          결과 sense-rules.json: {문항 id: {"strict": "same|uncertain|different", "loose": ...}}
decide    후보마다 OpenAI Decisions 요청 하나(질문 둘: sense, explains). 모델은 환경 변수 AI_DECISIONS_MODEL, 없으면 concepts.judge.DEFAULT_MODEL.
          요청마다 OUT/sense/cache/<sha256(모델, PROMPT_VERSION, 입력 글, 질문)>.json 에 저장하고 오류는 저장하지 않는다. 한도·시간 초과·제공자 오류는 간격을 늘려 세 번까지 다시 부르고
          그래도 안 되면 그 후보는 답 없음(null)이다. 결과 sense-decisions.json: {"model", "prompt_version", "items": {문항 id: {"sense", "explains", "seconds", "cached"[, "tokens"]}}, "stats"}.
          --dry-run 은 호출 없이 요청 수와 캐시에 있는 수만 보인다.
evaluate  실제 서버의 차례대로 계산한다: 노트마다 후보(rank.current 순서 그대로) -> 팔의 거르기 -> 앞에서 max_marks(5)개 = 보인 표시. 팔은
          none, rule6, identity-strict, identity-loose, dec(t), dec2(t,u), rule6+dec(t), rule6+dec2(t,u). Decisions 답이 없는 후보는 dec 팔에서 6번 기준의 결과를 따른다.
          rule6 은 --baseline-config 로 criteria.candidates 를 다시 계산해 그 결과에 든 문항 id 만 남긴 것이다 (후보 쪽 문항에 없는 id 는 rule6_unmatched 로 센다).
          --arm 이 없으면 모든 팔의 표를 내고 고른 팔을 표시한다: none·rule6 을 뺀 팔 가운데 정밀도가 rule6 이상인 것 중 양이 가장 큰 것,
          같으면 정밀도가 높은 것, 질문이 적은 것(identity < dec < dec2, rule6+ 는 뒤의 것과 같게 센다), 문턱이 낮은 것, rule6+ 가 없는 것 순.
          결과 sense-eval.json (--arm 이면 sense-eval-arm.json). 수치만 담는다: 키워드·제목·문장은 쓰지 않는다.
"""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from experiments.reminder import criteria as C
from experiments.reminder import items as I
from experiments.reminder import judge as J
from experiments.reminder import prepare as P

PROMPT_VERSION = "reminder-sense-1"
MODEL_ENV = "AI_DECISIONS_MODEL"
RETRIES = 3
BACKOFF_S = (2.0, 5.0, 15.0)            # 다시 부르기 전에 기다리는 시간 (세 번)
RETRY_KINDS = ("rate_limit", "timeout", "provider")
CLIENT_TIMEOUT_S = 60.0
WORKERS = 8
SHOWN_CAP = 5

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

DEC_THRESHOLDS = tuple(round(i / 10, 1) for i in range(1, 10))
DEC2_SENSE = (0.3, 0.5, 0.7, 0.9)
DEC2_EXPLAINS = (0.3, 0.5, 0.7)
VERDICT_NAMES = ("same", "uncertain", "different")
PROVIDERS_INDEPENDENT = ("anthropic", "google")         # 거르는 쪽(OpenAI 모델)과 다른 회사의 두 모델


# ---------------------------------------------------------------- 후보 (marks.json)

def candidate_id(note_id: str, mark: dict) -> str:
    """후보의 문항 id. items.mark_items 와 같다."""
    return I.item_id(note_id, mark["key"], mark["source"]["noteId"], mark["source"]["sentence"]["start"])


def ordered_candidates(marks: dict) -> list[tuple[str, list[tuple[str, dict]]]]:
    """[(지금 노트 id, [(문항 id, 표시)])]. marks.json 에 든 순서 그대로(rank.current 정렬)."""
    return [(nid, [(candidate_id(nid, m), m) for m in ms]) for nid, ms in marks["marks"].items()]


def read_run(out: Path, run: str) -> dict:
    path = out / "rounds" / run / "marks.json"
    if not path.exists():
        raise SystemExit(f"{path} 가 없다")
    marks = P.read_json(path)
    ids = [i for _, rows in ordered_candidates(marks) for i, _ in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("후보의 문항 id 가 겹친다")
    return marks


def warn_unlisted(out: Path, run: str, ids: list[str]):
    """후보 가운데 items.json 에 없는 것(표본에서 잘린 것)이 있으면 알린다. 그 후보는 라벨이 없다."""
    path = out / "rounds" / run / "items.json"
    if path.exists():
        listed = {i["id"] for i in P.read_json(path)}
        missing = sum(1 for i in ids if i not in listed)
        if missing:
            print(f"경고: 후보 {missing}개가 items.json 에 없다 (라벨 없음)", file=sys.stderr)


# ---------------------------------------------------------------- rules

def mention_surface(note: dict, key: str, start=None, end=None) -> str | None:
    """노트의 key 개념의 언급 원문. start·end(UTF-16)가 주어지면 그 구간 안의 첫 언급, 없으면 첫 언급."""
    concept = next((c for c in note["concepts"] if c["key"] == key), None)
    if concept is None or not concept["mentions"]:
        return None
    ms = sorted(concept["mentions"], key=lambda m: (m["start"], m["end"]))
    if start is not None:
        inside = [m for m in ms if start <= m["start"] and m["end"] <= end]
        if inside:
            return inside[0]["surface"]
    return ms[0]["surface"]


def concept_label(note: dict, key: str) -> str | None:
    return next((c["label"] for c in note["concepts"] if c["key"] == key), None)


def load_extractor():
    """prepare.extract_all 과 같은 설정의 추출기. 명사구 후보(candidates)는 IDF 와 무관해 IDF 는 올리지 않는다."""
    from app.core.config import EXTRACT_PROFILES
    from app.services.concepts import ConceptExtractor
    return ConceptExtractor(EXTRACT_PROFILES[P.PROFILE].concepts)


class NoteContext:
    """노트 id -> 그 노트의 명사구 후보 전체(loose_key). 노트마다 한 번만 만든다. api/v1/reasoning.py 의 note_context 와 같다."""

    def __init__(self, extractor, notes_by_id: dict):
        from app.services.links.corpus import loose_key
        self._loose, self.extractor, self.notes = loose_key, extractor, notes_by_id
        self._cache: dict[str, frozenset] = {}

    def __call__(self, note_id: str) -> frozenset:
        if note_id not in self._cache:
            cands = self.extractor.candidates(self.notes[note_id]["body"])
            self._cache[note_id] = frozenset(self._loose(c.key) for c in cands)
        return self._cache[note_id]


def sides(mark: dict, cur: dict, old: dict, context) -> tuple:
    """(지금 노트 쪽, 예전 노트 쪽) Side. similarity 는 표기가 같아 1.0 이다."""
    from app.services.reasoning.identity import Side
    key, s = mark["key"], mark["source"]
    left = Side(concept_label(cur, key) or mark["label"],
                mention_surface(cur, key, mark["current"]["start"], mark["current"]["end"]) or mark["current"]["surface"],
                cur["topic"], mark["current"]["sentence"]["text"], cur["body"], context(cur["id"]))
    right = Side(concept_label(old, key) or mark["label"],
                 mention_surface(old, key, s["sentence"]["start"], s["sentence"]["end"]) or mark["label"],
                 old["topic"], s["sentence"]["text"], old["body"], context(old["id"]))
    return left, right


def identity_rules(marks: dict, notes_by_id: dict, context) -> dict[str, dict]:
    from app.services.reasoning.identity import judge
    out = {}
    for nid, rows in ordered_candidates(marks):
        cur = notes_by_id[nid]
        for iid, m in rows:
            left, right = sides(m, cur, notes_by_id[m["source"]["noteId"]], context)
            out[iid] = {"strict": judge(left, right, 1.0, True).decision, "loose": judge(left, right, 1.0, False).decision}
    return out


def distribution(rules: dict[str, dict]) -> dict:
    return {mode: {v: sum(1 for r in rules.values() if r[mode] == v) for v in VERDICT_NAMES} for mode in ("strict", "loose")}


def cmd_rules(args) -> int:
    marks = read_run(args.out, args.run)
    notes_by_id = {n["id"]: n for n in P.load_notes(args.out)}
    context = NoteContext(load_extractor(), notes_by_id)
    rules = identity_rules(marks, notes_by_id, context)
    warn_unlisted(args.out, args.run, list(rules))
    path = args.out / "rounds" / args.run / "sense-rules.json"
    P.write_json(path, rules)
    print(f"회차 {args.run}: 후보 {len(rules)}개")
    for mode, d in distribution(rules).items():
        print(f"  {mode:6s} " + "  ".join(f"{v} {d[v]}" for v in VERDICT_NAMES))
    print(f"저장: {path}")
    return 0


# ---------------------------------------------------------------- decide

def decision_model() -> str:
    from app.services.concepts.judge import DEFAULT_MODEL
    return os.environ.get(MODEL_ENV) or DEFAULT_MODEL


def input_text(mark: dict, cur: dict) -> str:
    s = mark["source"]
    return (f"KEYWORD: {mark['label']}\n"
            f"CURRENT NOTE ({cur['topicName']} / {cur['title']}): {I.clip(mark['current']['sentence']['text'])}\n"
            f"EARLIER NOTE ({s['topicName']} / {s['title']}): {I.clip(s['sentence']['text'])}")


def questions_for(label: str) -> list[dict]:
    return [{"type": "predicate", "instructions": t.format(k=label)} for t in QUESTION_TEMPLATES]


def cache_key(model: str, text: str, questions: list[dict]) -> str:
    raw = json.dumps([model, PROMPT_VERSION, text, questions], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_probability(answer) -> float:
    """concepts.judge 의 _criteria_probability 와 거절 처리와 같다: 거절이면 0.0, 아니면 predicate 의 확률."""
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


class UsageTap:
    """client.decisions.create 의 응답에서 토큰 사용량을 따로 받아 둔다 (create_answers 는 answers 만 돌려준다). 스레드마다 따로 쓴다."""

    def __init__(self, client):
        self._client, self._local = client, threading.local()
        outer = self

        class _Decisions:
            def create(self, **kwargs):
                response = outer._client.decisions.create(**kwargs)
                outer._local.usage = usage_of(response)
                return response

        self.decisions = _Decisions()

    def take(self):
        usage, self._local.usage = getattr(self._local, "usage", None), None
        return usage


class AuthError(Exception):
    pass


def ask(tap: UsageTap, model: str, text: str, questions: list[dict], sleep=time.sleep) -> dict:
    """요청 하나. {"answers": {sense, explains} | None, "seconds", "tokens", "error"}. 한도·시간 초과·제공자 오류는 RETRIES 번까지 다시 부른다."""
    from app.services.concepts.judge import create_answers
    from app.services.llm import LLMError
    error = None
    for attempt in range(RETRIES + 1):
        if attempt:
            sleep(BACKOFF_S[min(attempt, len(BACKOFF_S)) - 1])
        t0 = time.monotonic()
        try:
            answers = create_answers(tap, model, text, questions)
            probs = {name: read_probability(a) for name, a in zip(QUESTION_NAMES, answers)}
        except LLMError as e:
            if e.kind == "auth":
                raise AuthError(str(e)) from e
            error = e.kind
            if e.kind in RETRY_KINDS:
                continue
            break
        except (TypeError, ValueError, AttributeError):
            error = "invalid_output"
            break
        return {"answers": probs, "seconds": round(time.monotonic() - t0, 3), "tokens": tap.take(), "error": None}
    return {"answers": None, "seconds": None, "tokens": None, "error": error}


def cache_path(out: Path, key: str) -> Path:
    return out / "sense" / "cache" / f"{key}.json"


def read_cache(path: Path):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if all(isinstance(d.get(n), (int, float)) for n in QUESTION_NAMES):
            return d
    except (OSError, ValueError):
        pass
    return None


def percentile(values: list[float], q: float):
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def decision_stats(items: dict) -> dict:
    secs = [v["seconds"] for v in items.values() if v["seconds"] is not None and v["sense"] is not None]
    toks = [v["tokens"] for v in items.values() if v.get("tokens")]
    stats = {"requests": len(items), "cached": sum(1 for v in items.values() if v["cached"]),
             "no_answer": sum(1 for v in items.values() if v["sense"] is None),
             "latency_median": statistics.median(secs) if secs else None, "latency_p90": percentile(secs, 0.9)}
    if toks:
        stats["tokens"] = {"input": sum(t.get("input", 0) for t in toks), "output": sum(t.get("output", 0) for t in toks), "requests": len(toks)}
    return stats


def requests_of(marks: dict, notes_by_id: dict, model: str) -> dict[str, dict]:
    """문항 id -> {"text", "questions", "key"(캐시 키)}."""
    out = {}
    for nid, rows in ordered_candidates(marks):
        for iid, m in rows:
            text = input_text(m, notes_by_id[nid])
            questions = questions_for(m["label"])
            out[iid] = {"text": text, "questions": questions, "key": cache_key(model, text, questions)}
    return out


def run_decide(out: Path, run: str, marks: dict, notes_by_id: dict, client, model: str, workers: int = WORKERS, sleep=time.sleep) -> dict:
    reqs = requests_of(marks, notes_by_id, model)
    tap = UsageTap(client)
    lock = threading.Lock()
    state = {"auth": None}

    def one(iid: str) -> dict:
        r = reqs[iid]
        path = cache_path(out, r["key"])
        hit = read_cache(path)
        if hit is not None:
            return {"sense": hit["sense"], "explains": hit["explains"], "seconds": hit.get("seconds"), "cached": True,
                    **({"tokens": hit["tokens"]} if hit.get("tokens") else {})}
        if state["auth"]:
            return {"sense": None, "explains": None, "seconds": None, "cached": False}
        try:
            got = ask(tap, model, r["text"], r["questions"], sleep)
        except AuthError as e:
            with lock:
                state["auth"] = state["auth"] or str(e)
            return {"sense": None, "explains": None, "seconds": None, "cached": False}
        if got["answers"] is None:                      # 오류는 캐시하지 않는다
            return {"sense": None, "explains": None, "seconds": None, "cached": False}
        P.write_json(path, {**got["answers"], "seconds": got["seconds"], **({"tokens": got["tokens"]} if got["tokens"] else {})})
        return {**got["answers"], "seconds": got["seconds"], "cached": False, **({"tokens": got["tokens"]} if got["tokens"] else {})}

    ids = list(reqs)
    with ThreadPoolExecutor(max(1, workers)) as pool:
        items = dict(zip(ids, pool.map(one, ids)))
    if state["auth"]:
        raise SystemExit(f"OpenAI 인증 오류로 멈춘다 (캐시에 든 답은 남아 있다): {state['auth']}")
    result = {"model": model, "prompt_version": PROMPT_VERSION, "items": items, "stats": decision_stats(items)}
    P.write_json(out / "rounds" / run / "sense-decisions.json", result)
    return result


def cmd_decide(args) -> int:
    marks = read_run(args.out, args.run)
    notes_by_id = {n["id"]: n for n in P.load_notes(args.out)}
    model = decision_model()
    reqs = requests_of(marks, notes_by_id, model)
    cached = sum(1 for r in reqs.values() if read_cache(cache_path(args.out, r["key"])) is not None)
    warn_unlisted(args.out, args.run, list(reqs))
    if args.dry_run:
        print(f"회차 {args.run}: 요청 {len(reqs)}개 (후보 하나에 요청 하나, 질문 {len(QUESTION_NAMES)}개), 캐시에 있는 것 {cached}개, 새로 부를 것 {len(reqs) - cached}개")
        return 0
    import openai
    from experiments import env as E
    E.load_env()
    client = openai.OpenAI(api_key=E.require_key("openai"), max_retries=0, timeout=CLIENT_TIMEOUT_S)
    res = run_decide(args.out, args.run, marks, notes_by_id, client, model, args.workers)
    s = res["stats"]
    print(f"회차 {args.run}: 요청 {s['requests']}개 (캐시 {s['cached']}개), 답 없음 {s['no_answer']}개, "
          f"지연 중앙값 {s['latency_median']} 초, p90 {s['latency_p90']} 초" + (f", 토큰 {s['tokens']}" if "tokens" in s else ""))
    print(f"저장: {args.out / 'rounds' / args.run / 'sense-decisions.json'}")
    return 0


# ---------------------------------------------------------------- 팔

@dataclass(frozen=True)
class Arm:
    name: str
    kind: str                       # none | rule6 | identity | dec | dec2
    rule6: bool = False             # rule6+dec(t), rule6+dec2(t,u)
    mode: str | None = None         # identity: strict | loose
    t: float | None = None
    u: float | None = None

    @property
    def questions(self) -> int:
        return {"none": 0, "rule6": 0, "identity": 0, "dec": 1, "dec2": 2}[self.kind]

    @property
    def needs_rules(self) -> bool:
        return self.kind == "identity"

    @property
    def needs_decisions(self) -> bool:
        return self.kind in ("dec", "dec2")


def _num(x: float) -> str:
    return f"{x:g}"


def arm_named(kind: str, rule6=False, mode=None, t=None, u=None) -> Arm:
    if kind == "none":
        name = "none"
    elif kind == "rule6":
        name = "rule6"
    elif kind == "identity":
        name = f"identity-{mode}"
    elif kind == "dec":
        name = f"{'rule6+' if rule6 else ''}dec({_num(t)})"
    else:
        name = f"{'rule6+' if rule6 else ''}dec2({_num(t)},{_num(u)})"
    return Arm(name, kind, rule6, mode, t, u)


_ARM = re.compile(r"^(?:(?P<r6>rule6)\+)?(?:(?P<dec>dec)\(\s*(?P<t1>[0-9.]+)\s*\)|(?P<dec2>dec2)\(\s*(?P<t2>[0-9.]+)\s*,\s*(?P<u2>[0-9.]+)\s*\))$")


def parse_arm(name: str) -> Arm:
    name = name.strip()
    if name in ("none", "rule6"):
        return arm_named(name)
    if name in ("identity-strict", "identity-loose"):
        return arm_named("identity", mode=name.split("-")[1])
    m = _ARM.match(name)
    if not m:
        raise SystemExit(f"모르는 팔 이름: {name}")
    try:
        if m.group("dec"):
            return arm_named("dec", rule6=bool(m.group("r6")), t=float(m.group("t1")))
        return arm_named("dec2", rule6=bool(m.group("r6")), t=float(m.group("t2")), u=float(m.group("u2")))
    except ValueError:
        raise SystemExit(f"모르는 팔 이름: {name}")


def all_arms() -> list[Arm]:
    arms = [arm_named("none"), arm_named("rule6"), arm_named("identity", mode="strict"), arm_named("identity", mode="loose")]
    arms += [arm_named("dec", t=t) for t in DEC_THRESHOLDS]
    arms += [arm_named("dec2", t=t, u=u) for t in DEC2_SENSE for u in DEC2_EXPLAINS]
    arms += [arm_named("dec", rule6=True, t=t) for t in DEC_THRESHOLDS]
    arms += [arm_named("dec2", rule6=True, t=t, u=u) for t in DEC2_SENSE for u in DEC2_EXPLAINS]
    return arms


def keep_function(arm: Arm, rule6_ids: set, rules: dict | None, decisions: dict | None):
    """문항 id -> 이 팔이 그 후보를 남기는가. Decisions 의 답이 없으면 6번 기준의 결과를 따른다."""
    def dec_pass(iid: str):
        d = (decisions or {}).get(iid)
        if d is None or d.get("sense") is None:
            return None
        if arm.kind == "dec":
            return d["sense"] >= arm.t
        if d.get("explains") is None:
            return None
        return d["sense"] >= arm.t and d["explains"] >= arm.u

    def keep(iid: str) -> bool:
        if arm.kind == "none":
            return True
        if arm.kind == "rule6":
            return iid in rule6_ids
        if arm.kind == "identity":
            return rules[iid][arm.mode] == "same"
        got = dec_pass(iid)
        if got is None:
            return iid in rule6_ids
        return got and (iid in rule6_ids if arm.rule6 else True)

    return keep


# ---------------------------------------------------------------- 라벨과 계산

def load_labels(out: Path, run: str) -> dict:
    """표시 판정 -> {"labels": {문항 id: {"passed", "fail_reason", "independent"}}, "judgment", "kept"}. 집계 규칙은 judge.aggregate 와 같다."""
    run_dir = out / "rounds" / run
    items = P.read_json(run_dir / "items.json")
    answers = {}
    for p in J.PROVIDERS:
        path = run_dir / f"verdicts-{p}.json"
        if not path.exists():
            raise SystemExit(f"{path} 가 없다. 표시 판정(judge)이 끝나야 한다")
        answers[p] = {v["id"]: v["answer"] for v in P.read_json(path)}
    agg = J.aggregate(items, answers)
    if agg["judgment"] != "valid":
        raise SystemExit("표시 판정이 성립하지 않는다 (남은 모델이 둘 미만)")
    indep_ok = all(not agg["models"][p]["excluded"] for p in PROVIDERS_INDEPENDENT)
    labels = {}
    for iid, r in agg["items"].items():
        both = None
        if indep_ok:
            both = all(answers[p].get(iid) is not None and answers[p][iid]["verdict"] == "show" for p in PROVIDERS_INDEPENDENT)
        labels[iid] = {"passed": r["passed"], "fail_reason": r["fail_reason"], "independent": both}
    return {"labels": labels, "judgment": agg["judgment"], "kept": agg["kept"], "independent_valid": indep_ok}


def baseline_ids(out: Path, marks: dict, config_path: Path) -> tuple[set, int]:
    """--baseline-config 로 criteria.candidates 를 다시 계산한 후보의 문항 id 와 그 설정의 max_marks. 그 분할의 노트만 계산한다."""
    cfg = C.resolve_config(json.loads(config_path.read_text(encoding="utf-8")))
    corpus = C.Corpus(P.load_notes(out))
    ids = set()
    for nid in P.load_split(out)[marks["split"]]:
        if nid in corpus.by_id:
            ids.update(candidate_id(nid, m) for m in C.candidates(corpus.by_id[nid], corpus, cfg))
    return ids, cfg["max_marks"]


def score_arm(arm: Arm, order: list, keep, labels: dict, denominator: int, cap: int) -> dict:
    kept_by = {}
    drop = {"pass": 0, "fail": 0, "unlabeled": 0}
    kept_total = 0
    for _, rows in order:
        for iid, _m in rows:
            if iid in kept_by:
                continue
            kept_by[iid] = keep(iid)
            if kept_by[iid]:
                kept_total += 1
            else:
                lab = labels.get(iid)
                drop["unlabeled" if lab is None or lab["passed"] is None else "pass" if lab["passed"] else "fail"] += 1
    with_marks = shown = labeled = passed = 0
    indep = indep_n = 0
    fails = {k: 0 for k in J.FAIL_KEYS}
    for _, rows in order:
        pick = [iid for iid, _m in rows if kept_by[iid]][:cap]
        with_marks += bool(pick)
        for iid in pick:
            shown += 1
            lab = labels.get(iid)
            if lab is None or lab["passed"] is None:
                continue
            labeled += 1
            passed += lab["passed"]
            if lab["fail_reason"]:
                fails[lab["fail_reason"]] += 1
            if lab["independent"] is not None:
                indep_n += 1
                indep += lab["independent"]
    return {"arm": arm.name, "questions": arm.questions, "candidates_kept": kept_total,
            "notes_with_marks": with_marks, "quantity": (with_marks / denominator) if denominator else None,
            "shown": shown, "labeled": labeled, "passed": passed, "precision": (passed / labeled) if labeled else None,
            "independent_passed": indep if indep_n else None, "independent_labeled": indep_n,
            "independent_precision": (indep / indep_n) if indep_n else None,
            "fail_reasons": fails, "dropped_pass": drop["pass"], "dropped_fail": drop["fail"], "dropped_unlabeled": drop["unlabeled"]}


def select_arm(results: list[dict]) -> str | None:
    """none·rule6 을 뺀 팔 가운데 정밀도가 rule6 이상인 것 중 양이 가장 큰 팔. 같으면 정밀도, 질문 수, 문턱(낮은 쪽), rule6+ 없는 쪽, 이름 순."""
    by = {r["arm"]: r for r in results}
    base = by.get("rule6")
    if base is None or not base["labeled"]:
        return None
    floor = Fraction(base["passed"], base["labeled"])
    pool = []
    for r in results:
        if r["arm"] in ("none", "rule6") or not r["labeled"] or Fraction(r["passed"], r["labeled"]) < floor:
            continue
        arm = parse_arm(r["arm"])
        pool.append((-r["notes_with_marks"], -Fraction(r["passed"], r["labeled"]), arm.questions, (arm.t or 0, arm.u or 0), arm.rule6, r["arm"]))
    return min(pool)[-1] if pool else None


def evaluate(arms: list[Arm], order: list, labels: dict, denominator: int, cap: int, rule6_ids: set,
             rules: dict | None, decisions: dict | None) -> list[dict]:
    return [score_arm(a, order, keep_function(a, rule6_ids, rules, decisions), labels, denominator, cap) for a in arms]


# ---------------------------------------------------------------- evaluate

def pct(x):
    return "-" if x is None else f"{x:.1%}"


def print_table(results: list[dict], selected, denominator: int):
    print(f"{'팔':26s} {'질문':>2s} {'노트':>9s} {'양':>6s} {'보인':>5s} {'정밀도':>7s} {'독립':>7s} {'잘못버림':>6s} {'맞게버림':>6s}  실패 이유")
    for r in results:
        why = " ".join(f"{k[:4]}{v}" for k, v in r["fail_reasons"].items() if v)
        mark = "*" if r["arm"] == selected else " "
        print(f"{mark}{r['arm']:25s} {r['questions']:>2d} {r['notes_with_marks']:>4d}/{denominator:<4d} {pct(r['quantity']):>6s} {r['shown']:>5d} "
              f"{pct(r['precision']):>7s} {pct(r['independent_precision']):>7s} {r['dropped_pass']:>6d} {r['dropped_fail']:>6d}  {why}")


def optional_json(path: Path):
    return P.read_json(path) if path.exists() else None


def build_report(run: str, baseline_config, marks: dict, order: list, labeled: dict, baseline: tuple, denominator: int,
                 rules, dec_file, arm_name=None) -> dict:
    labels = labeled["labels"]
    cand_ids = {iid for _, rows in order for iid, _m in rows}
    base_ids, cap = baseline
    rule6_ids = base_ids & cand_ids
    decisions = dec_file["items"] if dec_file else None
    arms = [arm_named("none"), arm_named("rule6"), parse_arm(arm_name)] if arm_name else all_arms()
    arms = list({a.name: a for a in arms}.values())
    skipped = [a.name for a in arms if (a.needs_rules and rules is None) or (a.needs_decisions and decisions is None)]
    if skipped and arm_name:
        raise SystemExit(f"{'sense-rules.json' if parse_arm(arm_name).needs_rules else 'sense-decisions.json'} 가 없다")
    arms = [a for a in arms if a.name not in skipped]
    results = evaluate(arms, order, labels, denominator, cap, rule6_ids, rules, decisions)
    in_labels = [i for i in cand_ids if i in labels]
    return {"run": run, "baseline_config": str(baseline_config), "shown_cap": cap, "positive_denominator": denominator,
            "candidates": len(cand_ids), "labeled": len(in_labels), "label_passed": sum(1 for i in in_labels if labels[i]["passed"]),
            "judge_models_kept": labeled["kept"], "independent_valid": labeled["independent_valid"],
            "rule6_candidates": len(rule6_ids), "rule6_unmatched": len(base_ids - cand_ids),
            "decisions": None if decisions is None else {
                "model": dec_file["model"], "prompt_version": dec_file["prompt_version"],
                "answered": sum(1 for i in cand_ids if (decisions.get(i) or {}).get("sense") is not None), "stats": dec_file["stats"]},
            "skipped_arms": len(skipped), "arms": results, "selected": None if arm_name else select_arm(results)}


def cmd_evaluate(args) -> int:
    marks = read_run(args.out, args.run)
    run_dir = args.out / "rounds" / args.run
    summary = optional_json(run_dir / "summary.json")
    denominator = (summary or marks["stats"])["positive_denominator"]
    report = build_report(args.run, args.baseline_config, marks, ordered_candidates(marks), load_labels(args.out, args.run),
                          baseline_ids(args.out, marks, args.baseline_config), denominator,
                          optional_json(run_dir / "sense-rules.json"), optional_json(run_dir / "sense-decisions.json"), args.arm)
    path = run_dir / ("sense-eval-arm.json" if args.arm else "sense-eval.json")
    P.write_json(path, report)
    print(f"회차 {args.run}: 후보 {report['candidates']}개 (라벨 {report['labeled']}개, 통과 {report['label_passed']}개), 보이는 표시 상한 {report['shown_cap']}, "
          f"rule6 후보 {report['rule6_candidates']}개 (후보에 없는 rule6 id {report['rule6_unmatched']}개)")
    if report["decisions"]:
        d = report["decisions"]
        print(f"Decisions: 답 있는 후보 {d['answered']}개 / {report['candidates']}개")
    if report["skipped_arms"]:
        print(f"경고: 규칙·Decisions 결과 파일이 없어 건너뛴 팔 {report['skipped_arms']}개", file=sys.stderr)
    print_table(report["arms"], report["selected"], denominator)
    print(f"저장: {path}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("rules", "decide", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--run", required=True)
        if name == "decide":
            p.add_argument("--dry-run", action="store_true", help="호출 없이 요청 수와 캐시에 있는 수만 보인다")
            p.add_argument("--workers", type=int, default=WORKERS)
        if name == "evaluate":
            p.add_argument("--arm", help="이 팔과 rule6, none 만 계산한다. 예: 'dec2(0.5,0.3)'")
            p.add_argument("--baseline-config", type=Path, default=Path("experiments/reminder/configs/production.json"))
    args = ap.parse_args(argv)
    return {"rules": cmd_rules, "decide": cmd_decide, "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
