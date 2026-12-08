"""다른 뜻 판정(sense.py)을 노트 단위 묶음 요청으로 다시 받아 낱개 요청의 결과와 견준다. 실험(sense.py decide)은 후보마다 요청을 하나씩 보냈다.
구현은 한 노트의 후보 쌍 전부를 Decisions 요청 하나에 넣으려 하므로, 묶어도 확률이 같은지를 먼저 잰다.

  python -m experiments.reminder.sense_batch decide  --out OUT --run <회차> [--dry-run] [--workers 8]
  python -m experiments.reminder.sense_batch compare --out OUT --run <회차> [--baseline-config experiments/reminder/configs/production.json] [--arm 'dec2(0.3,0.3)'] [--all-arms]
  python -m experiments.reminder.sense_batch crosscheck --out OUT --run <회차> [--baseline-config ...] [--arm 'dec2(0.3,0.3)']
  python -m experiments.reminder.sense_batch limit   --out OUT      [--questions 401]      질문 수 한도를 가짜 글로 확인한다 (노트를 읽지 않는다)

요청 구성: 입력 글은 후보마다의 글(sense.input_text: KEYWORD, CURRENT NOTE, EARLIER NOTE 세 줄)을 marks.json 의 후보 순서대로 빈 줄 하나로 이은 것이고,
질문은 후보마다 sense.questions_for(라벨)의 둘(sense, explains)을 같은 차례로 이은 것이다 (후보 n 개면 2n 개). 질문 문구와 후보 한 개의 글은 낱개 요청과 글자 그대로 같다.
한 노트의 후보 키워드(라벨)는 서로 다르다 (질문이 키워드로 글 속의 쌍을 가리킨다). 모델은 AI_DECISIONS_MODEL, 없으면 concepts.judge.DEFAULT_MODEL.
Decisions 요청 하나는 질문 1~400 개를 받는다 (openai SDK 의 decisions.create 설명). 후보가 200 개를 넘는 노트는 200 개씩 나누어 요청한다.

decide    노트마다 요청 하나. 요청마다 OUT/sense/cache/<sha256(모델, PROMPT_VERSION, "batch", 입력 글, 질문)>.json 에 저장하고 오류는 저장하지 않는다.
          한도·시간 초과·제공자 오류는 간격을 늘려 세 번까지 다시 부르고 그래도 안 되면 그 요청의 후보 전부가 답 없음(null)이다. 요청끼리는 동시에 보낸다(상한 --workers).
          결과 rounds/<회차>/sense-decisions-batch.json: sense-decisions.json 과 같은 모양 ({"model", "prompt_version", "items", "stats"})에 "batch": true, "requests"를 더한 것이다.
          items[문항 id] = {"sense", "explains", "seconds"(그 요청의 지연), "cached", "request"(노트 id)}. 답 없는 후보는 sense·explains 가 null 이다.
compare   낱개 결과(sense-decisions.json)와 묶음 결과의 차이와, 같은 문턱을 적용한 팔의 표를 낸다. 라벨은 이미 모은 것(표시 판정)이고 모델을 다시 부르지 않는다.
          결과 rounds/<회차>/sense-batch-eval.json. 수치만 담는다: 키워드·제목·문장은 쓰지 않는다.
          통과 기준(확인용에서만 뜻이 있다): 묶음 팔의 정밀도가 rule6 팔 이상이고 양(표시가 나온 노트의 비율)이 rule6 팔보다 크다.
crosscheck 묶음 판정을 기준 모듈의 판정 경로(criteria.marks(..., decisions=), 설정 sense.decision)에 넣어 그 분할의 노트마다 보인 표시를 묶음 팔과 견준다.
          판정이 전부 있는 자료에서는 같아야 한다. 다른 노트는 개수와 종류만 센다 (rounds/<회차>/sense-batch-crosscheck.json, 노트 id·문장은 쓰지 않는다).
"""

import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from experiments.reminder import prepare as P
from experiments.reminder import sense as S
from app.services.reminder import sense as R

BATCH_TAG = "batch"
MAX_QUESTIONS = 400                      # 요청 하나가 받는 질문 수의 한도 (openai SDK decisions.create 설명: 1–400)
MAX_PAIRS = MAX_QUESTIONS // len(S.QUESTION_NAMES)
SEPARATOR = R.SEPARATOR
THRESHOLD = 0.3
DEFAULT_ARM = "dec2(0.3,0.3)"
DIFF_STEPS = (0.05, 0.1, 0.3)


# ---------------------------------------------------------------- 요청 만들기

def chunks(rows: list, size: int = MAX_PAIRS) -> list[list]:
    return [rows[i:i + size] for i in range(0, len(rows), size)] or [[]]


def batch_input(rows: list[tuple[str, dict]], cur: dict) -> str:
    """한 노트의 후보 글들(낱개 요청의 입력 글 그대로)을 빈 줄로 잇는다. 서버(POST /reminder/sense-decisions)의 batch_input 그대로다."""
    return R.batch_input([S.pair_of(m, cur) for _, m in rows])


def batch_questions(rows: list[tuple[str, dict]]) -> list[dict]:
    """후보마다 (sense, explains) 둘을 후보 순서대로 잇는다. 서버의 batch_questions 그대로다."""
    return [q for _, m in rows for q in R.questions_for(m["label"])]


def batch_key(model: str, text: str, questions: list[dict]) -> str:
    return S.cache_key(model, text, questions + [{"type": BATCH_TAG}])


def requests_of(marks: dict, notes_by_id: dict, model: str) -> list[dict]:
    """[{"id": 요청 id("노트 id" 또는 "노트 id#n"), "note", "ids": [문항 id], "text", "questions", "key"}]. 후보가 MAX_PAIRS 를 넘는 노트는 나눈다."""
    out = []
    for nid, rows in S.ordered_candidates(marks):
        parts = chunks(rows)
        for n, part in enumerate(parts):
            text, questions = batch_input(part, notes_by_id[nid]), batch_questions(part)
            out.append({"id": nid if len(parts) == 1 else f"{nid}#{n}", "note": nid, "ids": [i for i, _ in part],
                        "text": text, "questions": questions, "key": batch_key(model, text, questions)})
    return out


# ---------------------------------------------------------------- 요청

def ask_batch(tap, model: str, text: str, questions: list[dict], sleep=time.sleep) -> dict:
    """요청 하나. {"probs": [질문마다의 확률] | None, "seconds", "tokens", "attempts", "error"}. 한도·시간 초과·제공자 오류는 RETRIES 번까지 다시 부른다."""
    from app.services.concepts.judge import create_answers
    from app.services.llm import LLMError
    error, attempts = None, 0
    for attempt in range(S.RETRIES + 1):
        if attempt:
            sleep(S.BACKOFF_S[min(attempt, len(S.BACKOFF_S)) - 1])
        attempts += 1
        t0 = time.monotonic()
        try:
            probs = [S.read_probability(a) for a in create_answers(tap, model, text, questions)]
        except LLMError as e:
            if e.kind == "auth":
                raise S.AuthError(str(e)) from e
            error = e.kind
            if e.kind in S.RETRY_KINDS:
                continue
            break
        except (TypeError, ValueError, AttributeError):
            error = "invalid_output"
            break
        return {"probs": probs, "seconds": round(time.monotonic() - t0, 3), "tokens": tap.take(), "attempts": attempts, "error": None}
    return {"probs": None, "seconds": None, "tokens": None, "attempts": attempts, "error": error}


def read_batch_cache(path: Path, pairs: int):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        a = d.get("answers")
        if (isinstance(a, list) and len(a) == pairs
                and all(isinstance(x, dict) and all(isinstance(x.get(n), (int, float)) for n in S.QUESTION_NAMES) for x in a)):
            return d
    except (OSError, ValueError):
        pass
    return None


def pairs_of(probs: list[float]) -> list[dict]:
    names = S.QUESTION_NAMES
    return [dict(zip(names, probs[i:i + len(names)])) for i in range(0, len(probs), len(names))]


def stats_of(requests: dict, items: dict) -> dict:
    ok = [r for r in requests.values() if r["error"] is None and r["answered"]]
    secs = [r["seconds"] for r in ok if r["seconds"] is not None]
    toks = [r["tokens"]["input"] for r in ok if r.get("tokens") and "input" in r["tokens"]]
    sizes = [r["pairs"] for r in requests.values()]
    out = {"requests": len(requests), "cached": sum(1 for r in requests.values() if r["cached"]),
           "no_answer": sum(1 for r in requests.values() if not r["answered"]),
           "retried": sum(1 for r in requests.values() if r.get("attempts", 1) > 1),
           "candidates": len(items), "candidates_no_answer": sum(1 for v in items.values() if v["sense"] is None),
           "pairs_per_request": {"min": min(sizes), "median": statistics.median(sizes), "mean": round(statistics.mean(sizes), 3), "max": max(sizes)} if sizes else None,
           "questions_max": max((r["questions"] for r in requests.values()), default=0),
           "latency_median": statistics.median(secs) if secs else None, "latency_p90": S.percentile(secs, 0.9), "latency_max": max(secs) if secs else None}
    if toks:
        out["tokens"] = {"input_total": sum(toks), "input_median": statistics.median(toks), "input_mean": round(statistics.mean(toks), 1), "input_max": max(toks),
                         "output_total": sum(r["tokens"].get("output", 0) for r in ok if r.get("tokens")), "requests": len(toks)}
    return out


def run_decide(out: Path, run: str, marks: dict, notes_by_id: dict, client, model: str, workers: int = S.WORKERS, sleep=time.sleep) -> dict:
    reqs = requests_of(marks, notes_by_id, model)
    tap = S.UsageTap(client)
    lock = threading.Lock()
    state = {"auth": None}

    def blank(r: dict, error=None) -> dict:
        return {"answers": None, "seconds": None, "tokens": None, "cached": False, "attempts": 0, "error": error}

    def one(r: dict) -> dict:
        path = S.cache_path(out, r["key"])
        hit = read_batch_cache(path, len(r["ids"]))
        if hit is not None:
            return {"answers": hit["answers"], "seconds": hit.get("seconds"), "tokens": hit.get("tokens"), "cached": True, "attempts": 0, "error": None}
        if state["auth"]:
            return blank(r, "auth")
        try:
            got = ask_batch(tap, model, r["text"], r["questions"], sleep)
        except S.AuthError as e:
            with lock:
                state["auth"] = state["auth"] or str(e)
            return blank(r, "auth")
        if got["probs"] is None:                         # 오류는 캐시하지 않는다
            return {**blank(r, got["error"]), "attempts": got["attempts"]}
        answers = pairs_of(got["probs"])
        P.write_json(path, {"answers": answers, "seconds": got["seconds"], "pairs": len(r["ids"]), **({"tokens": got["tokens"]} if got["tokens"] else {})})
        return {"answers": answers, "seconds": got["seconds"], "tokens": got["tokens"], "cached": False, "attempts": got["attempts"], "error": None}

    with ThreadPoolExecutor(max(1, workers)) as pool:
        results = list(pool.map(one, reqs))
    if state["auth"]:
        raise SystemExit(f"OpenAI 인증 오류로 멈춘다 (캐시에 든 답은 남아 있다): {state['auth']}")
    items, requests = {}, {}
    for r, got in zip(reqs, results):
        answered = got["answers"] is not None
        requests[r["id"]] = {"note": r["note"], "pairs": len(r["ids"]), "questions": len(r["questions"]), "answered": answered, "seconds": got["seconds"],
                             "cached": got["cached"], "attempts": got["attempts"], "error": got["error"], **({"tokens": got["tokens"]} if got["tokens"] else {})}
        for k, iid in enumerate(r["ids"]):
            a = got["answers"][k] if answered else {"sense": None, "explains": None}
            items[iid] = {"sense": a["sense"], "explains": a["explains"], "seconds": got["seconds"], "cached": got["cached"], "request": r["id"]}
    result = {"model": model, "prompt_version": S.PROMPT_VERSION, "batch": True, "items": items, "requests": requests, "stats": stats_of(requests, items)}
    P.write_json(out / "rounds" / run / "sense-decisions-batch.json", result)
    return result


def cmd_decide(args) -> int:
    marks = S.read_run(args.out, args.run)
    notes_by_id = {n["id"]: n for n in P.load_notes(args.out)}
    model = S.decision_model()
    reqs = requests_of(marks, notes_by_id, model)
    cached = sum(1 for r in reqs if read_batch_cache(S.cache_path(args.out, r["key"]), len(r["ids"])) is not None)
    S.warn_unlisted(args.out, args.run, [i for r in reqs for i in r["ids"]])
    sizes = [len(r["ids"]) for r in reqs]
    if args.dry_run:
        print(f"회차 {args.run}: 요청 {len(reqs)}개 (노트마다 하나, 후보 {sum(sizes)}개, 요청당 최대 {max(sizes, default=0)}개, 질문 최대 {max((len(r['questions']) for r in reqs), default=0)}개), "
              f"캐시에 있는 것 {cached}개, 새로 부를 것 {len(reqs) - cached}개")
        return 0
    import openai
    from experiments import env as E
    E.load_env()
    client = openai.OpenAI(api_key=E.require_key("openai"), max_retries=0, timeout=S.CLIENT_TIMEOUT_S)
    res = run_decide(args.out, args.run, marks, notes_by_id, client, model, args.workers)
    s = res["stats"]
    print(f"회차 {args.run}: 요청 {s['requests']}개 (캐시 {s['cached']}개), 답 없음 {s['no_answer']}개, 다시 부른 요청 {s['retried']}개, "
          f"지연 중앙값 {s['latency_median']} 초, p90 {s['latency_p90']} 초, 최대 {s['latency_max']} 초" + (f", 입력 토큰 {s['tokens']}" if "tokens" in s else ""))
    print(f"저장: {args.out / 'rounds' / args.run / 'sense-decisions-batch.json'}")
    return 0


# ---------------------------------------------------------------- 낱개와 묶음의 차이

def quantiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {"n": len(values), "median": statistics.median(values), "p90": S.percentile(values, 0.9), "p99": S.percentile(values, 0.99), "max": max(values),
            "mean": round(statistics.mean(values), 6), **{f"over_{x:g}": sum(1 for v in values if v > x) for x in DIFF_STEPS}}


def crosses(a: float, b: float, t: float = THRESHOLD) -> bool:
    return (a >= t) != (b >= t)


def passes(sense: float, explains: float, t: float = THRESHOLD, u: float = THRESHOLD) -> bool:
    return sense >= t and explains >= u


def diff_report(single: dict, batch: dict, request_sizes: dict[str, int], t: float = THRESHOLD, u: float = THRESHOLD) -> dict:
    """같은 후보의 낱개 확률과 묶음 확률의 차이. 한쪽이라도 답이 없는 후보는 센 뒤 뺀다. request_sizes: 요청 id -> 후보 수 (한 후보짜리 요청은 낱개와 같은 요청이다)."""
    both, only_one = [], 0
    for iid, b in batch.items():
        s = single.get(iid)
        if s is None or s.get("sense") is None or b.get("sense") is None or s.get("explains") is None or b.get("explains") is None:
            only_one += 1
            continue
        both.append((iid, s, b))

    def part(rows):
        ds = [abs(b["sense"] - s["sense"]) for _, s, b in rows]
        de = [abs(b["explains"] - s["explains"]) for _, s, b in rows]
        flip_up = sum(1 for _, s, b in rows if not passes(s["sense"], s["explains"], t, u) and passes(b["sense"], b["explains"], t, u))
        flip_down = sum(1 for _, s, b in rows if passes(s["sense"], s["explains"], t, u) and not passes(b["sense"], b["explains"], t, u))
        return {"candidates": len(rows), "sense": quantiles(ds), "explains": quantiles(de), "both": quantiles(ds + de),
                "crossing_sense": sum(1 for _, s, b in rows if crosses(s["sense"], b["sense"], t)),
                "crossing_explains": sum(1 for _, s, b in rows if crosses(s["explains"], b["explains"], u)),
                "pair_flips": flip_up + flip_down, "pair_flip_to_pass": flip_up, "pair_flip_to_fail": flip_down,
                "single_pass": sum(1 for _, s, b in rows if passes(s["sense"], s["explains"], t, u)),
                "batch_pass": sum(1 for _, s, b in rows if passes(b["sense"], b["explains"], t, u))}

    single_req = [r for r in both if request_sizes.get(r[2]["request"], 0) == 1]
    multi_req = [r for r in both if request_sizes.get(r[2]["request"], 0) > 1]
    return {"threshold": [t, u], "compared": part(both), "no_answer_either": only_one,
            "same_request_as_single": part(single_req), "grouped_requests": part(multi_req)}


# ---------------------------------------------------------------- 팔

def arm_row(r: dict, denominator: int) -> dict:
    """팔의 결과에서 보고할 수치만."""
    return {"arm": r["arm"], "notes_with_marks": r["notes_with_marks"], "quantity": r["quantity"], "notes": denominator, "shown": r["shown"], "labeled": r["labeled"],
            "passed": r["passed"], "precision": r["precision"], "independent_passed": r["independent_passed"], "independent_labeled": r["independent_labeled"],
            "independent_precision": r["independent_precision"], "different_sense_fail": r["fail_reasons"]["different_sense"],
            "fail_reasons": r["fail_reasons"], "dropped_pass": r["dropped_pass"], "dropped_fail": r["dropped_fail"]}


def gate(base: dict, arm: dict) -> dict:
    """통과 기준: 정밀도가 기준(rule6) 이상이고 양이 기준보다 크다. 분수로 견준다."""
    if not base["labeled"] or not arm["labeled"]:
        return {"precision_ok": None, "quantity_ok": None, "pass": None}
    p_ok = Fraction(arm["passed"], arm["labeled"]) >= Fraction(base["passed"], base["labeled"])
    q_ok = arm["notes_with_marks"] > base["notes_with_marks"]
    return {"precision_ok": p_ok, "quantity_ok": q_ok, "pass": p_ok and q_ok}


def single_batch_arms(report_single: dict, report_batch: dict, denominator: int, arm_name: str) -> dict:
    by = lambda rep: {r["arm"]: r for r in rep["arms"]}
    s, b = by(report_single), by(report_batch)
    return {"rule6": arm_row(b["rule6"], denominator), "none": arm_row(b["none"], denominator),
            "single": arm_row(s[arm_name], denominator), "batch": arm_row(b[arm_name], denominator), "gate_batch": gate(b["rule6"], b[arm_name]),
            "gate_single": gate(s["rule6"], s[arm_name])}


def build_compare(run: str, baseline_config, marks: dict, labeled: dict, baseline: tuple, denominator: int, single_file: dict, batch_file: dict,
                  arm_name: str = DEFAULT_ARM, all_arms: bool = False) -> dict:
    order = S.ordered_candidates(marks)
    arm = S.parse_arm(arm_name)
    sizes = {rid: r["pairs"] for rid, r in batch_file["requests"].items()}
    report_single = S.build_report(run, baseline_config, marks, order, labeled, baseline, denominator, None, single_file, None if all_arms else arm_name)
    report_batch = S.build_report(run, baseline_config, marks, order, labeled, baseline, denominator, None, batch_file, None if all_arms else arm_name)
    out = {"run": run, "arm": arm.name, "model": batch_file["model"], "prompt_version": batch_file["prompt_version"],
           "candidates": report_batch["candidates"], "labeled": report_batch["labeled"], "label_passed": report_batch["label_passed"],
           "rule6_candidates": report_batch["rule6_candidates"], "rule6_unmatched": report_batch["rule6_unmatched"],
           "single_requests": single_file["stats"], "batch_requests": batch_file["stats"],
           "diff": diff_report(single_file["items"], batch_file["items"], sizes, arm.t, arm.u),
           "arms": single_batch_arms(report_single, report_batch, denominator, arm.name)}
    if all_arms:
        out["batch_all_arms"] = {"selected": report_batch["selected"], "table": [arm_row(r, denominator) for r in report_batch["arms"]]}
        out["single_all_arms"] = {"selected": report_single["selected"], "table": [arm_row(r, denominator) for r in report_single["arms"]]}
    return out


def pct(x):
    return "-" if x is None else f"{x:.1%}"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def print_compare(rep: dict):
    a = rep["arms"]
    print(f"회차 {rep['run']}: 후보 {rep['candidates']}개 (라벨 {rep['labeled']}개, 통과 {rep['label_passed']}개), 모델 {rep['model']}, 문구 {rep['prompt_version']}")
    print(f"\n{'':14s} {'표시가 나온 노트':>16s} {'보인':>5s} {'정밀도':>14s} {'독립 정밀도':>14s} {'다른 뜻':>6s} {'잘못 버림':>8s}")
    for name in ("rule6", "single", "batch"):
        r = a[name]
        print(f"{name:14s} {r['notes_with_marks']:>5d}/{r['notes']:<4d} {pct(r['quantity']):>6s} {r['shown']:>5d} {pct(r['precision']):>7s} ({r['passed']}/{r['labeled']}) "
              f"{pct(r['independent_precision']):>7s} ({r['independent_passed']}/{r['independent_labeled']}) {r['different_sense_fail']:>6d} {r['dropped_pass']:>8d}")
    g = a["gate_batch"]
    print(f"통과 기준(묶음 팔 {rep['arm']}): 정밀도 {g['precision_ok']}, 양 {g['quantity_ok']} -> {g['pass']}")
    d = rep["diff"]
    print(f"\n낱개 대 묶음 확률 차이 (|묶음 - 낱개|), 비교한 후보 {d['compared']['candidates']}개, 한쪽이라도 답 없음 {d['no_answer_either']}개")
    for name, key in (("전체", "compared"), ("낱개와 같은 요청(후보 1개)", "same_request_as_single"), ("묶인 요청(후보 2개 이상)", "grouped_requests")):
        p = d[key]
        if not p["candidates"]:
            continue
        b = p["both"]
        print(f"  {name}: 후보 {p['candidates']}개, 차이 중앙값 {f3(b['median'])}, p90 {f3(b['p90'])}, 최대 {f3(b['max'])}, "
              f"문턱을 넘나든 후보 sense {p['crossing_sense']} / explains {p['crossing_explains']}, 통과 여부가 바뀐 후보 {p['pair_flips']} (통과로 {p['pair_flip_to_pass']}, 탈락으로 {p['pair_flip_to_fail']})")
    s = rep["batch_requests"]
    print(f"\n묶음 요청 {s['requests']}개, 답 없음 {s['no_answer']}개, 다시 부른 요청 {s['retried']}개, 후보 수 {s['pairs_per_request']}, 질문 최대 {s['questions_max']}개, "
          f"지연 중앙값 {s['latency_median']} 초 p90 {s['latency_p90']} 초 최대 {s['latency_max']} 초" + (f", 입력 토큰 {s['tokens']}" if "tokens" in s else ""))


def cmd_compare(args) -> int:
    marks = S.read_run(args.out, args.run)
    run_dir = args.out / "rounds" / args.run
    single, batch = S.optional_json(run_dir / "sense-decisions.json"), S.optional_json(run_dir / "sense-decisions-batch.json")
    if single is None or batch is None:
        raise SystemExit("sense-decisions.json(낱개)과 sense-decisions-batch.json(묶음)이 모두 있어야 한다")
    if single["model"] != batch["model"] or single["prompt_version"] != batch["prompt_version"]:
        raise SystemExit("낱개와 묶음의 모델이나 질문 문구가 다르다")
    summary = S.optional_json(run_dir / "summary.json")
    denominator = (summary or marks["stats"])["positive_denominator"]
    rep = build_compare(args.run, args.baseline_config, marks, S.load_labels(args.out, args.run), S.baseline_ids(args.out, marks, args.baseline_config),
                        denominator, single, batch, args.arm, args.all_arms)
    path = run_dir / "sense-batch-eval.json"
    P.write_json(path, rep)
    print_compare(rep)
    if args.all_arms:
        print(f"\n전체 팔에서 고른 팔: 낱개 {rep['single_all_arms']['selected']}, 묶음 {rep['batch_all_arms']['selected']}")
    print(f"저장: {path}")
    return 0


# ---------------------------------------------------------------- 기준 모듈의 판정 경로와 팔

def decisions_of(marks: dict, items: dict, prompt_version: str = S.PROMPT_VERSION):
    """marks.json 의 후보 쌍과 판정 결과(문항 id -> sense, explains)를 criteria.Decisions 로 옮긴다. 답이 없는 후보는 None 으로 둔다."""
    from experiments.reminder import criteria as C
    out = C.Decisions()
    for nid, rows in S.ordered_candidates(marks):
        for iid, m in rows:
            a = items.get(iid) or {}
            out.add(nid, m["key"], m["source"]["noteId"], m["current"]["sentence"]["text"], m["source"]["sentence"]["text"], prompt_version, a.get("sense"), a.get("explains"))
    return out


def path_vs_arm(corpus, note_ids: list[str], marks: dict, items: dict, config: dict, arm_name: str = DEFAULT_ARM, rule6_ids=frozenset()) -> dict:
    """기준 모듈의 판정 경로가 낸 표시(앞에서 max_marks 개)와 팔 계산(sense.keep_function, 후보 순서대로 거른 뒤 앞에서 max_marks 개)을 노트마다 견준다.
    config 는 설정(production 꼴)이고 이 안에서 sense.decision 을 켜고 문턱을 팔의 문턱으로 바꾼다. 다른 노트는 개수와 종류만 센다."""
    import copy
    from experiments.reminder import criteria as C
    arm = S.parse_arm(arm_name)
    if arm.kind not in ("dec", "dec2") or arm.rule6:
        raise SystemExit("판정 경로와 견줄 수 있는 팔은 dec(t), dec2(t,u) 다")
    cfg = C.resolve_config(copy.deepcopy(config))
    cfg["sense"]["decision"] = {"enabled": True, "prompt_version": S.PROMPT_VERSION, "min_sense": arm.t, "min_explains": arm.u if arm.u is not None else 0.0}
    decisions = decisions_of(marks, items)
    keep = S.keep_function(arm, set(rule6_ids), None, items)
    rows_by = dict(S.ordered_candidates(marks))
    cands = {iid for rows in rows_by.values() for iid, _ in rows}
    res = {"arm": arm.name, "notes": 0, "same": 0, "differ": 0, "order_only": 0, "shown_arm": 0, "shown_path": 0, "path_only": 0, "arm_only": 0,
           "path_only_not_candidate": 0, "arm_only_missing_note": 0}
    for nid in note_ids:
        if nid not in corpus.by_id:
            continue
        want = [iid for iid, _ in rows_by.get(nid, []) if keep(iid)][:cfg["max_marks"]]
        got = [S.candidate_id(nid, m) for m in C.marks(corpus.by_id[nid], corpus, cfg, decisions=decisions)]
        res["notes"] += 1
        res["shown_arm"] += len(want)
        res["shown_path"] += len(got)
        if want == got:
            res["same"] += 1
            continue
        res["differ"] += 1
        res["order_only"] += set(want) == set(got)
        res["path_only"] += len(set(got) - set(want))
        res["arm_only"] += len(set(want) - set(got))
        res["path_only_not_candidate"] += len({i for i in got if i not in set(want) and i not in cands})
    return res


def cmd_crosscheck(args) -> int:
    from experiments.reminder import criteria as C
    marks = S.read_run(args.out, args.run)
    run_dir = args.out / "rounds" / args.run
    batch = S.optional_json(run_dir / "sense-decisions-batch.json")
    if batch is None:
        raise SystemExit("sense-decisions-batch.json(묶음)이 없다")
    config = json.loads(args.baseline_config.read_text(encoding="utf-8"))
    corpus = C.Corpus(P.load_notes(args.out))
    ids, _ = S.baseline_ids(args.out, marks, args.baseline_config)
    cand_ids = {i for _, rows in S.ordered_candidates(marks) for i, _ in rows}
    res = path_vs_arm(corpus, P.load_split(args.out)[marks["split"]], marks, batch["items"], config, args.arm, ids & cand_ids)
    P.write_json(run_dir / "sense-batch-crosscheck.json", res)
    print(f"회차 {args.run}: 노트 {res['notes']}개 중 같은 노트 {res['same']}개, 다른 노트 {res['differ']}개 (순서만 다른 노트 {res['order_only']}개), "
          f"보인 표시 팔 {res['shown_arm']}개 경로 {res['shown_path']}개, 경로에만 있는 표시 {res['path_only']}개 (후보가 아닌 것 {res['path_only_not_candidate']}개), 팔에만 있는 표시 {res['arm_only']}개")
    print(f"저장: {run_dir / 'sense-batch-crosscheck.json'}")
    return 0


# ---------------------------------------------------------------- 질문 수 한도

def cmd_limit(args) -> int:
    """지어낸 글로 질문 수 한도를 확인한다. 한도 이하(--questions 의 기본 400)는 받아야 하고 한도보다 하나 많으면 오류여야 한다."""
    import openai
    from experiments import env as E
    E.load_env()
    client = openai.OpenAI(api_key=E.require_key("openai"), max_retries=0, timeout=S.CLIENT_TIMEOUT_S)
    model = S.decision_model()
    text = "KEYWORD: 예시\nCURRENT NOTE (가짜 과목 / 가짜 노트): 예시는 설명을 돕는 보기다.\nEARLIER NOTE (다른 가짜 과목 / 다른 노트): 예시는 값을 하나 골라 적은 것이다."
    one = S.questions_for("예시")
    for n in args.questions:
        questions = [one[i % 2] for i in range(n)]
        t0 = time.monotonic()
        try:
            d = client.decisions.create(model=model, input=text, questions=questions)
            u = S.usage_of(d)
            print(f"질문 {n}개: 답 {len(d.answers)}개, {time.monotonic() - t0:.2f} 초, 사용량 {u}")
        except openai.APIError as e:
            body = getattr(e, "body", None)
            print(f"질문 {n}개: 오류 {type(e).__name__} {getattr(e, 'status_code', None)} {str(body or e)[:300]}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("decide", "compare", "crosscheck", "limit"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        if name != "limit":
            p.add_argument("--run", required=True)
        if name == "decide":
            p.add_argument("--dry-run", action="store_true", help="호출 없이 요청 수와 캐시에 있는 수만 보인다")
            p.add_argument("--workers", type=int, default=S.WORKERS)
        if name in ("compare", "crosscheck"):
            p.add_argument("--arm", default=DEFAULT_ARM)
        if name == "compare":
            p.add_argument("--all-arms", action="store_true", help="모든 팔을 계산해 고른 팔도 낸다")
        if name in ("compare", "crosscheck"):
            p.add_argument("--baseline-config", type=Path, default=Path("experiments/reminder/configs/production.json"))
        if name == "limit":
            p.add_argument("--questions", type=int, nargs="+", default=[MAX_QUESTIONS, MAX_QUESTIONS + 1])
    args = ap.parse_args(argv)
    return {"decide": cmd_decide, "compare": cmd_compare, "crosscheck": cmd_crosscheck, "limit": cmd_limit}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
