"""문항(표시 표본 + 함정)을 세 회사의 모델(anthropic, openai, google)에 같은 프롬프트로 보내 정밀도·양·실패 이유 분포를 집계한다.

  python -m experiments.reminder.judge --out OUT --run <회차> --instructions <지시문 파일> [--dry-run]

프롬프트 = 지시문 파일 내용 + 문항 글 (지시문에 {{ITEM}} 자리 표시가 있으면 그 자리에 문항 글을 넣는다). 모델 이름·추론량은 experiments.env 가 정한다.
응답은 JSON 객체 {"whole_concept", "course_concept", "same_sense", "explains", "verdict": "show"|"hide", "reason": null|"fragment"|"generic"|"different_sense"|"passing_mention"}.
verdict 가 show·hide 중 하나이고 hide 일 때 reason 이 네 값 중 하나여야 유효하다. 호출 실패나 무효 응답은 캐시 없이 세 번까지 다시 부르고, 그래도 안 되면 "답 없음"이다.

집계
 1. 모델별 함정 거름 비율 = 함정 가운데 hide 로 답한 비율 (답 없음은 거르지 못한 것). 0.9 미만이면 그 모델을 이 회차에서 뺀다.
 2. 모델별로 표시 문항의 답 없음 비율이 0.1 을 넘으면 그 모델을 뺀다.
 3. 남은 모델이 셋이면 둘 이상이 show 일 때, 둘이면 둘 다 show 일 때 통과 (답 없음은 hide 로 센다). 하나 이하면 판정이 성립하지 않는다 ("invalid", 정밀도 없음).
 4. 정밀도 = 통과한 표시 문항 / 표시 문항 수. 세 모델이 모두 같은 답을 낸 비율과 갈린 비율(답 없음이 있으면 갈린 것)도 낸다.
 5. 통과하지 못한 문항의 실패 이유 = 남은 모델 가운데 hide 로 답한 모델들의 reason 에서 가장 많은 것 (동률이면 fragment, generic, different_sense, passing_mention 순).
    남은 모델 가운데 hide 로 답한 모델이 없으면(답 없음뿐) no_answer.

OUT/rounds/<회차>/ 에 verdicts-<제공자>.json, summary.json, fixer-input.json 을 쓴다. fixer-input.json 은 기준을 고치는 역할에게 주는 유일한 자료라
설정과 집계만 담는다 (키워드·노트 제목·문장·모델의 원답·지시문은 넣지 않는다).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from experiments import env as E
from experiments.analogy.llm import LLM
from experiments.reminder import prepare as P

PROVIDERS = ("anthropic", "openai", "google")
TAG = "reminder-judge"
PLACEHOLDER = "{{ITEM}}"
BUDGET = 8_000_000
RETRIES = 3
TRAP_MIN = 0.9
NO_ANSWER_MAX = 0.1
PRECISION_MIN = 2 / 3
QUANTITY_MIN = 1 / 3
REASONS = ("fragment", "generic", "different_sense", "passing_mention")     # 동률일 때의 우선 순서
FLAGS = ("whole_concept", "course_concept", "same_sense", "explains")
FAIL_KEYS = REASONS + ("no_answer",)


def build_prompt(instructions: str, text: str) -> str:
    if PLACEHOLDER in instructions:
        head, _, tail = instructions.partition(PLACEHOLDER)
        return head + text + tail
    return instructions.rstrip() + "\n\n" + text


def parse_answer(result):
    """응답 -> 유효하면 {"verdict", "reason", 네 판단}, 아니면 None."""
    if result is None or getattr(result, "error", None):
        return None
    j = result.json
    if not isinstance(j, dict):
        return None
    verdict, reason = j.get("verdict"), j.get("reason")
    if verdict not in ("show", "hide") or (verdict == "hide" and reason not in REASONS):
        return None
    return {"verdict": verdict, "reason": reason if verdict == "hide" else None,
            **{k: j[k] if isinstance(j.get(k), bool) else None for k in FLAGS}}


def ask_all(llm, prompts: dict[str, str]) -> dict[str, dict[str, dict]]:
    """세 제공자에 모든 문항을 보낸다. 유효하지 않은 것은 캐시 없이 RETRIES 번까지 다시 부른다.
    돌려주는 값은 {제공자: {문항 id: {"answer", "raw", "error", "attempts"}}}."""
    out = {p: {} for p in PROVIDERS}
    pending = [(p, i) for p in PROVIDERS for i in prompts]
    for attempt in range(RETRIES + 1):
        if not pending:
            break
        jobs = [(p, prompts[i], TAG) if attempt == 0 else (p, prompts[i], TAG, {"cache": False}) for p, i in pending]
        results = llm.map(jobs)
        again = []
        for (p, i), r in zip(pending, results):
            answer = parse_answer(r)
            out[p][i] = {"answer": answer, "raw": getattr(r, "text", None) if r is not None else None,
                         "error": getattr(r, "error", None) if r is not None else "응답 없음", "attempts": attempt + 1}
            if answer is None:
                again.append((p, i))
        pending = again
    return out


# ---------------------------------------------------------------- 집계

def rate(num: int, den: int):
    return None if den == 0 else num / den


def majority_reason(reasons: list[str]) -> str:
    if not reasons:
        return "no_answer"
    counts = Counter(reasons)
    return max(REASONS, key=lambda r: (counts[r], -REASONS.index(r)))


def aggregate(items: list[dict], answers: dict[str, dict[str, dict | None]]) -> dict:
    """answers: {제공자: {문항 id: 유효한 답 | None}}. 모델 제외, 통과, 정밀도, 실패 이유를 낸다."""
    marks = [i for i in items if not i["trap"]]
    traps = [i for i in items if i["trap"]]
    models = {}
    for p in PROVIDERS:
        a = answers[p]
        filt = rate(sum(1 for t in traps if a.get(t["id"]) and a[t["id"]]["verdict"] == "hide"), len(traps))
        no_answer = rate(sum(1 for m in marks if a.get(m["id"]) is None), len(marks))
        why = []
        if filt is None or filt < TRAP_MIN:
            why.append("trap_filter")
        if no_answer is not None and no_answer > NO_ANSWER_MAX:
            why.append("no_answer")
        models[p] = {"trap_filter": filt, "no_answer": no_answer, "excluded": bool(why), "excluded_by": why}
    kept = [p for p in PROVIDERS if not models[p]["excluded"]]
    valid = len(kept) >= 2
    results, same = {}, 0
    for m in marks:
        got = {p: answers[p].get(m["id"]) for p in PROVIDERS}
        verdicts = [g["verdict"] if g else None for g in got.values()]
        same += None not in verdicts and len(set(verdicts)) == 1
        if not valid:
            results[m["id"]] = {"passed": None, "fail_reason": None}
            continue
        shows = sum(1 for p in kept if got[p] and got[p]["verdict"] == "show")
        passed = shows >= 2
        reason = None if passed else majority_reason([got[p]["reason"] for p in kept if got[p] and got[p]["verdict"] == "hide"])
        results[m["id"]] = {"passed": passed, "fail_reason": reason}
    n = len(marks)
    fails = Counter(r["fail_reason"] for r in results.values() if r["fail_reason"])
    return {
        "judgment": "valid" if valid else "invalid",
        "models": models, "kept": kept, "marks": n, "traps": len(traps),
        "passed": sum(1 for r in results.values() if r["passed"]) if valid else None,
        "precision": rate(sum(1 for r in results.values() if r["passed"]), n) if valid else None,
        "all_same_rate": rate(same, n), "disagree_rate": None if n == 0 else 1 - same / n,
        "fail_reasons": {k: fails.get(k, 0) for k in FAIL_KEYS} if valid else None,
        "items": results,
    }


# ---------------------------------------------------------------- 특징 구간별 표 (fixer-input)

def _bins(value, edges: list[tuple[str, int, int | None]]) -> str:
    for label, lo, hi in edges:
        if value >= lo and (hi is None or value <= hi):
            return label
    return edges[0][0]


DF_BINS = [("1~2", 1, 2), ("3~5", 3, 5), ("6~10", 6, 10), ("11~20", 11, 20), ("21+", 21, None)]
TOPIC_BINS = [("1", 0, 1), ("2", 2, 2), ("3~4", 3, 4), ("5+", 5, None)]
TOKEN_BINS = [("1", 0, 1), ("2", 2, 2), ("3+", 3, None)]
CHAR_BINS = [("1~2", 0, 2), ("3", 3, 3), ("4~5", 4, 5), ("6~8", 6, 8), ("9+", 9, None)]
MENTION_BINS = [("1", 0, 1), ("2~3", 2, 3), ("4~9", 4, 9), ("10+", 10, None)]
LENGTH_BINS = [("~30", 0, 30), ("31~60", 31, 60), ("61~120", 61, 120), ("121~250", 121, 250), ("251+", 251, None)]

DIMENSIONS = (          # (이름, 특징 -> 구간 이름 목록, 구간 순서)
    ("by", lambda f: list(f.get("by", [])), ["title", "heading", "top_k"]),
    ("df", lambda f: [_bins(f["df"], DF_BINS)], [b[0] for b in DF_BINS]),
    ("topics", lambda f: [_bins(f["topics"], TOPIC_BINS)], [b[0] for b in TOPIC_BINS]),
    ("tokens", lambda f: [_bins(f["tokens"], TOKEN_BINS)], [b[0] for b in TOKEN_BINS]),
    ("script", lambda f: [f["script"]], ["hangul", "ascii", "mixed"]),
    ("key_chars", lambda f: [_bins(f["key_chars"], CHAR_BINS)], [b[0] for b in CHAR_BINS]),
    ("mentions", lambda f: [_bins(f["mentions"], MENTION_BINS)], [b[0] for b in MENTION_BINS]),
    ("definition", lambda f: ["true" if f["definition"] else "false"], ["true", "false"]),
    ("sentence_chars", lambda f: [_bins(f["sentence_chars"], LENGTH_BINS)], [b[0] for b in LENGTH_BINS]),
    ("timing", lambda f: [f["timing"]], ["earlier", "unknown"]),
)


def feature_tables(marks: list[dict], results: dict) -> dict:
    """표시 문항을 특징 구간별로 센다: {차원: [{"bin", "items", "passed", "fail_reasons"}]}. 문항 글은 쓰지 않는다."""
    tables = {}
    for name, bins_of, order in DIMENSIONS:
        rows = {b: {"bin": b, "items": 0, "passed": 0, "fail_reasons": Counter()} for b in order}
        judged = True
        for m in marks:
            r = results[m["id"]]
            judged = judged and r["passed"] is not None
            for b in bins_of(m["features"]):
                row = rows.setdefault(b, {"bin": b, "items": 0, "passed": 0, "fail_reasons": Counter()})
                row["items"] += 1
                row["passed"] += bool(r["passed"])
                if r["fail_reason"]:
                    row["fail_reasons"][r["fail_reason"]] += 1
        tables[name] = [{"bin": r["bin"], "items": r["items"], "passed": r["passed"] if judged else None,
                         "fail_reasons": {k: r["fail_reasons"].get(k, 0) for k in FAIL_KEYS} if judged else None}
                        for r in rows.values() if r["items"]]
    return tables


def criteria_result(precision, quantity) -> dict:
    p_ok = None if precision is None else precision >= PRECISION_MIN
    q_ok = None if quantity is None else quantity >= QUANTITY_MIN
    return {"precision_min": PRECISION_MIN, "quantity_min": QUANTITY_MIN, "precision_ok": p_ok, "quantity_ok": q_ok,
            "pass": None if p_ok is None or q_ok is None else p_ok and q_ok}


# ---------------------------------------------------------------- 실행

def run_judge(out: Path, run: str, instructions: str, llm) -> dict:
    run_dir = out / "rounds" / run
    items = P.read_json(run_dir / "items.json")
    meta = P.read_json(run_dir / "marks.json")
    prompts = {i["id"]: build_prompt(instructions, i["text"]) for i in items}
    raw = ask_all(llm, prompts)
    for p in PROVIDERS:
        P.write_json(run_dir / f"verdicts-{p}.json", [{"id": i["id"], **raw[p][i["id"]]} for i in items])
    agg = aggregate(items, {p: {i: r["answer"] for i, r in raw[p].items()} for p in PROVIDERS})
    marks = [i for i in items if not i["trap"]]
    stats = meta["stats"]
    usage = {"total": llm.usage(run=run, tag=TAG), **{p: llm.usage(run=run, tag=TAG, provider=p) for p in PROVIDERS}}
    summary = {
        "config": meta["config"]["name"], "run": run, "split": meta["split"],
        "positive_denominator": stats["positive_denominator"], "notes_with_marks": stats["notes_with_marks"], "quantity": stats["quantity"],
        "marks_total": stats["marks"], "judged_marks": agg["marks"], "traps": agg["traps"],
        "judgment": agg["judgment"], "precision": agg["precision"], "passed": agg["passed"],
        "models": {p: {**agg["models"][p], "model": E.model_for(p), "effort": E.effort()} for p in PROVIDERS},
        "all_same_rate": agg["all_same_rate"], "disagree_rate": agg["disagree_rate"],
        "fail_reasons": agg["fail_reasons"], "tokens": usage,
        "criteria": criteria_result(agg["precision"], stats["quantity"]),
    }
    fixer = {
        "config": meta["config"], "split": meta["split"],
        "quantity": {"positive_denominator": stats["positive_denominator"], "notes_with_marks": stats["notes_with_marks"],
                     "quantity": stats["quantity"]},
        "marks_total": stats["marks"], "judged_marks": agg["marks"], "judgment": agg["judgment"], "precision": agg["precision"],
        "fail_reasons": agg["fail_reasons"], "tables": feature_tables(marks, agg["items"]),
    }
    P.write_json(run_dir / "summary.json", summary)
    P.write_json(run_dir / "fixer-input.json", fixer)
    return summary


def pct(x):
    return "-" if x is None else f"{x:.1%}"


def print_summary(s: dict):
    print(f"회차 {s['run']} ({s['config']}, {s['split']}): 판정 {s['judgment']}, 표시 문항 {s['judged_marks']}개 / 함정 {s['traps']}개")
    for p, m in s["models"].items():
        why = f"  제외({', '.join(m['excluded_by'])})" if m["excluded"] else ""
        print(f"  {p:10s} 함정 거름 {pct(m['trap_filter'])}  답 없음 {pct(m['no_answer'])}{why}")
    print(f"정밀도 {pct(s['precision'])}  양 {pct(s['quantity'])} ({s['notes_with_marks']}/{s['positive_denominator']})  "
          f"모두 같은 답 {pct(s['all_same_rate'])}  갈림 {pct(s['disagree_rate'])}")
    if s["fail_reasons"]:
        print("  실패 이유:", ", ".join(f"{k} {v}" for k, v in s["fail_reasons"].items()))
    c = s["criteria"]
    print(f"통과 기준(정밀도 >= 2/3, 양 >= 1/3): 정밀도 {c['precision_ok']}, 양 {c['quantity_ok']}, 종합 {c['pass']}")
    print(f"토큰: 입력 {s['tokens']['total']['input_tokens']:,} + 출력 {s['tokens']['total']['output_tokens']:,}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--instructions", type=Path, help="판정 지시문 파일 (--dry-run 이 아니면 필요)")
    ap.add_argument("--dry-run", action="store_true", help="호출 없이 문항 수와 예상 호출 수만 보인다")
    args = ap.parse_args(argv)
    items = P.read_json(args.out / "rounds" / args.run / "items.json")
    n_trap = sum(1 for i in items if i["trap"])
    if args.dry_run:
        print(f"문항 {len(items)}개 (표시 {len(items) - n_trap}개, 함정 {n_trap}개), 제공자 {len(PROVIDERS)}곳")
        print(f"예상 호출 {len(items) * len(PROVIDERS)}회 (캐시에 있는 것은 부르지 않는다. 무효 응답은 최대 {RETRIES}번 더 부른다), 토큰 상한 {BUDGET:,}")
        return 0
    if not args.instructions:
        raise SystemExit("--instructions 가 필요하다")
    E.load_env()
    llm = LLM(run=args.run, budget=BUDGET, out_dir=args.out / "llm")
    summary = run_judge(args.out, args.run, args.instructions.read_text(encoding="utf-8"), llm)
    print_summary(summary)
    print(f"저장: {args.out / 'rounds' / args.run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
