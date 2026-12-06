"""표시의 키워드가 지금 노트의 중심인가를 세 모델에게 묻는다. 5개를 고르는 순서(rank.current) 안끼리 견주는 근거이고 통과 기준이 아니다.

  python -m experiments.reminder.central --out OUT --split tune|confirm --runs <회차> [<회차> ...] --instructions <지시문 파일> [--dry-run]

대상: 각 회차의 OUT/rounds/<회차>/marks.json 에서 후보 수(candidates)가 그 회차의 max_marks 를 넘는 노트의 표시만 (순서에 따라 표시가 달라지는 노트).
      여러 회차의 표시를 (지금 노트 id, key) 로 합쳐 한 번만 묻는다. marks.json 에 candidates 가 없으면 criteria 를 다시 돌려야 한다.
문항 id: sha256(["central", 지금 노트 id, key]) 의 앞 16자. 문항 글은 render() 의 모양이다.
함정: 분할마다 30개를 한 번 만들어 OUT/central-traps-<split>.json 에 고정한다. 그 분할의 노트 하나를 무작위로 고르고, 과목이 다른 노트의 키워드 가운데
      그 노트의 본문과 제목에 나오지 않는 것을 골라, 다른 노트에서 그 키워드가 나오는 문장을 넣는다. 기대 답은 중심 아님. id 는 같은 길이의 해시다.
프롬프트 = 지시문 + 문항 글 (judge.build_prompt). 응답은 {"central": true|false} 만 유효하다. 호출 실패나 무효 응답은 캐시 없이 세 번까지 다시 부르고, 그래도 안 되면 답 없음이다.

집계
 1. 모델별 함정 거름 비율 = 함정 가운데 false 로 답한 비율 (답 없음은 거르지 못한 것). 0.9 미만이면 그 모델을 뺀다.
 2. 모델별로 표시 문항의 답 없음 비율이 0.1 을 넘으면 그 모델을 뺀다.
 3. 남은 모델이 셋이면 둘 이상이 true 일 때, 둘이면 둘 다 true 일 때 중심이다 (답 없음은 true 가 아니다). 하나 이하면 판정이 성립하지 않는다 ("invalid").
 4. 회차마다: 대상 노트 수, 그 노트들의 표시 수, 중심으로 판정된 표시 수와 비율. 세 모델이 모두 같은 답을 낸 비율과 토큰도 낸다.

OUT/rounds/central-<split>/ 에 items.json, verdicts-<제공자>.json, summary.json 을 쓴다. --dry-run 은 아무것도 쓰지 않고 문항 수와 예상 호출 수만 보인다.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from experiments import env as E
from experiments.analogy.llm import LLM
from experiments.reminder import criteria as C
from experiments.reminder import prepare as P
from experiments.reminder.judge import BUDGET, NO_ANSWER_MAX, PROVIDERS, RETRIES, TRAP_MIN, build_prompt, pct, rate

TAG = "reminder-central"
TRAP_SEED = "reminder-central-traps-1"
TRAP_COUNT = 30
MAX_SENTENCES = 5
MAX_HEADINGS = 30
SENTENCE_LIMIT = 300


def central_id(note_id: str, key: str) -> str:
    raw = json.dumps(["central", note_id, key], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def clip(sentence: str) -> str:
    """줄바꿈을 공백으로 바꾸고 300자에서 자른다."""
    return sentence.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")[:SENTENCE_LIMIT]


def render(topic_name: str, title: str, headings: list[str], label: str, sentences: list[str]) -> str:
    sub = " · ".join(headings[:MAX_HEADINGS]) if headings else "(없음)"
    lines = "\n".join(f"  {i}. {s}" for i, s in enumerate(sentences, 1))
    return f"- 노트: {topic_name} / {title}\n  소제목: {sub}\n- 키워드: {label}\n- 키워드가 나오는 문장:\n{lines}"


def key_sentences(idx: C.NoteIndex, concept: dict) -> list[str]:
    """노트에서 key 의 언급이 든 문장을 위치 순으로 최대 5개 (같은 문장은 한 번만, 300자에서 자르고 줄바꿈은 공백으로)."""
    seen_idx, seen_text, out = set(), set(), []
    for o in idx.occurrences(concept):
        si = o["sentence"]
        if si is None or si in seen_idx:
            continue
        seen_idx.add(si)
        text = clip(idx.text(si))
        if text in seen_text:
            continue
        seen_text.add(text)
        out.append(text)
        if len(out) >= MAX_SENTENCES:
            break
    return out


def item_text(corpus: C.Corpus, note_id: str, concept_note_id: str, key: str) -> str:
    """note_id 노트의 과목·제목·소제목에, concept_note_id 노트에서 key 가 나오는 문장을 붙인 문항 글. 표시 문항은 두 노트가 같다."""
    n = corpus.by_id[note_id]
    concept = corpus.concept[concept_note_id][key]
    sentences = key_sentences(corpus.index(concept_note_id), concept)
    return render(n["topicName"], n["title"], C.heading_texts(n["body"]), concept["label"], sentences)


# ---------------------------------------------------------------- 표시 문항

def over_cap_notes(marks: dict) -> list[str]:
    """후보 수가 그 회차의 max_marks 를 넘는 노트 id (오름차순)."""
    cap = marks["config"]["max_marks"]
    return sorted(nid for nid, c in marks["candidates"].items() if c > cap)


def mark_items(corpus: C.Corpus, runs_marks: dict[str, dict]) -> tuple[list[dict], dict]:
    """회차들의 표시를 (지금 노트 id, key) 로 합친 문항과 회차별 {"notes", "marks", "ids"}."""
    rows, per_run = {}, {}
    for run, marks in runs_marks.items():
        notes = over_cap_notes(marks)
        ids = []
        for nid in notes:
            if nid not in corpus.by_id:
                raise SystemExit(f"회차 {run} 의 노트 {nid} 가 notes.jsonl 에 없다")
            for m in marks["marks"].get(nid, []):
                iid = central_id(nid, m["key"])
                ids.append(iid)
                if iid not in rows:
                    rows[iid] = {"id": iid, "text": item_text(corpus, nid, nid, m["key"]), "trap": False, "kind": None,
                                 "noteId": nid, "key": m["key"], "runs": []}
                rows[iid]["runs"].append(run)
        per_run[run] = {"notes": len(notes), "marks": len(ids), "ids": ids}
    return sorted(rows.values(), key=lambda r: r["id"]), per_run


# ---------------------------------------------------------------- 함정

def build_traps(notes: list[dict], split: str, warnings: list[str] | None = None) -> list[dict]:
    """notes: 그 분할의 노트들(개념 포함). 씨앗이 같으면 같은 함정이 나온다."""
    warnings = warnings if warnings is not None else []
    notes = sorted(notes, key=lambda n: n["id"])
    corpus = C.Corpus(notes)
    ids = [n["id"] for n in notes]
    rng = random.Random(f"{TRAP_SEED}|{split}")
    order = ids[:]
    rng.shuffle(order)
    traps = []
    for nid in order:
        if len(traps) >= TRAP_COUNT:
            break
        n = corpus.by_id[nid]
        body, title = C.norm(n["body"]), C.norm(n["title"])
        others = [o for o in ids if corpus.by_id[o]["topic"] != n["topic"]]
        rng.shuffle(others)
        for oid in others:
            usable = [k for k in sorted(corpus.concept[oid]) if k not in body and k not in title
                      and key_sentences(corpus.index(oid), corpus.concept[oid][k])]
            if usable:
                key = rng.choice(usable)
                traps.append({"id": central_id(nid, key), "text": item_text(corpus, nid, oid, key),
                              "noteId": nid, "key": key, "sourceNoteId": oid})
                break
    if len(traps) < TRAP_COUNT:
        warnings.append(f"함정을 {TRAP_COUNT}개 만들지 못했다 ({len(traps)}개)")
    return sorted(traps, key=lambda t: t["id"])


def load_or_build_traps(out: Path, split: str, notes_in_split: list[dict], warnings: list[str], write: bool = True) -> list[dict]:
    path = out / f"central-traps-{split}.json"
    if path.exists():
        data = P.read_json(path)
        if data.get("split") != split:
            raise SystemExit(f"{path} 의 분할이 {split} 가 아니다")
        return data["traps"]
    traps = build_traps(notes_in_split, split, warnings)
    if write:
        P.write_json(path, {"split": split, "seed": TRAP_SEED, "traps": traps})
    return traps


def trap_items(traps: list[dict]) -> list[dict]:
    return [{"id": t["id"], "text": t["text"], "trap": True, "kind": "foreign", "noteId": t["noteId"], "key": t["key"], "runs": []}
            for t in traps]


def build_items(out: Path, split: str, runs: list[str], write_traps: bool = True) -> tuple[list[dict], dict, list[str]]:
    """문항(표시 + 함정, id 오름차순), 회차별 {"notes", "marks", "ids"}, 경고."""
    runs_marks = {}
    for run in runs:
        marks = P.read_json(out / "rounds" / run / "marks.json")
        if marks["split"] != split:
            raise SystemExit(f"회차 {run} 의 표시는 {marks['split']} 분할의 것이다 (--split {split})")
        if "candidates" not in marks:
            raise SystemExit(f"회차 {run} 의 marks.json 에 후보 수(candidates)가 없다. criteria 를 다시 돌린다")
        runs_marks[run] = marks
    notes = P.load_notes(out)
    corpus = C.Corpus(notes)
    in_split = [corpus.by_id[i] for i in P.load_split(out)[split] if i in corpus.by_id]
    warnings: list[str] = []
    marks, per_run = mark_items(corpus, runs_marks)
    traps = load_or_build_traps(out, split, in_split, warnings, write_traps)
    items = marks + trap_items(traps)
    if len({i["id"] for i in items}) != len(items):
        raise SystemExit("문항 id 가 겹친다")
    return sorted(items, key=lambda i: i["id"]), per_run, warnings


# ---------------------------------------------------------------- 호출

def parse_answer(result):
    """응답 -> {"central": bool}, 유효하지 않으면 None."""
    if result is None or getattr(result, "error", None):
        return None
    j = result.json
    if not isinstance(j, dict) or not isinstance(j.get("central"), bool):
        return None
    return {"central": j["central"]}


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

def aggregate(items: list[dict], per_run: dict, answers: dict[str, dict[str, bool | None]]) -> dict:
    """answers: {제공자: {문항 id: true | false | None(답 없음)}}. 모델 제외, 중심 판정, 회차별 수치를 낸다."""
    marks = [i for i in items if not i["trap"]]
    traps = [i for i in items if i["trap"]]
    models = {}
    for p in PROVIDERS:
        a = answers[p]
        filt = rate(sum(1 for t in traps if a.get(t["id"]) is False), len(traps))
        no_answer = rate(sum(1 for m in marks if a.get(m["id"]) is None), len(marks))
        why = []
        if filt is None or filt < TRAP_MIN:
            why.append("trap_filter")
        if no_answer is not None and no_answer > NO_ANSWER_MAX:
            why.append("no_answer")
        models[p] = {"trap_filter": filt, "no_answer": no_answer, "excluded": bool(why), "excluded_by": why}
    kept = [p for p in PROVIDERS if not models[p]["excluded"]]
    valid = len(kept) >= 2
    need = 2 if len(kept) == 3 else len(kept)
    central, same = {}, 0
    for m in marks:
        got = [answers[p].get(m["id"]) for p in PROVIDERS]
        same += None not in got and len(set(got)) == 1
        central[m["id"]] = (sum(1 for p in kept if answers[p].get(m["id"]) is True) >= need) if valid else None
    runs = {}
    for run, r in per_run.items():
        n_central = sum(1 for i in r["ids"] if central[i]) if valid else None
        runs[run] = {"notes": r["notes"], "marks": r["marks"], "central": n_central,
                     "ratio": rate(n_central, r["marks"]) if valid else None}
    n = len(marks)
    return {"judgment": "valid" if valid else "invalid", "models": models, "kept": kept, "marks": n, "traps": len(traps),
            "runs": runs, "all_same_rate": rate(same, n), "items": central}


# ---------------------------------------------------------------- 실행

def run_central(out: Path, split: str, runs: list[str], instructions: str, llm) -> dict:
    items, per_run, warnings = build_items(out, split, runs)
    name = f"central-{split}"
    run_dir = out / "rounds" / name
    P.write_json(run_dir / "items.json", items)
    prompts = {i["id"]: build_prompt(instructions, i["text"]) for i in items}
    raw = ask_all(llm, prompts)
    for p in PROVIDERS:
        P.write_json(run_dir / f"verdicts-{p}.json", [{"id": i["id"], **raw[p][i["id"]]} for i in items])
    answers = {p: {i: (r["answer"]["central"] if r["answer"] else None) for i, r in raw[p].items()} for p in PROVIDERS}
    agg = aggregate(items, per_run, answers)
    usage = {"total": llm.usage(run=name, tag=TAG), **{p: llm.usage(run=name, tag=TAG, provider=p) for p in PROVIDERS}}
    summary = {
        "name": name, "split": split, "runs": agg["runs"], "judgment": agg["judgment"], "items": len(items),
        "marks": agg["marks"], "traps": agg["traps"],
        "models": {p: {**agg["models"][p], "model": E.model_for(p), "effort": E.effort()} for p in PROVIDERS},
        "all_same_rate": agg["all_same_rate"], "tokens": usage, "warnings": warnings,
        "central": agg["items"],
    }
    P.write_json(run_dir / "summary.json", summary)
    return summary


def print_summary(s: dict):
    print(f"{s['name']}: 판정 {s['judgment']}, 표시 문항 {s['marks']}개 / 함정 {s['traps']}개")
    for p, m in s["models"].items():
        why = f"  제외({', '.join(m['excluded_by'])})" if m["excluded"] else ""
        print(f"  {p:10s} 함정 거름 {pct(m['trap_filter'])}  답 없음 {pct(m['no_answer'])}{why}")
    for run, r in s["runs"].items():
        c = "-" if r["central"] is None else r["central"]
        print(f"  {run}: 대상 노트 {r['notes']}개, 표시 {r['marks']}개, 중심 {c}개 ({pct(r['ratio'])})")
    print(f"모두 같은 답 {pct(s['all_same_rate'])}")
    print(f"토큰: 입력 {s['tokens']['total']['input_tokens']:,} + 출력 {s['tokens']['total']['output_tokens']:,}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=("tune", "confirm"), required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--instructions", type=Path, help="판정 지시문 파일 (--dry-run 이 아니면 필요)")
    ap.add_argument("--dry-run", action="store_true", help="호출 없이 문항 수와 예상 호출 수만 보인다")
    args = ap.parse_args(argv)
    if len(set(args.runs)) != len(args.runs):
        raise SystemExit("--runs 에 같은 회차가 겹친다")
    if args.dry_run:
        items, _, _ = build_items(args.out, args.split, args.runs, write_traps=False)
        n_trap = sum(1 for i in items if i["trap"])
        print(f"문항 {len(items)}개 (표시 {len(items) - n_trap}개, 함정 {n_trap}개), 제공자 {len(PROVIDERS)}곳")
        print(f"예상 호출 {len(items) * len(PROVIDERS)}회 (캐시에 있는 것은 부르지 않는다. 무효 응답은 최대 {RETRIES}번 더 부른다), 토큰 상한 {BUDGET:,}")
        return 0
    if not args.instructions:
        raise SystemExit("--instructions 가 필요하다")
    E.load_env()
    llm = LLM(run=f"central-{args.split}", budget=BUDGET, out_dir=args.out / "llm")
    summary = run_central(args.out, args.split, args.runs, args.instructions.read_text(encoding="utf-8"), llm)
    print_summary(summary)
    for w in summary["warnings"]:
        print("경고:", w, file=sys.stderr)
    print(f"저장: {args.out / 'rounds' / summary['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
