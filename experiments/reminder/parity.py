"""BE 가 같은 기준을 구현했는지 대조하는 고정 입력. 입력과 기대 출력은 tests/experiments/fixtures/reminder/parity/ 에 있다.

  config.json    configs/production.json 과 값이 같다 (테스트가 확인한다). 문턱을 고정 입력에 맞춰 낮추지 않는다.
  topics.json    [{"id": 주제 UUID, "name", "termYear": 정수|null, "term": "first"|"summer"|"second"|"winter"|null}]
                 최상위 주제의 수강 학기다. 학기 순번 = termYear * 4 + (first 0, summer 1, second 2, winter 3). 학기를 적지 않은 주제는 둘 다 null 이다.
  notes.json     지어낸 노트. "서버가 보는 모양"의 기록이고 id·topic 은 UUID 꼴 문자열이다. when 은 그 노트의 최상위 주제의 학기 순번이고
                 학기를 적지 않은 주제의 노트와 미분류 노트(topic null)는 null 이다. 작성 시각이 아니다. 개념 목록은 지어낸 본문에 실제 추출기(extract-det-3)를
                 돌려 굳힌 뒤 경우를 만들려고 손으로 다듬었다.
  expected.json  {"cases": [{"noteId", "dismissed": [key ...], "marks": [...]}]}
                 모든 노트에 dismissed 가 빈 경우가 하나씩 있고, 그 뒤에 그만 보기가 걸린 경우가 있다.
                 mark 는 BE 가 대조할 값만 둔다: key, label, timing, current{start, end, surface}, source{noteId, sentence{start, end, text}}.
                 marks 의 순서도 대조 대상이다.

BE 는 notes.json 과 config.json 을 읽어 경우마다 같은 표시를 같은 순서로 내야 한다. 위치는 UTF-16 코드 단위다.
topics.json 은 BE 가 notes.json 의 when 을 채우는 규칙(주제의 학기 순번)을 대조하는 입력이다. 표시를 고르는 기준은 notes.json 의 when 만 본다.

  python -m experiments.reminder.parity            현재 코드의 결과가 expected.json 과 같은지, when 이 topics.json 의 학기 순번과 맞는지 본다 (다르면 종료 코드 1)
  python -m experiments.reminder.parity --write    expected.json 을 현재 코드의 결과로 다시 쓴다
  python -m experiments.reminder.parity --write --add <노트 id> <그만 볼 key> [<key> ...]    그만 보기 경우를 하나 더한다

expected.json 의 경우마다 (noteId, dismissed)가 입력이고 marks 가 출력이다. --write 는 입력을 읽어 marks 를 다시 계산하고, 빠진 노트에는 dismissed 가 빈 경우를 채운다.
"""

import argparse
import json
import sys
from pathlib import Path

from experiments.reminder import criteria as C

DIR = Path(__file__).resolve().parents[2] / "tests" / "experiments" / "fixtures" / "reminder" / "parity"
TERM_ORDER = {"first": 0, "summer": 1, "second": 2, "winter": 3}


def term_ordinal(year, term):
    """수강 학기의 순번: year * 4 + (first 0, summer 1, second 2, winter 3). 학기를 적지 않았으면(둘 중 하나라도 null) None."""
    if year is None or term is None:
        return None
    return year * 4 + TERM_ORDER[term]


def load_topics(directory: Path = DIR) -> list[dict]:
    return json.loads((directory / "topics.json").read_text(encoding="utf-8"))


def when_problems(notes: list[dict], topics: list[dict]) -> list[str]:
    """notes 의 when 이 주제의 학기 순번과 다른 노트를 알린다. 미분류 노트(topic null)의 when 은 null 이다."""
    by_id = {t["id"]: t for t in topics}
    out = []
    for n in notes:
        if n["topic"] is None:
            want = None
        elif n["topic"] not in by_id:
            out.append(f"{n['id']}: topics.json 에 없는 주제 {n['topic']}")
            continue
        else:
            want = term_ordinal(by_id[n["topic"]]["termYear"], by_id[n["topic"]]["term"])
        if n["when"] != want:
            out.append(f"{n['id']}: when {n['when']} != {want}")
    return out


def load(directory: Path = DIR) -> tuple[list[dict], dict]:
    notes = json.loads((directory / "notes.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    return notes, config


def mark_view(m: dict) -> dict:
    """marks() 의 표시에서 BE 가 대조할 값만 남긴다."""
    c, s = m["current"], m["source"]["sentence"]
    return {"key": m["key"], "label": m["label"], "timing": m["source"]["timing"],
            "current": {"start": c["start"], "end": c["end"], "surface": c["surface"]},
            "source": {"noteId": m["source"]["noteId"], "sentence": {"start": s["start"], "end": s["end"], "text": s["text"]}}}


def read_inputs(directory: Path = DIR) -> list[tuple[str, tuple[str, ...]]]:
    """기존 expected.json 의 (노트 id, 그만 볼 key) 목록. 파일이 없으면 빈 목록."""
    path = directory / "expected.json"
    if not path.exists():
        return []
    return [(c["noteId"], tuple(c["dismissed"])) for c in json.loads(path.read_text(encoding="utf-8"))["cases"]]


def compute(directory: Path = DIR, extra=()) -> dict:
    """노트마다 dismissed 가 빈 경우를 먼저, 그 노트의 그만 보기 경우를 그 뒤에 둔다. 입력은 expected.json 에서 읽고 extra 를 더한다."""
    notes, config = load(directory)
    cfg = C.resolve_config(config)
    corpus = C.Corpus(notes)
    wanted = [*read_inputs(directory), *((i, tuple(d)) for i, d in extra)]
    cases = []
    for n in notes:
        mine = [()] + [d for i, d in wanted if i == n["id"] and d]
        seen = []
        for d in mine:
            if d in seen:
                continue
            seen.append(d)
            ms = C.marks(n, corpus, cfg, frozenset(d))
            cases.append({"noteId": n["id"], "dismissed": list(d), "marks": [mark_view(m) for m in ms]})
    unknown = {i for i, _ in wanted} - {n["id"] for n in notes}
    if unknown:
        raise SystemExit(f"notes.json 에 없는 노트 id: {', '.join(sorted(unknown))}")
    return {"cases": cases}


def format_expected(data: dict) -> str:
    """경우 하나가 눈에 들어오게 표시 하나를 한 줄로 쓴다."""
    dump = lambda o: json.dumps(o, ensure_ascii=False, separators=(", ", ": "))
    out = ['{"cases": [']
    for i, c in enumerate(data["cases"]):
        out.append(' {')
        out.append(f'  "noteId": {dump(c["noteId"])},')
        out.append(f'  "dismissed": {dump(c["dismissed"])},')
        if c["marks"]:
            out.append('  "marks": [')
            out += [f"   {dump(m)}" + ("," if j < len(c["marks"]) - 1 else "") for j, m in enumerate(c["marks"])]
            out.append("  ]")
        else:
            out.append('  "marks": []')
        out.append(" }" + ("," if i < len(data["cases"]) - 1 else ""))
    out.append("]}")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="expected.json 을 다시 쓴다")
    ap.add_argument("--add", action="append", nargs="+", metavar=("NOTE_ID", "KEY"), default=[],
                    help="--write 와 함께: 그만 보기 경우 하나 (노트 id, key ...)")
    ap.add_argument("--dir", type=Path, default=DIR)
    args = ap.parse_args(argv)
    if args.add and not args.write:
        ap.error("--add 는 --write 와 함께 쓴다")
    if any(len(a) < 2 for a in args.add):
        ap.error("--add 는 노트 id 와 key 를 하나 이상 받는다")
    got = compute(args.dir, [(a[0], a[1:]) for a in args.add])
    path = args.dir / "expected.json"
    if args.write:
        path.write_text(format_expected(got), encoding="utf-8")
        print(f"expected.json 을 썼다: 경우 {len(got['cases'])}개, 표시 {sum(len(c['marks']) for c in got['cases'])}개")
        return 0
    want = json.loads(path.read_text(encoding="utf-8"))
    problems = when_problems(load(args.dir)[0], load_topics(args.dir))
    if problems:
        print(f"다르다: when 이 주제의 학기 순번과 다른 노트 {len(problems)}개")
        return 1
    key = lambda c: (c["noteId"], tuple(c["dismissed"]))
    want_cases, got_cases = {key(c): c for c in want["cases"]}, {key(c): c for c in got["cases"]}
    bad = [k for k in sorted(set(want_cases) | set(got_cases)) if want_cases.get(k) != got_cases.get(k)]
    order_bad = [key(c) for c in want["cases"]] != [key(c) for c in got["cases"]]
    print("같다" if not bad and not order_bad else f"다르다: {len(bad)}개 경우" + (" (순서)" if order_bad else ""))
    return 1 if bad or order_bad else 0


if __name__ == "__main__":
    sys.exit(main())
