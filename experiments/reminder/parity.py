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

판정을 입력으로 받는 경로(criteria.Decisions)의 고정 입력은 같은 노트 위에 두 파일을 더한다.
  decisions.json           지어낸 판정: {"decision": {"enabled", "prompt_version", "min_sense", "min_explains"}, "pairs": [{"noteId", "key", "sourceNoteId",
                           "currentSentence", "sourceSentence", "promptVersion", "sense", "explains", "scenario"}]}
                           decision 은 config.json 의 sense.decision 을 이 값으로 바꿔 쓴다는 뜻이다 (config.json 은 enabled 가 false 다). 쌍은 (지금 노트, key, 예전 노트,
                           지금 문장 글, 예전 문장 글, promptVersion)으로 알아본다. sense·explains 가 null 이면 그 질문은 답이 없다. scenario 는 사람이 읽는 설명이다 (대조에 쓰지 않는다).
  expected-decisions.json  expected.json 과 같은 모양. 같은 (노트, 그만 보기) 경우마다 decisions.json 을 쓴 표시 결과다.
키워드마다 6번 기준을 적용하지 않고 고른 가장 좋은 예전 노트의 쌍이 판정을 물은 쌍이다. 그 쌍에 쓸 수 있는 판정(같은 문장, 같은 promptVersion, 두 확률 모두 있음)이 있으면
문턱 이상(>=)일 때만 그 쌍을 후보로 두고 아니면 그 키워드는 표시하지 않는다 (다른 예전 노트로 넘어가지 않는다). 쓸 수 있는 판정이 없으면 그 키워드는 6번 기준을 적용한 지금의 계산 그대로다.
판정을 쓰지 않으면(enabled 가 false 이거나 판정이 없으면) expected.json 이 결과다.

BE 는 notes.json 과 config.json 을 읽어 경우마다 같은 표시를 같은 순서로 내야 한다. 위치는 UTF-16 코드 단위다.
topics.json 은 BE 가 notes.json 의 when 을 채우는 규칙(주제의 학기 순번)을 대조하는 입력이다. 표시를 고르는 기준은 notes.json 의 when 만 본다.

  python -m experiments.reminder.parity            현재 코드의 결과가 expected.json 과 같은지, when 이 topics.json 의 학기 순번과 맞는지 본다 (다르면 종료 코드 1)
  python -m experiments.reminder.parity --write    expected.json 을 현재 코드의 결과로 다시 쓴다
  python -m experiments.reminder.parity --write --add <노트 id> <그만 볼 key> [<key> ...]    그만 보기 경우를 하나 더한다

  python -m experiments.reminder.parity --decisions            expected-decisions.json 이 현재 코드의 결과와 같은지 본다 (다르면 종료 코드 1)
  python -m experiments.reminder.parity --decisions --write    expected-decisions.json 을 decisions.json 으로 다시 쓴다
  python -m experiments.reminder.parity --make-decisions       decisions.json 을 노트에서 다시 만들고 expected-decisions.json 도 쓴다 (손으로 고친 값은 사라진다)

expected.json 의 경우마다 (noteId, dismissed)가 입력이고 marks 가 출력이다. --write 는 입력을 읽어 marks 를 다시 계산하고, 빠진 노트에는 dismissed 가 빈 경우를 채운다.
"""

import argparse
import copy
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


# ---------------------------------------------------------------- 판정 입력

DECISIONS = "decisions.json"
EXPECTED_DECISIONS = "expected-decisions.json"
PROMPT_VERSION = "reminder-sense-1"
OLD_PROMPT_VERSION = "reminder-sense-0"
DECISION_CONFIG = {"enabled": True, "prompt_version": PROMPT_VERSION, "min_sense": 0.9, "min_explains": 0.9}
# 가장 좋은 쌍(6번 기준을 적용하지 않고 고른 쌍)에 번갈아 매기는 지어낸 판정. 6번 기준을 통과하는 쌍(kept)과 거르는 쌍(rejected)을 따로 센다.
# 칸은 (설명, 같은 개념 확률, 설명 확률[, promptVersion]). 확률 None 은 판정이 없다는 뜻(쌍을 쓰지 않음), "null" 은 그 질문만 답이 없다는 뜻이다.
KEPT_SCENARIOS = (
    ("통과 쌍, 판정도 통과", 0.97, 0.95),
    ("통과 쌍, 같은 개념이 문턱 아래(0.89)라 판정이 거름", 0.89, 0.97),
    ("통과 쌍, 설명이 문턱 아래(0.89)라 판정이 거름", 0.97, 0.89),
    ("통과 쌍, 판정 없음이라 6번 기준을 따름", None, None),
    ("통과 쌍, 문턱과 같은 값(0.9, 0.9)이라 통과", 0.9, 0.9),
    ("통과 쌍, 같은 개념만 답이 있어 판정이 없는 것으로 보고 6번 기준을 따름", 0.1, "null"),
    ("통과 쌍, 문턱 바로 위(0.91, 0.91)라 통과", 0.91, 0.91),
    ("통과 쌍, 같은 개념이 낮아(0.1) 판정이 거름", 0.1, 0.97),
    ("통과 쌍, 설명만 답이 있어 판정이 없는 것으로 보고 6번 기준을 따름", "null", 0.1),
    ("통과 쌍, 둘 다 낮아(0.05, 0.05) 판정이 거름", 0.05, 0.05),
    ("통과 쌍, 다른 promptVersion의 판정(거르는 값)이라 없는 것으로 보고 6번 기준을 따름", 0.0, 0.0, OLD_PROMPT_VERSION),
)
REJECTED_SCENARIOS = (
    ("6번 기준이 거른 쌍, 판정이 통과시킴", 0.97, 0.95),
    ("6번 기준이 거른 쌍, 같은 개념만 답이 있어 판정이 없는 것으로 보고 6번 기준을 따름", 0.97, "null"),
    ("6번 기준이 거른 쌍, 다른 promptVersion의 판정(통과하는 값)이라 없는 것으로 보고 6번 기준을 따름", 0.97, 0.95, OLD_PROMPT_VERSION),
)
STALE = "예전 문장이 바뀐 뒤의 오래된 판정(쌍이 맞지 않아 판정 없음, 6번 기준을 따름)"
STALE_CURRENT = "지금 문장이 바뀐 뒤의 오래된 판정(쌍이 맞지 않아 판정 없음, 6번 기준을 따름)"
OTHER_FAILS = "가장 좋은 쌍의 판정이 거르는 값이고 다른 예전 노트는 6번 기준을 통과하지만 표시하지 않는다"
OTHER_ONLY = "가장 좋은 쌍에는 판정이 없고 다른 쌍에만 판정(거르는 값)이 있다. 그 판정은 쓰이지 않고 6번 기준을 따름"
BEST_PASSES = "가장 좋은 쌍의 판정이 통과이고 다른 쌍의 판정은 거르는 값이다. 가장 좋은 쌍이 표시됨"


def _pair_of(m: dict, note_id: str) -> tuple:
    return (note_id, m["key"], m["source"]["noteId"], m["current"]["sentence"]["text"], m["source"]["sentence"]["text"])


def _without(notes: list[dict], note_id: str) -> C.Corpus:
    return C.Corpus([n for n in notes if n["id"] != note_id])


def make_decisions(directory: Path = DIR) -> dict:
    """노트와 설정에서 지어낸 판정을 만든다. 판정을 물은 쌍은 6번 기준을 끄고 상한 없이 낸 후보(키워드마다 가장 좋은 예전 노트)다.
    예전 노트가 둘 이상인 키워드에서 세 경우(다른 쌍은 쓰이지 않는다)를 만들고, 나머지는 6번 기준을 통과하는 쌍과 거르는 쌍에 시나리오를 번갈아 매긴다."""
    notes, config = load(directory)
    off = copy.deepcopy(config)
    off["sense"].update({"min_shared": 0, "min_topic_overlap": 0.0, "min_key_context": 0.0})
    off["max_marks"] = 10 ** 6
    on = copy.deepcopy(config)
    on["max_marks"] = 10 ** 6
    corpus = C.Corpus(notes)
    best, multi = [], []                                     # best: 판정을 물은 쌍들, multi: 예전 노트가 둘 이상인 키워드 (가장 좋은 쌍, 다음 쌍, 가장 좋은 쌍이 6번 기준 통과, 다음 노트가 6번 기준 통과)
    for n in notes:
        passing = {(m["key"], m["source"]["noteId"]) for m in C.candidates(n, corpus, on)}
        trace = []
        found = C.candidates(n, corpus, off, trace=trace)
        many = {e["key"] for e in trace if e["reason"] == "outranked"}
        for m in found:
            pair = _pair_of(m, n["id"])
            best.append((pair, (m["key"], m["source"]["noteId"]) in passing))
            if m["key"] in many:
                rest = _without(notes, m["source"]["noteId"])
                second = next((x for x in C.candidates(n, rest, off) if x["key"] == m["key"]), None)
                alt_pass = any(x["key"] == m["key"] for x in C.candidates(n, rest, on))
                if second is not None:
                    multi.append((pair, _pair_of(second, n["id"]), (m["key"], m["source"]["noteId"]) in passing, alt_pass))
    pairs = []

    def add(pair, name, sense, explains, version=PROMPT_VERSION, sentence=None):
        pairs.append({"noteId": pair[0], "key": pair[1], "sourceNoteId": pair[2], "currentSentence": pair[3], "sourceSentence": sentence or pair[4],
                      "promptVersion": version, "sense": None if sense == "null" else sense, "explains": None if explains == "null" else explains, "scenario": name})

    special = {}
    a = next((m for m in multi if m[3]), None)
    b = next((m for m in multi if m[2] and m is not a), None)
    c = next((m for m in multi if m is not a and m is not b), None)
    if a is None or b is None or c is None:
        raise SystemExit("예전 노트가 둘 이상인 키워드가 모자라 판정 경우를 만들 수 없다")
    add(a[0], OTHER_FAILS, 0.1, 0.97)
    add(b[1], OTHER_ONLY, 0.0, 0.0)
    add(c[0], BEST_PASSES, 0.97, 0.95)
    add(c[1], BEST_PASSES, 0.0, 0.0)
    special = {a[0], b[0], c[0]}
    kept = [p for p, ok in best if ok and p not in special]
    rejected = [p for p, ok in best if not ok and p not in special]
    free = []                                                # 판정이 없는 통과 쌍 (오래된 판정을 붙일 자리)
    for group, scenarios in ((kept, KEPT_SCENARIOS), (rejected, REJECTED_SCENARIOS)):
        for i, pair in enumerate(group):
            name, sense, explains, *version = scenarios[i % len(scenarios)]
            if sense is None and explains is None:           # 판정 없음: 쓰지 않는다
                if group is kept:
                    free.append(pair)
                continue
            add(pair, name, sense, explains, *version)
    if free:                                                 # 판정이 없는 통과 쌍 하나에 예전 문장이 다른 오래된 판정을 붙인다 (거르는 값이지만 맞지 않아 쓰이지 않는다)
        add(free[0], STALE, 0.0, 0.0, sentence=free[0][4] + " (고치기 전)")
    if len(free) > 1:                                        # 다른 하나에는 지금 문장이 다른 오래된 판정을 붙인다 (같은 까닭으로 쓰이지 않는다)
        stale = free[1]
        add((*stale[:3], stale[3] + " (고치기 전)", stale[4]), STALE_CURRENT, 0.0, 0.0)
    return {"decision": dict(DECISION_CONFIG), "pairs": pairs}


def load_decisions_file(directory: Path = DIR) -> dict:
    return json.loads((directory / DECISIONS).read_text(encoding="utf-8"))


def load_decisions(directory: Path = DIR) -> C.Decisions:
    return C.Decisions.from_json(load_decisions_file(directory))


def decision_config(directory: Path = DIR) -> dict:
    """config.json 에 decisions.json 의 decision(설정 sense.decision)을 얹은 설정."""
    config = copy.deepcopy(load(directory)[1])
    config["sense"]["decision"] = load_decisions_file(directory)["decision"]
    return config


def compute_decisions(directory: Path = DIR) -> dict:
    """expected.json 과 같은 (노트, 그만 보기) 경우마다 decisions.json 을 쓴 표시를 낸다."""
    notes = load(directory)[0]
    cfg = C.resolve_config(decision_config(directory))
    corpus = C.Corpus(notes)
    decisions = load_decisions(directory)
    by_id = {n["id"]: n for n in notes}
    cases = []
    for note_id, dismissed in read_inputs(directory):
        ms = C.marks(by_id[note_id], corpus, cfg, frozenset(dismissed), decisions=decisions)
        cases.append({"noteId": note_id, "dismissed": list(dismissed), "marks": [mark_view(m) for m in ms]})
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


def check_cases(want: dict, got: dict) -> int:
    key = lambda c: (c["noteId"], tuple(c["dismissed"]))
    want_cases, got_cases = {key(c): c for c in want["cases"]}, {key(c): c for c in got["cases"]}
    bad = [k for k in sorted(set(want_cases) | set(got_cases)) if want_cases.get(k) != got_cases.get(k)]
    order_bad = [key(c) for c in want["cases"]] != [key(c) for c in got["cases"]]
    print("같다" if not bad and not order_bad else f"다르다: {len(bad)}개 경우" + (" (순서)" if order_bad else ""))
    return 1 if bad or order_bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="expected.json (--decisions 와 함께면 expected-decisions.json)을 다시 쓴다")
    ap.add_argument("--add", action="append", nargs="+", metavar=("NOTE_ID", "KEY"), default=[],
                    help="--write 와 함께: 그만 보기 경우 하나 (노트 id, key ...)")
    ap.add_argument("--decisions", action="store_true", help="판정을 입력으로 받는 경로의 고정 입력(expected-decisions.json)을 대상으로 한다")
    ap.add_argument("--make-decisions", action="store_true", help="decisions.json 을 노트에서 만들고 expected-decisions.json 도 쓴다")
    ap.add_argument("--dir", type=Path, default=DIR)
    args = ap.parse_args(argv)
    if args.add and not args.write:
        ap.error("--add 는 --write 와 함께 쓴다")
    if any(len(a) < 2 for a in args.add):
        ap.error("--add 는 노트 id 와 key 를 하나 이상 받는다")
    if args.add and (args.decisions or args.make_decisions):
        ap.error("--add 는 expected.json 의 경우를 더한다. --decisions·--make-decisions 와 함께 쓰지 않는다")
    if args.make_decisions or args.decisions:
        path = args.dir / EXPECTED_DECISIONS
        if args.make_decisions:
            (args.dir / DECISIONS).write_text(json.dumps(make_decisions(args.dir), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        got = compute_decisions(args.dir)
        if args.make_decisions or args.write:
            path.write_text(format_expected(got), encoding="utf-8")
            print(f"{DECISIONS}, {EXPECTED_DECISIONS} 를 썼다: 판정 {len(load_decisions(args.dir))}개, 경우 {len(got['cases'])}개, 표시 {sum(len(c['marks']) for c in got['cases'])}개")
            return 0
        return check_cases(json.loads(path.read_text(encoding="utf-8")), got)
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
    return check_cases(want, got)


if __name__ == "__main__":
    sys.exit(main())
