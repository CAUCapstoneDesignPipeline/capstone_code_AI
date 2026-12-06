"""표시와 함정을 판정 문항으로 만든다.

  python -m experiments.reminder.items --out OUT --run <회차> --split tune|confirm [--sample 150]

표시: 그 회차의 표시 전체를 고정 id(sha256(지금 노트 id, key, 예전 노트 id, 예전 문장 start)의 앞 16자) 오름차순으로 세워 앞에서 --sample 개.
      표시가 그보다 적으면 전부다. 회차가 바뀌어도 같은 표시는 같은 id 와 같은 문항 글이 되어 LLM 캐시를 다시 쓴다.
함정: experiments/reminder/judge/traps.v1.md 의 설계대로 분할마다 50개(무관한 짝 25 + 흔한 낱말 25)를 한 번 만들어 OUT/traps-<split>.json 에 고정하고 다시 쓴다.
      지금 노트와 예전 노트는 모두 그 분할의 노트에서 고르므로 조정용과 확인용 함정은 서로 다른 노트에서 나온다.
      함정의 id 도 같은 길이의 해시라 id 로는 표시와 구별되지 않는다.
OUT/rounds/<회차>/items.json: [{"id", "text", "trap", "kind": null|"unrelated"|"generic", "features"}] id 오름차순. 판정 모델에는 text 만 간다.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from experiments.reminder import criteria as C
from experiments.reminder import prepare as P

TRAP_SEED = "reminder-traps-1"
TRAP_EACH = 25
MIN_OLD_CHARS = 40
GENERIC_WORDS = ("경우", "방법", "결과", "사용", "과정", "문제", "예시", "특징", "종류", "정의", "장점", "단점", "이유",
                 "다음", "부분", "전체", "기본", "필요", "가능", "구조", "단계", "조건", "내용", "개념", "설명")
SENTENCE_LIMIT = 600


def item_id(current_id: str, key: str, old_id: str, old_start: int) -> str:
    raw = json.dumps([current_id, key, old_id, old_start], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def clip(sentence: str) -> str:
    """줄바꿈을 공백으로 바꾸고 600자에서 자른다."""
    return sentence.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")[:SENTENCE_LIMIT]


def render(label: str, cur_topic: str, cur_title: str, cur_sentence: str, old_topic: str, old_title: str, old_sentence: str) -> str:
    return (f"- 키워드: {label}\n"
            f"- 지금 노트: {cur_topic} / {cur_title}\n  문장: {clip(cur_sentence)}\n"
            f"- 예전 노트: {old_topic} / {old_title}\n  문장: {clip(old_sentence)}")


# ---------------------------------------------------------------- 표시 문항

def mark_items(marks_by_note: dict, notes_by_id: dict, sample: int) -> list[dict]:
    rows = []
    for nid, ms in marks_by_note.items():
        cur = notes_by_id[nid]
        for m in ms:
            s, cs = m["source"], m["current"]["sentence"]
            rows.append({
                "id": item_id(nid, m["key"], s["noteId"], s["sentence"]["start"]),
                "text": render(m["label"], cur["topicName"], cur["title"], cs["text"], s["topicName"], s["title"], s["sentence"]["text"]),
                "trap": False, "kind": None,
                "features": {**m["features"], "key_chars": len(m["key"]), "mentions": s["mentions"],
                             "sentence_chars": len(s["sentence"]["text"]), "timing": s["timing"], "score": m["score"]}})
    rows.sort(key=lambda r: r["id"])
    return rows[:sample]


# ---------------------------------------------------------------- 함정

def _norm_bodies(notes: list[dict]) -> dict:
    return {n["id"]: (C.norm(n["body"]), C.norm(n["title"])) for n in notes}


def _long_sentences(idx: C.NoteIndex) -> list[int]:
    return [i for i, (s, e, _) in enumerate(idx.sentences) if e - s >= MIN_OLD_CHARS]


def _side(n: dict, idx: C.NoteIndex, si: int) -> dict:
    v = C.sentence_view(idx, si)
    return {"noteId": n["id"], "topicName": n["topicName"], "title": n["title"], "sentence": v["text"], "start": v["start"]}


def _trap(kind: str, label: str, key: str, cur: dict, old: dict) -> dict:
    return {"id": item_id(cur["noteId"], key, old["noteId"], old["start"]), "kind": kind, "label": label,
            "text": render(label, cur["topicName"], cur["title"], cur["sentence"], old["topicName"], old["title"], old["sentence"]),
            "current": cur, "source": old}


def build_traps(notes: list[dict], split: str, warnings: list[str] | None = None) -> list[dict]:
    """notes: 그 분할의 노트들(개념 포함). 씨앗이 같으면 같은 함정이 나온다."""
    warnings = warnings if warnings is not None else []
    notes = sorted(notes, key=lambda n: n["id"])
    corpus = C.Corpus(notes)
    ids = [n["id"] for n in notes]
    bodies = _norm_bodies(notes)

    # 1. 무관한 짝: 지금 노트의 개념 하나와 그 문장, 예전 노트는 과목이 다르고 본문·제목 어디에도 그 키워드가 없는 노트의 40자 이상 문장
    rng = random.Random(f"{TRAP_SEED}|{split}|unrelated")
    order = ids[:]
    rng.shuffle(order)
    unrelated = []
    for nid in order:
        if len(unrelated) >= TRAP_EACH:
            break
        n, idx = corpus.by_id[nid], corpus.index(nid)
        usable = []
        for key in sorted(corpus.concept[nid]):
            occ = idx.occurrences(corpus.concept[nid][key])
            if occ and occ[0]["sentence"] is not None:
                usable.append((key, occ[0]["sentence"]))
        if not usable:
            continue
        key, si = rng.choice(usable)
        pool = [o for o in ids if o != nid and corpus.by_id[o]["topic"] != n["topic"]
                and key not in bodies[o][0] and key not in bodies[o][1] and _long_sentences(corpus.index(o))]
        if not pool:
            continue
        o = rng.choice(pool)
        oi = rng.choice(_long_sentences(corpus.index(o)))
        label = corpus.concept[nid][key]["label"]
        unrelated.append(_trap("unrelated", label, key, _side(n, idx, si), _side(corpus.by_id[o], corpus.index(o), oi)))
    if len(unrelated) < TRAP_EACH:
        warnings.append(f"무관한 짝을 {TRAP_EACH}개 만들지 못했다 ({len(unrelated)}개)")

    # 2. 흔한 낱말: 고정 목록의 낱말마다, 과목이 다르고 그 낱말이 문장에 실제로 나오는 두 노트에서 그 문장을 하나씩
    rng = random.Random(f"{TRAP_SEED}|{split}|generic")
    generic = []
    for word in GENERIC_WORDS[:TRAP_EACH]:
        hits = {}
        for nid in ids:
            idx = corpus.index(nid)
            found = [i for i, (s, e, _) in enumerate(idx.sentences) if word in idx.body[s:e]]
            if found:
                hits[nid] = found
        holders = sorted(hits)
        if len(holders) < 2:
            warnings.append(f"흔한 낱말 {word!r} 를 문장에 가진 노트가 둘 미만이라 함정을 못 만든다")
            continue
        a = rng.choice(holders)
        others = [o for o in holders if corpus.by_id[o]["topic"] != corpus.by_id[a]["topic"]]
        if not others:
            warnings.append(f"흔한 낱말 {word!r} 를 가진 다른 과목의 노트가 없어 함정을 못 만든다")
            continue
        b = rng.choice(others)
        generic.append(_trap("generic", word, word, _side(corpus.by_id[a], corpus.index(a), rng.choice(hits[a])),
                             _side(corpus.by_id[b], corpus.index(b), rng.choice(hits[b]))))
    if len(generic) < TRAP_EACH:
        warnings.append(f"흔한 낱말 함정을 {TRAP_EACH}개 만들지 못했다 ({len(generic)}개)")
    return sorted(unrelated + generic, key=lambda t: t["id"])


def load_or_build_traps(out: Path, split: str, notes_in_split: list[dict], warnings: list[str]) -> list[dict]:
    path = out / f"traps-{split}.json"
    if path.exists():
        data = P.read_json(path)
        if data.get("split") != split:
            raise SystemExit(f"{path} 의 분할이 {split} 가 아니다")
        return data["traps"]
    traps = build_traps(notes_in_split, split, warnings)
    P.write_json(path, {"split": split, "seed": TRAP_SEED, "traps": traps})
    return traps


def trap_items(traps: list[dict]) -> list[dict]:
    return [{"id": t["id"], "text": t["text"], "trap": True, "kind": t["kind"], "features": {}} for t in traps]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=("tune", "confirm"), required=True)
    ap.add_argument("--sample", type=int, default=150)
    args = ap.parse_args(argv)
    run_dir = args.out / "rounds" / args.run
    marks = P.read_json(run_dir / "marks.json")
    if marks["split"] != args.split:
        raise SystemExit(f"회차 {args.run} 의 표시는 {marks['split']} 분할의 것이다 (--split {args.split})")
    notes = P.load_notes(args.out)
    by_id = {n["id"]: n for n in notes}
    in_split = [by_id[i] for i in P.load_split(args.out)[args.split] if i in by_id]
    warnings: list[str] = []
    traps = load_or_build_traps(args.out, args.split, in_split, warnings)
    items = mark_items(marks["marks"], by_id, args.sample) + trap_items(traps)
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise SystemExit("문항 id 가 겹친다")
    items.sort(key=lambda i: i["id"])
    P.write_json(run_dir / "items.json", items)
    for w in warnings:
        print("경고:", w, file=sys.stderr)
    n_marks = sum(len(v) for v in marks["marks"].values())
    n_trap = sum(1 for i in items if i["trap"])
    print(f"문항 {len(items)}개: 표시 {len(items) - n_trap}개 (회차의 표시 {n_marks}개 중), 함정 {n_trap}개")
    print(f"저장: {run_dir / 'items.json'}")


if __name__ == "__main__":
    sys.exit(main())
