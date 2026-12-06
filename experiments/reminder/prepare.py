"""노트 폴더를 운영과 같은 결정적 추출기(extract-det-3)로 분석해 "BE 가 보는 모양"의 기록(notes.jsonl)을 만든다.

  python -m experiments.reminder.prepare --notes <노트 폴더> --out OUT [--resplit]

과목 폴더 하나가 최상위 주제 하나다. 하위 폴더의 .md 도 그 과목의 노트이고, README.md 와 assets/ 는 뺀다.
루트 README.md 의 과목 표(| [이름](링크) | `폴더/` | 수강 | 노트 |)에서 폴더, 과목 이름, 수강 학기를 읽는다.
when: 학년·학기 순서의 정수 ("2학년 1학기"=1, "2학년 2학기"=2, "3학년 1학기"=3 ...), 학기가 없으면 None.

OUT/notes.jsonl   노트마다 한 줄: {"id", "topic", "topicName", "when", "title", "body", "concepts": [{"label", "key", "mentions": [{"start", "end", "surface"}]}]}
                  start·end 는 UTF-16 코드 단위, key 는 label 을 NFC·양끝 공백 제거·연속 공백 한 칸·소문자로 바꾼 것이다.
OUT/split.json    조정용(tune)·확인용(confirm) 분할. 과목별로 반반, 고정 씨앗. 있으면 다시 만들지 않는다 (--resplit 이면 덮어쓴다).
OUT/prepare.json  요약 수치와 추출기 버전 (본문 없음)

IDF 는 노트 폴더 전체로 새로 만든다 (운영 IDF 파일은 로컬에 없다). 본문이 50,000자(UTF-16)를 넘는 노트는 BE 제한 때문에 뺀다.
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import unicodedata
from pathlib import Path

PROFILE = "extract-det-3"
MAX_BODY = 50_000
SEED = "reminder-split-1"
_ROW = re.compile(r"^\|\s*\[(?P<name>[^\]]+)\]\([^)]*\)\s*\|\s*`(?P<folder>[^`]+)`\s*\|\s*(?P<term>[^|]*?)\s*\|")
_TERM = re.compile(r"(\d+)\s*학년\s*(\d+)\s*학기")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def concept_key(label: str) -> str:
    """label -> key. NFC, 연속 공백 한 칸, 양끝 공백 제거, 소문자."""
    return re.sub(r"\s+", " ", nfc(label)).strip().lower()


def utf16_len(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2


def parse_when(term: str):
    """"2학년 1학기" -> 1, "3학년 1학기" -> 3, 학기가 없으면("-", "개인 학습") None."""
    m = _TERM.search(term)
    return None if not m else (int(m.group(1)) - 2) * 2 + int(m.group(2))


def parse_subjects(readme: str) -> list[dict]:
    """루트 README 의 과목 표 -> [{"folder", "name", "when"}] (표의 순서)."""
    out = []
    for line in readme.splitlines():
        m = _ROW.match(line.strip())
        if m:
            out.append({"folder": m.group("folder").strip().strip("/"), "name": m.group("name").strip(), "when": parse_when(m.group("term"))})
    return out


def find_notes(root: Path, folder: str) -> list[Path]:
    base = root / folder
    return sorted(p for p in base.rglob("*.md")
                  if p.name != "README.md" and "assets" not in p.relative_to(base).parts and p.is_file())


def read_notes(root: Path) -> tuple[list[dict], int]:
    """노트 폴더 -> (본문까지 읽은 노트 목록(개념 없음), 50,000자를 넘어 뺀 수). id 순."""
    subjects = parse_subjects((root / "README.md").read_text(encoding="utf-8"))
    if not subjects:
        raise SystemExit("루트 README.md 에서 과목 표를 읽지 못했다")
    notes, excluded = [], 0
    for s in subjects:
        for p in find_notes(root, s["folder"]):
            body = nfc(p.read_text(encoding="utf-8"))
            if utf16_len(body) > MAX_BODY:
                excluded += 1
                continue
            rel = nfc(p.relative_to(root).as_posix())
            notes.append({"id": rel, "topic": s["folder"], "topicName": s["name"], "when": s["when"],
                          "title": nfc(p.stem), "body": body})
    return sorted(notes, key=lambda n: n["id"]), excluded


def to_record_concepts(selected_concepts) -> list[dict]:
    """to_concepts 의 결과(ExtractedConcept 들) -> 기록용 개념 목록. 점수(confidence)는 BE 에 저장되지 않으므로 버린다.
    label 을 정규화한 key 가 같은 개념이 둘이면 언급을 합친다(위치 순, 최대 20개)."""
    by_key: dict[str, dict] = {}
    for c in selected_concepts:
        ms = [{"start": m.startOffset, "end": m.endOffset, "surface": m.quote} for m in c.mentions]
        key = concept_key(c.label)
        if key in by_key:
            by_key[key]["mentions"] = sorted(by_key[key]["mentions"] + ms, key=lambda m: (m["start"], m["end"]))[:20]
        else:
            by_key[key] = {"label": c.label, "key": key, "mentions": ms}
    return list(by_key.values())


def extract_all(notes: list[dict]) -> tuple[list[dict], dict]:
    """노트 목록 전체로 IDF 를 만들고 운영과 같은 방식(extract-det-3)으로 개념을 뽑는다. Kiwi 는 한 번만 올린다."""
    from app.api.v1.extract import select_concepts, to_concepts
    from app.core.config import EXTRACT_PROFILES
    from app.services.concepts import ConceptExtractor, build_idf
    profile = EXTRACT_PROFILES[PROFILE]
    extractor = ConceptExtractor(profile.concepts)
    extractor.idf = build_idf(extractor, {n["id"]: n["body"] for n in notes})
    out = []
    for n in notes:
        mentions = extractor.extract(n["id"], n["body"], 1)
        concepts, _ = to_concepts(select_concepts(mentions, profile), n["body"])
        out.append({**n, "concepts": to_record_concepts(concepts)})
    return out, {"profile": PROFILE, "method_version": extractor.method_version}


def make_split(notes: list[dict]) -> dict:
    """과목별로 노트를 (씨앗, id) 해시 순으로 세워 번갈아 조정용·확인용에 넣는다. 홀수 개면 조정용이 하나 더 많다."""
    by_topic: dict[str, list[str]] = {}
    for n in notes:
        by_topic.setdefault(n["topic"], []).append(n["id"])
    tune, confirm = [], []
    for ids in by_topic.values():
        ordered = sorted(ids, key=lambda i: hashlib.sha256(f"{SEED}|{i}".encode("utf-8")).hexdigest())
        tune += ordered[0::2]
        confirm += ordered[1::2]
    return {"seed": SEED, "tune": sorted(tune), "confirm": sorted(confirm)}


# ---------------------------------------------------------------- 파일 읽고 쓰기 (다른 단계도 쓴다)

def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_notes(out: Path, notes: list[dict]):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ".notes.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for n in notes:
            f.write(json.dumps({k: n[k] for k in ("id", "topic", "topicName", "when", "title", "body", "concepts")}, ensure_ascii=False) + "\n")
    os.replace(tmp, out / "notes.jsonl")


def load_notes(out: Path) -> list[dict]:
    path = out / "notes.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} 가 없다. 먼저 python -m experiments.reminder.prepare 를 돌린다")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_split(out: Path) -> dict:
    path = out / "split.json"
    if not path.exists():
        raise SystemExit(f"{path} 가 없다. 먼저 python -m experiments.reminder.prepare 를 돌린다")
    return read_json(path)


# ---------------------------------------------------------------- 실행

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notes", type=Path, required=True, help="노트 폴더 (과목 폴더들과 README.md)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resplit", action="store_true", help="split.json 이 있어도 다시 만든다")
    args = ap.parse_args(argv)
    notes, excluded = read_notes(args.notes)
    notes, meta = extract_all(notes)
    write_notes(args.out, notes)
    split_path = args.out / "split.json"
    if split_path.exists() and not args.resplit:
        split = read_json(split_path)
        ids = {n["id"] for n in notes}
        stale = len((set(split["tune"]) | set(split["confirm"])) - ids)
        if stale:
            print(f"경고: split.json 에 지금 노트에 없는 id 가 {stale}개 있다 (그대로 둔다. --resplit 으로 다시 만든다)", file=sys.stderr)
        print(f"split.json 이 있어 그대로 둔다: 조정용 {len(split['tune'])}개, 확인용 {len(split['confirm'])}개")
    else:
        split = make_split(notes)
        write_json(split_path, split)
        print(f"split.json 을 만들었다: 조정용 {len(split['tune'])}개, 확인용 {len(split['confirm'])}개")
    counts = [len(n["concepts"]) for n in notes]
    summary = {"notes": len(notes), "topics": len({n["topic"] for n in notes}), "excluded_too_long": excluded,
               "concepts_per_note_median": statistics.median(counts) if counts else 0, **meta}
    write_json(args.out / "prepare.json", summary)
    print(f"노트 {summary['notes']}개, 과목 {summary['topics']}개, 50,000자 초과로 뺀 노트 {excluded}개, "
          f"노트당 개념 수 중앙값 {summary['concepts_per_note_median']}")


if __name__ == "__main__":
    sys.exit(main())
