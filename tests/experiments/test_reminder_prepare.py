"""노트 준비(prepare.py): 과목 표, 학기 순서, 파일 찾기, 분할, 50,000자 제한, 운영과 같은 추출기로 만든 기록의 모양.
지어낸 노트 폴더(fixtures/reminder/notes)만 쓴다. 추출기는 실제 Kiwi 를 한 번 올린다."""

import json
import unicodedata
from pathlib import Path

import pytest

from experiments.reminder import prepare as P

FIX = Path(__file__).parent / "fixtures" / "reminder"
NOTES = FIX / "notes"


@pytest.mark.parametrize("term,want", [("2학년 1학기", 1), ("2학년 2학기", 2), ("3학년 1학기", 3), ("3학년 2학기", 4), ("-", None), ("개인 학습", None), ("", None)])
def test_parse_when(term, want):
    assert P.parse_when(term) == want


def test_parse_subjects_reads_only_the_subject_table():
    subjects = P.parse_subjects((NOTES / "README.md").read_text(encoding="utf-8"))
    assert subjects == [{"folder": "ds", "name": "자료구조", "when": 1}, {"folder": "db", "name": "데이터베이스", "when": 2},
                        {"folder": "os", "name": "운영체제", "when": 3}, {"folder": "wargame", "name": "워게임 (연습)", "when": None}]


def test_key_and_lengths():
    assert P.concept_key("  Hash   TABLE ") == "hash table"
    assert P.concept_key(unicodedata.normalize("NFD", "스택")) == "스택"
    assert P.utf16_len("a😀") == 3


def test_find_notes_skips_readme_and_assets_but_keeps_subfolders():
    names = [p.relative_to(NOTES).as_posix() for p in P.find_notes(NOTES, "db")]
    assert names == ["db/01 트랜잭션.md", "db/02 인덱스.md", "db/exercises/03 트랜잭션 연습.md"]


def test_read_notes_fields_and_size_limit(tmp_path):
    (tmp_path / "README.md").write_text("| 과목 | 폴더 | 수강 | 노트 |\n|---|---|---|---|\n| [가](a/README.md) | `a/` | 3학년 1학기 | 2 |\n", encoding="utf-8")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "README.md").write_text("목차", encoding="utf-8")
    (tmp_path / "a" / "작은 노트.md").write_text(unicodedata.normalize("NFD", "한글 본문"), encoding="utf-8")
    (tmp_path / "a" / "큰 노트.md").write_text("가" * P.MAX_BODY + "나", encoding="utf-8")
    (tmp_path / "a" / "경계.md").write_text("😀" * (P.MAX_BODY // 2), encoding="utf-8")          # UTF-16 으로 정확히 50,000 단위는 넣는다
    (tmp_path / "a" / "경계 넘음.md").write_text("😀" * (P.MAX_BODY // 2) + "x", encoding="utf-8")
    notes, excluded = P.read_notes(tmp_path)
    assert excluded == 2
    assert [n["id"] for n in notes] == ["a/경계.md", "a/작은 노트.md"]
    small = notes[1]
    assert small["body"] == "한글 본문" and unicodedata.is_normalized("NFC", small["body"])
    assert (small["topic"], small["topicName"], small["when"], small["title"]) == ("a", "가", 3, "작은 노트")


def test_split_is_stratified_fixed_and_disjoint():
    notes = [{"id": f"{t}/{i}.md", "topic": t} for t, n in (("a", 7), ("b", 4), ("c", 1)) for i in range(n)]
    sp = P.make_split(notes)
    assert sp == P.make_split(list(reversed(notes)))
    assert not set(sp["tune"]) & set(sp["confirm"]) and len(sp["tune"]) + len(sp["confirm"]) == 12
    for t, n in (("a", 7), ("b", 4), ("c", 1)):
        tune = sum(i.startswith(t + "/") for i in sp["tune"])
        confirm = sum(i.startswith(t + "/") for i in sp["confirm"])
        assert (tune, confirm) == ((n + 1) // 2, n // 2)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    out = tmp_path_factory.mktemp("reminder-out")
    P.main(["--notes", str(NOTES), "--out", str(out)])
    return out


def test_prepare_writes_be_shaped_records(prepared, capsys):
    notes = P.load_notes(prepared)
    assert [n["id"] for n in notes] == sorted(n["id"] for n in notes) and len(notes) == 10
    by_id = {n["id"]: n for n in notes}
    n = by_id["ds/01 스택.md"]
    assert set(n) == {"id", "topic", "topicName", "when", "title", "body", "concepts"}
    assert (n["topic"], n["topicName"], n["when"], n["title"]) == ("ds", "자료구조", 1, "01 스택")
    assert by_id["wargame/Level 01.md"]["when"] is None and by_id["db/exercises/03 트랜잭션 연습.md"]["topic"] == "db"
    assert all("README" not in i and "assets" not in i for i in by_id)
    for note in notes:
        raw16 = note["body"].encode("utf-16-le")
        assert unicodedata.is_normalized("NFC", note["body"])
        assert 1 <= len(note["concepts"]) <= 200
        keys = [c["key"] for c in note["concepts"]]
        assert len(keys) == len(set(keys))
        for c in note["concepts"]:
            assert c["key"] == P.concept_key(c["label"]) and 1 <= len(c["mentions"]) <= 20 and "confidence" not in c
            for m in c["mentions"]:
                assert raw16[2 * m["start"]:2 * m["end"]].decode("utf-16-le") == m["surface"]
    emoji = by_id["db/02 인덱스.md"]
    assert any(m["start"] != emoji["body"].index(m["surface"]) for c in emoji["concepts"] for m in c["mentions"][:1] if c["key"] == "해시 테이블")
    meta = json.loads((prepared / "prepare.json").read_text(encoding="utf-8"))
    assert meta["notes"] == 10 and meta["topics"] == 4 and meta["excluded_too_long"] == 0 and meta["profile"] == "extract-det-3"


def test_prepare_prints_only_numbers_and_keeps_existing_split(prepared, capsys):
    split = json.loads((prepared / "split.json").read_text(encoding="utf-8"))
    assert len(split["tune"]) + len(split["confirm"]) == 10
    sentinel = {**split, "tune": split["tune"][:1], "confirm": split["confirm"] + split["tune"][1:]}
    P.write_json(prepared / "split.json", sentinel)
    capsys.readouterr()
    P.main(["--notes", str(NOTES), "--out", str(prepared)])
    text = capsys.readouterr().out
    assert json.loads((prepared / "split.json").read_text(encoding="utf-8")) == sentinel       # 있으면 다시 만들지 않는다
    assert "노트 10개" in text and "과목 4개" in text and "중앙값" in text
    assert "스택은" not in text and "트랜잭션" not in text                                         # 본문은 출력하지 않는다
    P.main(["--notes", str(NOTES), "--out", str(prepared), "--resplit"])
    assert json.loads((prepared / "split.json").read_text(encoding="utf-8")) == split
