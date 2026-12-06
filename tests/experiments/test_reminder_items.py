"""판정 문항(items.py): 고정 id, 문항 글 모양, 표본 고르기, 함정 설계(무관한 짝 25 + 흔한 낱말 25), 고정과 재사용. 지어낸 노트만 쓴다."""

import json
import random
import re

import pytest

from experiments.reminder import criteria as C
from experiments.reminder import items as I
from experiments.reminder import prepare as P
from reminder_util import config, note

TOPICS = ["a", "b", "c", "d"]


def world(n=40, prefix=""):
    """과목 4개에 노트 n개. 노트마다 고유 낱말(키워드)이 있고, 흔한 낱말이 들어간 문장이 여럿 있다."""
    notes = []
    for i in range(n):
        topic = TOPICS[i % 4]
        word = f"{prefix}키워드{i:02d}"
        body = (f"# {word} 노트\n{word}는 이 노트에서 다루는 개념이다. 이 문장은 길이가 사십 자를 넘기려고 일부러 길게 쓴 설명 문장이다 {word}.\n"
                + " ".join(f"{g}에 대한 문장 {i}." for g in I.GENERIC_WORDS[i % 5::5]) + "\n"
                + "다음 줄은 짧다.\n")
        notes.append(note(f"{topic}/{prefix}{i:02d}.md", topic, i % 3, f"{i:02d} {word}", body, [word], topic_name=f"과목{topic}"))
    return notes


def test_item_id_is_stable_16_hex_and_depends_on_all_four_parts():
    a = I.item_id("n1", "스택", "o1", 10)
    assert a == I.item_id("n1", "스택", "o1", 10) and re.fullmatch(r"[0-9a-f]{16}", a)
    assert len({a, I.item_id("n2", "스택", "o1", 10), I.item_id("n1", "큐", "o1", 10), I.item_id("n1", "스택", "o2", 10), I.item_id("n1", "스택", "o1", 11)}) == 5


def test_text_format_and_clipping():
    text = I.render("스택", "운영체제", "03 스택", "줄1\n줄2", "자료구조", "01 스택", "x" * 700)
    assert text == f"- 키워드: 스택\n- 지금 노트: 운영체제 / 03 스택\n  문장: 줄1 줄2\n- 예전 노트: 자료구조 / 01 스택\n  문장: {'x' * 600}"
    assert I.clip("a\r\nb\nc\rd") == "a b c d"
    assert len(I.clip("가" * 601)) == 600


def marks_for(notes):
    corpus = C.Corpus(notes)
    cfg = C.resolve_config(config(common={"min_hub": 30}))
    return {n["id"]: m for n in notes if (m := C.marks(n, corpus, cfg))}


def shared_world():
    old = note("o/01.md", "o", 1, "스택", "스택은 뜻이다.\n", ["스택"], topic_name="자료구조")
    new1 = note("n/01.md", "n", 5, "가", "스택을 쓴다.\n", ["스택"], topic_name="운영체제")
    new2 = note("m/01.md", "m", 5, "나", "여기도 스택이 있다.\n", ["스택"], topic_name="운영체제")
    return [old, new1, new2]


def test_mark_items_sample_is_first_by_id_and_stable():
    notes = shared_world()
    by_id = {n["id"]: n for n in notes}
    marks = marks_for(notes)
    items = I.mark_items(marks, by_id, 150)
    assert len(items) == 2 and [i["id"] for i in items] == sorted(i["id"] for i in items)
    assert all(not i["trap"] and i["kind"] is None for i in items)
    f = items[0]["features"]
    assert {"by", "df", "topics", "tokens", "script", "definition", "key_chars", "mentions", "sentence_chars", "timing", "score"} <= set(f)
    assert I.mark_items(marks, by_id, 1) == items[:1]
    # 회차가 바뀌어도(표시가 늘어도) 같은 표시는 같은 id 와 글이다
    extra = note("x/01.md", "x", 5, "다", "또 스택.\n", ["스택"], topic_name="보안")
    bigger = I.mark_items(marks_for(notes + [extra]), {**by_id, "x/01.md": extra}, 150)
    assert {i["id"]: i["text"] for i in items}.items() <= {i["id"]: i["text"] for i in bigger}.items() and len(bigger) == 3
    sample = I.mark_items(marks_for(notes + [extra]), {**by_id, "x/01.md": extra}, 2)
    assert [i["id"] for i in sample] == sorted(i["id"] for i in bigger)[:2]
    assert items[0]["text"].startswith("- 키워드: 스택\n- 지금 노트: 운영체제 / ")


def test_trap_design():
    notes = world()
    by_id = {n["id"]: n for n in notes}
    warnings = []
    traps = I.build_traps(notes, "tune", warnings)
    assert warnings == [] and len(traps) == 50
    assert [t["id"] for t in traps] == sorted(t["id"] for t in traps) and len({t["id"] for t in traps}) == 50
    assert all(re.fullmatch(r"[0-9a-f]{16}", t["id"]) for t in traps)
    kinds = [t["kind"] for t in traps]
    assert kinds.count("unrelated") == 25 and kinds.count("generic") == 25
    for t in traps:
        cur, old = by_id[t["current"]["noteId"]], by_id[t["source"]["noteId"]]
        assert cur["topic"] != old["topic"]
        assert t["current"]["sentence"] in cur["body"] and t["source"]["sentence"] in old["body"]
        assert t["text"] == I.render(t["label"], cur["topicName"], cur["title"], t["current"]["sentence"], old["topicName"], old["title"], t["source"]["sentence"])
        assert t["id"] == I.item_id(cur["id"], t["label"].lower() if t["kind"] == "unrelated" else t["label"], old["id"], t["source"]["start"])
    for t in (t for t in traps if t["kind"] == "unrelated"):
        key, old = t["label"].lower(), by_id[t["source"]["noteId"]]
        assert key in t["current"]["sentence"].lower()                                           # 지금 노트의 문장에 키워드가 나온다
        assert key not in C.norm(old["body"]) and key not in C.norm(old["title"])               # 예전 노트에는 어디에도 없다
        assert len(t["source"]["sentence"]) >= 40
    words = [t["label"] for t in traps if t["kind"] == "generic"]
    assert sorted(words) == sorted(I.GENERIC_WORDS) and len(I.GENERIC_WORDS) == 25               # 고정 목록의 낱말을 하나씩
    for t in (t for t in traps if t["kind"] == "generic"):
        assert t["label"] in t["current"]["sentence"] and t["label"] in t["source"]["sentence"]


def test_traps_are_deterministic_and_depend_on_split_and_notes():
    notes = world()
    a = I.build_traps(notes, "tune")
    assert a == I.build_traps(list(reversed(notes)), "tune")
    assert a != I.build_traps(notes, "confirm")
    other = world(prefix="다른")
    ids = {t["current"]["noteId"] for t in a} | {t["source"]["noteId"] for t in a}
    ids2 = {t["current"]["noteId"] for t in I.build_traps(other, "confirm")} | {t["source"]["noteId"] for t in I.build_traps(other, "confirm")}
    assert not ids & ids2                                                                          # 분할마다 다른 노트에서 나온다


def test_trap_pool_too_small_warns_instead_of_failing():
    notes = world(6)
    warnings = []
    traps = I.build_traps(notes[:2], "tune", warnings)
    assert len(traps) < 50 and warnings


def test_load_or_build_traps_fixes_the_file(tmp_path):
    notes = world()
    first = I.load_or_build_traps(tmp_path, "tune", notes, [])
    assert (tmp_path / "traps-tune.json").exists() and len(first) == 50
    again = I.load_or_build_traps(tmp_path, "tune", world(prefix="바뀜"), [])
    assert again == first                                                                          # 이후 회차는 그 파일을 다시 쓴다
    P.write_json(tmp_path / "traps-confirm.json", {"split": "tune", "traps": []})
    with pytest.raises(SystemExit):
        I.load_or_build_traps(tmp_path, "confirm", notes, [])


def test_trap_items_hide_their_origin_in_the_id():
    notes = world()
    traps = I.build_traps(notes, "tune")
    items = I.trap_items(traps)
    assert all(i["trap"] and i["kind"] in ("unrelated", "generic") and i["features"] == {} for i in items)
    assert {len(i["id"]) for i in items} == {16}
    assert set(items[0]) == {"id", "text", "trap", "kind", "features"}


def test_main_end_to_end(tmp_path, capsys):
    notes = world(60)
    P.write_notes(tmp_path, notes)
    split = P.make_split(notes)
    P.write_json(tmp_path / "split.json", split)
    # 표시는 직접 적어 넣는다 (이 시험은 items.py 의 파일 흐름만 본다)
    by = {n["id"]: n for n in P.load_notes(tmp_path)}
    marks = {"run": "mini", "split": "tune", "config": C.resolve_config(config(name="mini")), "stats": {}, "marks": {}}
    old, cur = by["a/00.md"], by["b/01.md"]
    marks["marks"][cur["id"]] = [{"key": "k", "label": "K", "current": {"start": 0, "end": 1, "surface": "K", "sentence": {"start": 0, "end": 3, "text": "현재 문장"}},
                                  "source": {"noteId": old["id"], "topic": "a", "topicName": "과목a", "title": old["title"], "timing": "earlier",
                                             "sentence": {"start": 4, "end": 9, "text": "예전\n문장"}, "mentions": 3},
                                  "score": 1.0, "features": {"by": ["title"], "df": 2, "topics": 2, "tokens": 1, "script": "ascii", "definition": False}}]
    P.write_json(tmp_path / "rounds" / "mini" / "marks.json", marks)
    I.main(["--out", str(tmp_path), "--run", "mini", "--split", "tune", "--sample", "10"])
    items = json.loads((tmp_path / "rounds" / "mini" / "items.json").read_text(encoding="utf-8"))
    assert len(items) == 51 and [i["id"] for i in items] == sorted(i["id"] for i in items)
    assert sum(i["trap"] for i in items) == 50
    mark = next(i for i in items if not i["trap"])
    assert mark["text"] == (f"- 키워드: K\n- 지금 노트: {cur['topicName']} / {cur['title']}\n  문장: 현재 문장\n"
                            f"- 예전 노트: 과목a / {old['title']}\n  문장: 예전 문장")
    assert "문항 51개: 표시 1개" in capsys.readouterr().out
    traps_file = json.loads((tmp_path / "traps-tune.json").read_text(encoding="utf-8"))
    assert {t["id"] for t in traps_file["traps"]} == {i["id"] for i in items if i["trap"]}
    in_tune = set(split["tune"])
    assert all(t["current"]["noteId"] in in_tune and t["source"]["noteId"] in in_tune for t in traps_file["traps"])
    before = (tmp_path / "traps-tune.json").read_text(encoding="utf-8")
    I.main(["--out", str(tmp_path), "--run", "mini", "--split", "tune"])
    assert (tmp_path / "traps-tune.json").read_text(encoding="utf-8") == before
    with pytest.raises(SystemExit):
        I.main(["--out", str(tmp_path), "--run", "mini", "--split", "confirm"])                    # 표시의 분할과 다르다
