"""BE 대조용 고정 입력: 운영 설정 그대로에서 각 경우가 실제로 걸리는지, expected.json 이 현재 코드의 결과와 같은지 본다. 추출기는 돌리지 않는다.

각 경우는 criteria.marks 의 trace 로 이유를 세고, 그 이유의 문턱 하나만 풀었을 때 그 (노트, 키워드)가 새로 나오는지로 확인한다.
"""

import copy
import json
import math
import re
import shutil
from pathlib import Path

import pytest

from experiments.reminder import criteria as C
from experiments.reminder import parity as PAR

D = PAR.DIR
PRODUCTION = Path(__file__).parents[2] / "experiments" / "reminder" / "configs" / "production.json"
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def load(name):
    return json.loads((D / name).read_text(encoding="utf-8"))


NOTES, CONFIG, EXPECTED = load("notes.json"), load("config.json"), load("expected.json")
BY = {n["id"]: n for n in NOTES}
CORPUS = C.Corpus(NOTES)
WINDOW = CONFIG["timing"]["window"]


def u16_slice(text, start, end):
    return text.encode("utf-16-le")[2 * start:2 * end].decode("utf-16-le")


def run(over=None, **kw):
    """설정의 절을 덮어쓴 설정으로 모든 노트의 표시와 trace. 반환: ({노트 id: 표시들}, trace)"""
    cfg = copy.deepcopy(CONFIG)
    for sec, v in (over or {}).items():
        if isinstance(v, dict):
            cfg[sec].update(v)
        else:
            cfg[sec] = v
    trace, out = [], {}
    for n in NOTES:
        out[n["id"]] = C.marks(n, CORPUS, cfg, trace=trace, **kw)
    return out, trace


def pairs(over=None):
    """표시 상한 없이 나오는 (노트 id, key) 전부."""
    got, _ = run({"max_marks": 999, **(over or {})})
    return {(nid, m["key"]) for nid, ms in got.items() for m in ms}


BASE, TRACE = run()
BASE_PAIRS = pairs()
ALL = [(nid, m) for nid, ms in BASE.items() for m in ms]


def events(reason, **kw):
    return [e for e in TRACE if e["reason"] == reason and all(e.get(k) == v for k, v in kw.items())]


def freed_by(reason, over, **kw):
    """reason 으로 빠진 (노트, 키워드) 가운데 over 로 문턱 하나만 풀면 새로 나오는 것."""
    excluded = {(e["noteId"], e["key"]) for e in events(reason, **kw)}
    return (pairs(over) - BASE_PAIRS) & excluded


# ---------------------------------------------------------------- 입력의 모양

def test_config_is_production():
    assert CONFIG == json.loads(PRODUCTION.read_text(encoding="utf-8"))
    assert CONFIG["timing"]["window"] == 600 and CONFIG["common"]["min_hub"] == 5 and CONFIG["common"]["max_topics"] == 4


def test_notes_are_in_the_servers_shape():
    assert 30 <= len(NOTES) <= 45
    assert len({n["id"] for n in NOTES}) == len(NOTES)
    topics = {n["topic"] for n in NOTES}
    assert None in topics and len(topics) == 7 and all(t is None or UUID.match(t) for t in topics)
    names = {}
    for n in NOTES:
        assert list(n) == ["id", "topic", "topicName", "when", "title", "body", "concepts"]
        assert UUID.match(n["id"]) and isinstance(n["when"], int) and n["when"] > 10**9       # 초 단위 작성 시각
        assert (n["topic"] is None) == (n["topicName"] is None)
        names.setdefault(n["topic"], n["topicName"])
        assert names[n["topic"]] == n["topicName"]
        keys = [c["key"] for c in n["concepts"]]
        assert len(keys) == len(set(keys))
        for c in n["concepts"]:
            assert c["key"] == C.norm(c["label"]) and 1 <= len(c["mentions"]) <= 20
            starts = [m["start"] for m in c["mentions"]]
            assert starts == sorted(starts)
            for m in c["mentions"]:
                assert u16_slice(n["body"], m["start"], m["end"]) == m["surface"]               # 위치와 surface 가 본문과 맞는다
                assert C.norm(m["surface"]) == c["key"]


def test_trace_does_not_change_the_marks():
    assert BASE == {n["id"]: C.marks(n, CORPUS, CONFIG) for n in NOTES}


def test_expected_matches_current_code():
    assert PAR.compute() == EXPECTED
    assert PAR.main([]) == 0


def test_write_and_add_regenerate_expected(tmp_path, capsys):
    for name in ("notes.json", "config.json", "expected.json"):
        shutil.copy(D / name, tmp_path / name)
    assert PAR.main(["--dir", str(tmp_path), "--write"]) == 0
    assert (tmp_path / "expected.json").read_text(encoding="utf-8") == (D / "expected.json").read_text(encoding="utf-8")
    note = next(n for n in NOTES if C.marks(n, CORPUS, CONFIG))
    key = C.marks(note, CORPUS, CONFIG)[0]["key"]
    assert PAR.main(["--dir", str(tmp_path), "--write", "--add", note["id"], key, "없는 키워드"]) == 0
    added = json.loads((tmp_path / "expected.json").read_text(encoding="utf-8"))["cases"]
    assert len(added) == len(EXPECTED["cases"]) + 1 and PAR.main(["--dir", str(tmp_path)]) == 0
    (tmp_path / "expected.json").write_text('{"cases": []}', encoding="utf-8")
    assert PAR.main(["--dir", str(tmp_path)]) == 1
    assert "다르다" in capsys.readouterr().out


def test_expected_cases_and_marks_shape():
    cases = EXPECTED["cases"]
    empty = [c for c in cases if not c["dismissed"]]
    assert [c["noteId"] for c in empty] == [n["id"] for n in NOTES]                              # 모든 노트에 그만 보기 없는 경우가 하나씩
    assert 3 <= len(cases) - len(empty) <= 10
    for c in cases:
        assert set(c) == {"noteId", "dismissed", "marks"} and len(c["marks"]) <= CONFIG["max_marks"]
        assert not {m["key"] for m in c["marks"]} & set(c["dismissed"])
        for m in c["marks"]:
            assert list(m) == ["key", "label", "timing", "current", "source"]
            assert list(m["current"]) == ["start", "end", "surface"] and list(m["source"]) == ["noteId", "sentence"]
            assert list(m["source"]["sentence"]) == ["start", "end", "text"] and m["timing"] in ("earlier", "unknown")


def test_marks_agree_with_the_notes():
    for c in EXPECTED["cases"]:
        note = BY[c["noteId"]]
        for m in c["marks"]:
            src = BY[m["source"]["noteId"]]
            assert u16_slice(note["body"], m["current"]["start"], m["current"]["end"]) == m["current"]["surface"]
            s = m["source"]["sentence"]
            assert u16_slice(src["body"], s["start"], s["end"]) == s["text"]
            assert src["topic"] != note["topic"]
            diff = note["when"] - src["when"]
            assert m["timing"] == ("earlier" if diff > WINDOW else "unknown") and diff >= -WINDOW


# ---------------------------------------------------------------- 시점

def test_earlier_and_unknown_marks_and_the_window_boundary():
    assert {m["source"]["timing"] for _, m in ALL} == {"earlier", "unknown"}
    by_diff = {BY[nid]["when"] - BY[m["source"]["noteId"]]["when"]: m["source"]["timing"] for nid, m in ALL}
    assert by_diff[601] == "earlier" and by_diff[600] == "unknown"                              # 예전 노트가 600초 먼저면 unknown, 601초면 earlier
    assert by_diff[300] == "unknown" and by_diff[-300] == "unknown"                              # 예전 노트가 조금 나중이어도 창 안이면 unknown


def test_older_note_written_later_is_dropped():
    late = events("later")
    assert late and all(BY[e["sourceId"]]["when"] - BY[e["noteId"]]["when"] > WINDOW for e in late)
    assert any(BY[e["sourceId"]]["when"] - BY[e["noteId"]]["when"] == WINDOW + 1 for e in late)  # 창을 1초 넘긴 경우
    assert freed_by("later", {"timing": {"window": 10**9}})


# ---------------------------------------------------------------- 흔한 키워드와 모양

def test_common_keyword_by_note_count():
    threshold = max(CONFIG["common"]["min_hub"], math.floor(len(NOTES) * CONFIG["common"]["hub_ratio"]))
    hubs = {e["key"] for e in events("common_df")}
    assert hubs and all(threshold < CORPUS.df[k] and CORPUS.topic_count[k] <= CONFIG["common"]["max_topics"] for k in hubs)
    assert freed_by("common_df", {"common": {"min_hub": 1000}})


def test_keyword_spread_over_five_or_more_topics():
    spread = {e["key"] for e in events("common_topics")}
    assert spread and all(CORPUS.topic_count[k] >= 5 and CORPUS.df[k] <= CONFIG["common"]["min_hub"] for k in spread)
    assert freed_by("common_topics", {"common": {"max_topics": None}})


def test_hangul_word_under_five_chars_is_dropped_and_five_chars_stays():
    short = {e["key"] for e in events("shape", detail="hangul_single")}
    assert short and all(" " not in k and C.script_of(k) == "hangul" and len(k) < 5 for k in short)
    assert freed_by("shape", {"shape": {"hangul_single_min_chars": 0}}, detail="hangul_single")
    assert any(" " not in m["key"] and C.script_of(m["key"]) == "hangul" and len(m["key"]) == 5 for _, m in ALL)


# ---------------------------------------------------------------- 문장 고르기

def test_each_definition_pattern_is_selected_alone():
    pats = CONFIG["sentence"]["definition_patterns"]
    assert len(pats) == 6
    chosen = {i: [] for i in range(6)}
    for _, m in ALL:
        hit = [i for i, p in enumerate(pats) if C.is_definition([p], m["key"], m["source"]["sentence"]["text"])]
        assert hit                                                                               # 고른 문장은 정의 꼴이다
        if len(hit) == 1:
            chosen[hit[0]].append(m["key"])
    assert all(chosen.values()), chosen
    texts = [m["source"]["sentence"]["text"] for _, m in ALL]
    assert any(t.startswith("|") for t in texts)                                                 # 표 줄이 한 문장
    assert any(any(line.lstrip().startswith("- ") and t in line for line in BY[m["source"]["noteId"]]["body"].splitlines())
               for (_, m), t in zip(ALL, texts))                                                 # 목록 표시를 뗀 문장


@pytest.mark.parametrize("kind, relax", [
    ("heading", {"sentence": {"skip_headings": False}}),
    ("skip_pattern:0", {"sentence": {"skip_patterns": [CONFIG["sentence"]["skip_patterns"][1]]}}),
    ("skip_pattern:1", {"sentence": {"skip_patterns": [CONFIG["sentence"]["skip_patterns"][0]]}}),
], ids=["title_line", "original_line", "question_sentence"])
def test_skipped_lines_are_passed_over(kind, relax):
    skipped = events("skipped_sentence", kind=kind)
    assert any(e["definition"] for e in skipped)                                                 # 건너뛴 문장이 정의 꼴이었다
    shown = {(nid, m["key"]): m["source"]["sentence"]["start"] for nid, m in ALL}
    got, _ = run(relax)
    changed = {(nid, m["key"]) for nid, ms in got.items() for m in ms if shown.get((nid, m["key"])) not in (None, m["source"]["sentence"]["start"])}
    assert changed & {(e["noteId"], e["key"]) for e in skipped if e["definition"]}               # 풀면 건너뛴 문장이 대신 보인다


def test_no_definition_sentence_drops_the_keyword():
    assert events("not_explained")
    relax = {"explained": {"definition": False, "mention_top_k": 999}, "sentence": {"mode": "first"}}
    assert freed_by("not_explained", relax)


# ---------------------------------------------------------------- 다른 뜻

def test_different_sense_by_topic_overlap():
    assert events("topic_overlap")
    assert freed_by("topic_overlap", {"sense": {"min_topic_overlap": 0.0}})
    for e in events("topic_overlap"):
        n, o = BY[e["noteId"]], BY[e["sourceId"]]
        assert CORPUS.topic_overlap(n["topic"], o["topic"], 15) < CONFIG["sense"]["min_topic_overlap"]


def test_different_sense_by_key_context():
    assert events("key_context")
    assert freed_by("key_context", {"sense": {"min_key_context": 0.0}})
    for e in events("key_context"):
        n, o = BY[e["noteId"]], BY[e["sourceId"]]
        nk = frozenset(c["key"] for c in n["concepts"] if CORPUS.df[c["key"]] <= 15)
        assert C.key_context_similarity(CORPUS, e["key"], n["topic"], nk, o["id"], 15) < CONFIG["sense"]["min_key_context"]
        overlap = CORPUS.topic_overlap(n["topic"], o["topic"], 15)
        assert overlap is None or overlap >= CONFIG["sense"]["min_topic_overlap"]               # 주제 겹침은 통과하고 키워드 주변에서 걸렸다


# ---------------------------------------------------------------- 상한, 순서, 위치

def test_more_than_five_candidates_are_cut_at_the_limit():
    capped = events("capped")
    assert capped
    wide, _ = run({"max_marks": 999})
    for nid in {e["noteId"] for e in capped}:
        kept, every = BASE[nid], wide[nid]
        assert len(kept) == CONFIG["max_marks"] < len(every)
        assert [m["key"] for m in every[:len(kept)]] == [m["key"] for m in kept]                 # 위쪽 다섯이 남는다
        assert {e["key"] for e in capped if e["noteId"] == nid} == {m["key"] for m in every[len(kept):]}


def test_source_note_choice_uses_every_tiebreaker():
    assert {e["by"] for e in events("outranked")} == {"score", "mentions", "when", "id"}


def test_first_mention_is_marked():
    many = [(nid, m) for nid, m in ALL if len(next(c for c in BY[nid]["concepts"] if c["key"] == m["key"])["mentions"]) >= 2]
    assert len(many) >= 5
    for nid, m in many:
        c = next(c for c in BY[nid]["concepts"] if c["key"] == m["key"])
        first = min(c["mentions"], key=lambda x: (x["start"], x["end"]))
        assert (m["current"]["start"], m["current"]["end"], m["current"]["surface"]) == (first["start"], first["end"], first["surface"])


def test_positions_are_utf16_code_units():
    py = lambda text, i: C.Utf16(text).to_py(i)                                                   # UTF-16 위치 -> 파이썬 글자 위치
    current = [(nid, m) for nid, m in ALL if py(BY[nid]["body"], m["current"]["start"]) != m["current"]["start"]]
    assert current                                                                                # 앞에 이모지가 있는 언급
    older = [(nid, m) for nid, m in ALL
             if py(BY[m["source"]["noteId"]]["body"], m["source"]["sentence"]["start"]) != m["source"]["sentence"]["start"]]
    assert older                                                                                  # 앞에 이모지가 있는 예전 문장
    emoji = [(nid, m) for nid, m in ALL if any(ord(ch) > 0xFFFF for ch in m["source"]["sentence"]["text"])]
    assert any(s["end"] - s["start"] != len(s["text"]) for s in (m["source"]["sentence"] for _, m in emoji))   # 문장 안의 이모지는 두 단위


def test_keys_are_matched_after_normalizing():
    mixed = [(nid, m) for nid, m in ALL if m["label"] != m["key"]]
    assert mixed                                                                                  # label 과 key 가 다른 표시 (대소문자)
    for nid, m in mixed:
        assert m["key"] == C.norm(m["label"]) and m["label"] == next(c for c in BY[nid]["concepts"] if c["key"] == m["key"])["label"]
    assert any(next(c for c in BY[m["source"]["noteId"]]["concepts"] if c["key"] == m["key"])["label"] != m["label"] for _, m in ALL)


# ---------------------------------------------------------------- 미분류와 그만 보기

def test_unclassified_notes_as_current_and_as_older():
    assert any(BY[nid]["topic"] is None for nid, _ in ALL)                                        # 지금 노트가 미분류
    assert any(BY[m["source"]["noteId"]]["topic"] is None for _, m in ALL)                        # 예전 노트가 미분류
    assert all(BY[m["source"]["noteId"]]["topic"] != BY[nid]["topic"] for nid, m in ALL)
    both = {(e["noteId"], e["key"]) for e in events("same_topic") if BY[e["noteId"]]["topic"] is None and BY[e["sourceId"]]["topic"] is None}
    alone = {(nid, k) for nid, k in both if all(BY[h]["topic"] is None for h in CORPUS.holders[k] if h != nid)}
    assert alone and not alone & BASE_PAIRS                                                       # 미분류끼리만 겹치는 키워드에는 표시가 없다


def test_dismissed_keywords_are_left_out():
    cases = [c for c in EXPECTED["cases"] if c["dismissed"]]
    base_of = lambda c: next(b for b in EXPECTED["cases"] if b["noteId"] == c["noteId"] and not b["dismissed"])
    for c in cases:
        kept = [m for m in base_of(c)["marks"] if m["key"] not in c["dismissed"]]
        assert c["marks"][:len(kept)] == kept                                                     # 남은 표시의 순서는 그대로, 상한에 잘렸던 것은 뒤를 채운다
        assert {m["key"] for m in c["marks"]}.isdisjoint(c["dismissed"])
    assert any(len(c["marks"]) < len(base_of(c)["marks"]) for c in cases)                         # 표시가 줄어든다
    assert any(not c["marks"] and base_of(c)["marks"] for c in cases)                             # 모두 그만 본 경우
    assert any(not set(c["dismissed"]) & {m["key"] for m in base_of(c)["marks"]} for c in cases)  # 표시에 없는 키워드를 그만 본 경우
    capped_notes = {e["noteId"] for e in events("capped")}
    assert any(c["noteId"] in capped_notes and len(c["marks"]) == CONFIG["max_marks"]
               and {m["key"] for m in c["marks"]} - {m["key"] for m in base_of(c)["marks"]} for c in cases)   # 상한에 잘렸던 것이 올라온다
    assert not events("dismissed") and any(e["reason"] == "dismissed" for e in run(dismissed=frozenset({"lru"}))[1])
