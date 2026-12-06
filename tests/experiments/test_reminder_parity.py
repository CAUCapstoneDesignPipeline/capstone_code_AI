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
TERM_ORDER = PAR.TERM_ORDER
PRODUCTION = Path(__file__).parents[2] / "experiments" / "reminder" / "configs" / "production.json"
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def load(name):
    return json.loads((D / name).read_text(encoding="utf-8"))


NOTES, CONFIG, EXPECTED, TOPICS = load("notes.json"), load("config.json"), load("expected.json"), load("topics.json")
BY = {n["id"]: n for n in NOTES}
TOPIC = {t["id"]: t for t in TOPICS}
CORPUS = C.Corpus(NOTES)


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
    assert (D / "config.json").read_bytes() == PRODUCTION.read_bytes()
    assert CONFIG["timing"] == {"window": 0, "source": "term"} and CONFIG["rank"] == {"current": ["title_or_heading", "bold", "mentions"]}
    assert CONFIG["common"]["min_hub"] == 5 and CONFIG["common"]["max_topics"] == 4 and CONFIG["max_marks"] == 5


def test_notes_are_in_the_servers_shape():
    assert 30 <= len(NOTES) <= 46
    assert len({n["id"] for n in NOTES}) == len(NOTES)
    topics = {n["topic"] for n in NOTES}
    assert None in topics and len(topics) == 8 and all(t is None or UUID.match(t) for t in topics)
    names = {}
    for n in NOTES:
        assert list(n) == ["id", "topic", "topicName", "when", "title", "body", "concepts"]
        assert UUID.match(n["id"]) and (n["when"] is None or isinstance(n["when"], int))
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


# ---------------------------------------------------------------- 주제의 수강 학기와 when

@pytest.mark.parametrize("year,term,want", [(2022, "first", 8088), (2022, "summer", 8089), (2022, "second", 8090), (2022, "winter", 8091),
                                            (2023, "first", 8092), (2000, "first", 8000), (2100, "winter", 8403), (None, None, None), (2023, None, None), (None, "first", None)])
def test_term_ordinal(year, term, want):
    assert PAR.term_ordinal(year, term) == want


def test_topics_file_is_in_the_servers_shape():
    assert [list(t) for t in TOPICS] == [["id", "name", "termYear", "term"]] * len(TOPICS)
    assert {t["id"] for t in TOPICS} == {n["topic"] for n in NOTES} - {None}                   # 미분류는 주제가 아니다
    assert {n["topicName"] for n in NOTES if n["topic"]} == {t["name"] for t in TOPICS}
    assert all(UUID.match(t["id"]) for t in TOPICS)
    for t in TOPICS:
        assert (t["termYear"] is None) == (t["term"] is None)
        assert t["term"] in (None, "first", "summer", "second", "winter") and (t["termYear"] is None or 2000 <= t["termYear"] <= 2100)
    assert any(t["term"] is None for t in TOPICS) and {t["term"] for t in TOPICS} >= {"first", "second", "winter"}


def test_every_notes_when_is_its_topics_term_ordinal():
    for n in NOTES:
        t = TOPIC.get(n["topic"])
        want = None if t is None or t["termYear"] is None else t["termYear"] * 4 + {"first": 0, "summer": 1, "second": 2, "winter": 3}[t["term"]]
        assert n["when"] == want, n["id"]
    assert PAR.when_problems(NOTES, TOPICS) == []
    assert any(n["topic"] is None and n["when"] is None for n in NOTES)                         # 미분류
    assert any(n["topic"] is not None and n["when"] is None for n in NOTES)                     # 학기를 적지 않은 주제
    assert len({n["when"] for n in NOTES if n["topic"]}) >= 5
    for topic in {n["topic"] for n in NOTES if n["topic"]}:
        assert len({n["when"] for n in NOTES if n["topic"] == topic}) == 1                      # 한 주제의 노트는 when 이 모두 같다


def test_when_problems_finds_a_mismatch():
    bad = [{**NOTES[0], "when": NOTES[0]["when"] + 1}, {**NOTES[-1], "topic": "없는-주제"}, *NOTES[1:3]]
    got = PAR.when_problems(bad, TOPICS)
    assert len(got) == 2 and "!=" in got[0] and "없는 주제" in got[1]
    unclassified = next(n for n in NOTES if n["topic"] is None)
    assert PAR.when_problems([{**unclassified, "when": 1}], TOPICS)


def test_trace_does_not_change_the_marks():
    assert BASE == {n["id"]: C.marks(n, CORPUS, CONFIG) for n in NOTES}


def test_expected_matches_current_code():
    assert PAR.compute() == EXPECTED
    assert PAR.main([]) == 0


def test_write_and_add_regenerate_expected(tmp_path, capsys):
    for name in ("notes.json", "config.json", "expected.json", "topics.json"):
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
    shutil.copy(D / "expected.json", tmp_path / "expected.json")
    topics = json.loads((tmp_path / "topics.json").read_text(encoding="utf-8"))
    topics[0]["termYear"] += 1
    (tmp_path / "topics.json").write_text(json.dumps(topics, ensure_ascii=False), encoding="utf-8")
    assert PAR.main(["--dir", str(tmp_path)]) == 1                                                # when 이 주제의 학기 순번과 다르다
    assert "학기 순번" in capsys.readouterr().out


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
            assert m["timing"] == timing_of(note, src)
            assert src["when"] is None or note["when"] is None or src["when"] <= note["when"]            # 예전 과목의 학기가 뒤면 나오지 않는다


# ---------------------------------------------------------------- 시점

def timing_of(note, src):
    """예전 노트가 지금 노트보다 학기가 앞이면 earlier, 같거나 한쪽에 학기가 없으면 unknown (window 0)."""
    if note["when"] is None or src["when"] is None or note["when"] == src["when"]:
        return "unknown"
    return "earlier" if src["when"] < note["when"] else "later"


def term_of(nid):
    t = TOPIC.get(BY[nid]["topic"])
    return None if t is None or t["termYear"] is None else (t["termYear"], t["term"])


def pair_marks():
    """(지금 노트 id, 예전 노트 id, 표시) 전부."""
    return [(nid, m["source"]["noteId"], m) for nid, m in ALL]


def test_timing_rule_and_both_values_appear():
    assert {m["source"]["timing"] for _, m in ALL} == {"earlier", "unknown"}
    assert all(m["source"]["timing"] == timing_of(BY[n], BY[o]) for n, o, m in pair_marks())
    assert CONFIG["timing"]["window"] == 0


def test_earlier_when_the_older_course_has_the_earlier_term():
    got = [(n, o) for n, o, m in pair_marks() if m["source"]["timing"] == "earlier"]
    assert got and all(BY[o]["when"] < BY[n]["when"] for n, o in got)


def test_year_dominates_and_same_year_terms_are_ordered():
    diff_year = [(n, o) for n, o, _ in pair_marks() if None not in (term_of(n), term_of(o)) and term_of(n)[0] != term_of(o)[0]]
    assert diff_year and all(BY[o]["when"] < BY[n]["when"] for n, o in diff_year)
    assert any(TERM_ORDER[term_of(o)[1]] > TERM_ORDER[term_of(n)[1]] for n, o in diff_year)       # 예전이 2학기, 지금이 다음 해 1학기: 해가 먼저 본다
    same_year = [(n, o) for n, o, _ in pair_marks() if None not in (term_of(n), term_of(o)) and term_of(n)[0] == term_of(o)[0] and BY[n]["when"] != BY[o]["when"]]
    assert same_year and all(BY[o]["when"] < BY[n]["when"] for n, o in same_year)


def test_winter_comes_two_terms_after_second():
    assert PAR.term_ordinal(2023, "winter") - PAR.term_ordinal(2023, "second") == 1 and PAR.term_ordinal(2023, "winter") - PAR.term_ordinal(2023, "first") == 3
    after = [(n, o) for n, o, _ in pair_marks() if term_of(n) and term_of(n)[1] == "winter" and term_of(o) and term_of(o)[1] == "second" and term_of(n)[0] == term_of(o)[0]]
    assert after                                                                                  # 겨울 노트에 같은 해 2학기 노트가 earlier 로 나온다
    assert all(next(m for nn, oo, m in pair_marks() if (nn, oo) == p)["source"]["timing"] == "earlier" for p in after)
    reverse = [e for e in events("later") if term_of(e["noteId"]) and term_of(e["sourceId"]) and term_of(e["noteId"])[1] == "second" and term_of(e["sourceId"])[1] == "winter"
               and term_of(e["noteId"])[0] == term_of(e["sourceId"])[0]]
    assert reverse                                                                                # 2학기 노트에는 같은 해 겨울 노트가 나오지 않는다


def test_same_term_is_unknown():
    same = [(n, o) for n, o, _ in pair_marks() if BY[n]["when"] is not None and BY[n]["when"] == BY[o]["when"]]
    assert same and all(BY[n]["topic"] != BY[o]["topic"] for n, o in same)
    assert all(next(m for nn, oo, m in pair_marks() if (nn, oo) == p)["source"]["timing"] == "unknown" for p in same)


def test_a_course_without_a_term_is_unknown_on_either_side():
    cur_none = [(n, o) for n, o, _ in pair_marks() if BY[n]["topic"] is not None and BY[n]["when"] is None]
    old_none = [(n, o) for n, o, _ in pair_marks() if BY[o]["topic"] is not None and BY[o]["when"] is None and BY[n]["when"] is not None]
    assert cur_none and old_none                                                                  # 학기 없는 과목이 지금 쪽, 예전 쪽
    assert all(next(m for nn, oo, m in pair_marks() if (nn, oo) == p)["source"]["timing"] == "unknown" for p in cur_none + old_none)


def test_unclassified_notes_are_unknown_as_current_and_as_older():
    cur = [(n, o) for n, o, _ in pair_marks() if BY[n]["topic"] is None]
    old = [(n, o) for n, o, _ in pair_marks() if BY[o]["topic"] is None and BY[n]["topic"] is not None]
    assert cur and old
    assert all(next(m for nn, oo, m in pair_marks() if (nn, oo) == p)["source"]["timing"] == "unknown" for p in cur + old)


def test_older_course_with_a_later_term_is_dropped():
    late = events("later")
    assert late and all(BY[e["sourceId"]]["when"] > BY[e["noteId"]]["when"] for e in late)
    assert all(None not in (BY[e["sourceId"]]["when"], BY[e["noteId"]]["when"]) for e in late)       # 학기가 없는 쪽은 뺄 근거가 없다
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


def test_source_note_ties_go_to_the_earlier_term_then_to_the_id():
    cur = next(n for n in NOTES if n["title"] == "02 인덱스")
    mark = next(m for m in BASE[cur["id"]] if m["key"] == "b-트리")
    early = BY[mark["source"]["noteId"]]
    other = BY[next(e for e in events("outranked", by="when", noteId=cur["id"], key="b-트리"))["sourceId"]]
    assert early["when"] < other["when"] and early["topic"] != other["topic"]                     # 점수와 언급 수가 같으면 학기가 앞선 과목의 노트
    moved = [{**n, "when": other["when"] + 1} if n["topic"] == early["topic"] else n for n in NOTES]
    got = C.marks(next(n for n in moved if n["id"] == cur["id"]), moved, CONFIG)
    assert next(m for m in got if m["key"] == "b-트리")["source"]["noteId"] == other["id"]       # 학기를 바꾸면 이긴 쪽이 바뀐다
    wide, _ = run({"max_marks": 999})
    picked = {(nid, m["key"]): m["source"]["noteId"] for nid, ms in wide.items() for m in ms}
    ids = events("outranked", by="id")
    assert ids and any(BY[e["sourceId"]]["topic"] == BY[picked[(e["noteId"], e["key"])]]["topic"] for e in ids)   # 같은 과목의 노트는 when 이 같아 id 로 갈린다
    for e in ids:
        winner = picked[(e["noteId"], e["key"])]
        assert BY[winner]["when"] == BY[e["sourceId"]]["when"] and winner < e["sourceId"]          # 학기까지 같으면 id 오름차순


# ---------------------------------------------------------------- 5개를 고르는 순서 (지금 노트에서의 비중)

ORDER = {n["title"]: n for n in NOTES}


def keys(note, over=None):
    cfg = copy.deepcopy(CONFIG)
    if over is not None:
        cfg["rank"]["current"] = over
    return [m["key"] for m in C.marks(note, CORPUS, cfg)]


def cut(note):
    return {e["key"] for e in events("capped", noteId=note["id"])}


# 예전 노트(설계 기법)의 언급 수가 이진 탐색 > 분할 정복 > 동적 계획법 > 탐욕 알고리즘 > 백트래킹 기법 > 분기 한정법 이라 기존 순서는 이 차례다
DEFAULT = ["이진 탐색", "분할 정복", "동적 계획법", "탐욕 알고리즘", "백트래킹 기법", "분기 한정법"]


def test_rank_cases_have_more_than_five_candidates():
    for title in ("05 탐욕 알고리즘 복습", "06 알고리즘 풀이 정리", "07 알고리즘 문제 메모", "복습 메모"):
        n = ORDER[title]
        assert len(C.candidates(n, CORPUS, CONFIG)) > CONFIG["max_marks"] and cut(n)
    for title in ("05 탐욕 알고리즘 복습", "06 알고리즘 풀이 정리", "07 알고리즘 문제 메모"):
        assert keys(ORDER[title], []) == DEFAULT[:5]                                              # 순서를 끄면 모두 같은 다섯


def test_title_or_heading_decides_which_five_and_beats_bold_and_mentions():
    n = ORDER["05 탐욕 알고리즘 복습"]                      # 탐욕 알고리즘은 제목, 분기 한정법은 제목줄, 동적 계획법은 굵은 글씨
    assert keys(n) == ["탐욕 알고리즘", "분기 한정법", "동적 계획법", "이진 탐색", "분할 정복"] and cut(n) == {"백트래킹 기법"}
    assert keys(n, ["bold", "mentions"]) != keys(n)
    assert keys(n, ["bold", "mentions"])[:3] == ["동적 계획법", "이진 탐색", "분할 정복"]           # title_or_heading 을 빼면 제목과 제목줄의 두 키워드가 밀린다
    assert "분기 한정법" not in keys(n, ["bold", "mentions"])


def test_bold_decides_and_beats_mentions():
    n = ORDER["06 알고리즘 풀이 정리"]                      # 분기 한정법은 굵은 글씨(1번), 백트래킹 기법은 3번
    assert keys(n) == ["분기 한정법", "백트래킹 기법", "이진 탐색", "분할 정복", "동적 계획법"] and cut(n) == {"탐욕 알고리즘"}
    assert keys(n, ["title_or_heading", "mentions"]) != keys(n) and "분기 한정법" not in keys(n, ["title_or_heading", "mentions"])
    assert keys(n, ["title_or_heading", "bold"]) != keys(n)


def test_mentions_decides():
    n = ORDER["07 알고리즘 문제 메모"]                      # 분기 한정법 3번, 동적 계획법 2번, 나머지 1번
    assert keys(n) == ["분기 한정법", "동적 계획법", "이진 탐색", "분할 정복", "탐욕 알고리즘"] and cut(n) == {"백트래킹 기법"}
    assert keys(n, ["title_or_heading", "bold"]) == DEFAULT[:5] and "분기 한정법" not in keys(n, ["title_or_heading", "bold"])


def test_all_three_equal_falls_back_to_the_existing_order():
    n = ORDER["복습 메모"]
    assert keys(n) == keys(n, []) == ["교착 상태", "링 버퍼", "해시 테이블", "write-ahead log", "페이지 캐시"]    # 예전 노트 제목, 예전 노트 언급 수, key 의 차례
    cands = C.candidates(n, CORPUS, CONFIG)
    assert len({tuple(m["features"]["current"].values()) for m in cands}) == 1
    assert [m["key"] for m in cands][-3:] == ["호출 스택", "b-트리", "lru"]                         # 점수가 낮은 둘은 뒤
    assert [(-m["score"], -m["source"]["mentions"], m["key"]) for m in cands] == sorted((-m["score"], -m["source"]["mentions"], m["key"]) for m in cands)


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
