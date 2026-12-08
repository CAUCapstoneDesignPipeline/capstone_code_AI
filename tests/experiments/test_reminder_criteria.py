"""표시 기준(criteria.py): 문장 규칙, UTF-16 위치, 시점, 흔한 개념, 설명한 노트 조건, 문장 고르기, 점수, 정렬과 상한. 지어낸 노트만 쓴다."""

import json

import pytest

from experiments.reminder import criteria as C
from experiments.reminder import prepare as P
from reminder_util import config, note


def sentences(body):
    return [(body[s:e], lvl) for s, e, lvl in C.split_sentences(body)]


def test_sentence_rules():
    body = ("# 제목입니다. 둘째 문장\n- 목록 하나. 목록 둘!\n1. 번호 항목\n> 인용문이다?\n| a. b | c |\n"
            "  값은 3.14 이다. 끝\n## 줄 끝 마침표.\n\n")
    assert sentences(body) == [
        ("제목입니다.", 1), ("둘째 문장", 1), ("목록 하나.", 0), ("목록 둘!", 0), ("번호 항목", 0), ("인용문이다?", 0),
        ("| a. b | c |", 0), ("값은 3.14 이다.", 0), ("끝", 0), ("줄 끝 마침표.", 2)]
    assert sentences("문장 하나...  문장 둘.") == [("문장 하나...", 0), ("문장 둘.", 0)]
    assert sentences("- **굵게** 시작. 다음") == [("**굵게** 시작.", 0), ("다음", 0)]


def test_utf16_positions_with_emoji():
    body = "😀 가나 😀다라 😀"
    u = C.Utf16(body)
    for i in range(len(body) + 1):
        assert u.to_py(u.to16(i)) == i
    assert u.to16(2) == 3 and u.to16(len(body)) == len(body.encode("utf-16-le")) // 2


def test_mention_after_emoji_gives_utf16_sentence_and_mention_positions():
    old = note("o", "b", 1, "스택", "# 스택\n\n🔥🔥 중요: 스택은 후입선출이다. 다음 줄\n", ["스택"])
    new = note("n", "a", 5, "다른 글", "😀😀 앞에 이모지가 있다. 😀 스택을 쓴다.\n", ["스택"])
    [m] = C.marks(new, [old, new], config())
    raw16 = new["body"].encode("utf-16-le")
    s, e = m["current"]["start"], m["current"]["end"]
    assert raw16[2 * s:2 * e].decode("utf-16-le") == "스택" == m["current"]["surface"]
    cs = m["current"]["sentence"]
    assert raw16[2 * cs["start"]:2 * cs["end"]].decode("utf-16-le") == cs["text"] == "😀 스택을 쓴다."
    assert cs["start"] == new["body"].index("😀 스택") + 2                          # 앞의 이모지 둘이 UTF-16 에서 두 단위씩이라 파이썬 위치보다 2 뒤다
    assert s == new["body"].index("스택") + 3
    os_ = m["source"]["sentence"]
    assert old["body"].encode("utf-16-le")[2 * os_["start"]:2 * os_["end"]].decode("utf-16-le") == os_["text"] == "스택"


def pair(old_title="03 스택", old_body="스택은 후입선출이다. 스택 둘째.", new_body="이제 스택을 쓴다.", o_when=1, n_when=5, **kw):
    old = note("old", "b", o_when, old_title, old_body, ["스택"])
    new = note("new", "a", n_when, "새 글", new_body, ["스택"])
    return old, new


def test_basic_mark_shape():
    old, new = pair()
    [m] = C.marks(new, [old, new], config())
    assert m["key"] == "스택" and m["label"] == "스택"
    assert m["source"]["noteId"] == "old" and m["source"]["timing"] == "earlier" and m["source"]["mentions"] == 2
    assert m["source"]["sentence"]["text"] == "스택은 후입선출이다."
    assert m["score"] == 1.0
    assert m["features"] == {"by": ["title"], "df": 2, "topics": 2, "tokens": 1, "script": "hangul", "definition": True}
    assert C.marks(old, [old, new], config()) == []        # 예전 노트 쪽에서는 그보다 앞선 노트가 없다


@pytest.mark.parametrize("n,o,window,want", [
    (100, 10, 0, "earlier"), (100, 100, 0, "unknown"), (100, 101, 0, None), (1000, 399, 600, "earlier"), (1000, 400, 600, "unknown"),
    (1000, 500, 600, "unknown"), (1000, 1600, 600, "unknown"), (1000, 1601, 600, None),
    (None, 5, 0, "unknown"), (5, None, 0, "unknown"), (None, None, 600, "unknown")])
def test_timing_rule(n, o, window, want):
    assert C.timing_of(n, o, window) == want


def test_timing_boundary_with_window():
    assert C.timing_of(1000, 399, 600) == "earlier" and C.timing_of(1000, 400, 600) == "unknown"
    old, new = pair(o_when=1000, n_when=1500)
    assert C.marks(new, [old, new], config())[0]["source"]["timing"] == "earlier"
    assert C.marks(new, [old, new], config(timing={"window": 600}))[0]["source"]["timing"] == "unknown"
    old, new = pair(o_when=2000, n_when=1500)
    assert C.marks(new, [old, new], config(timing={"window": 600}))[0]["source"]["timing"] == "unknown"   # 가져오기처럼 거의 같은 시각
    assert C.marks(new, [old, new], config()) == []                                                         # window 0 이면 나중 노트는 뺀다
    old, new = pair(o_when=None)
    assert C.marks(new, [old, new], config())[0]["source"]["timing"] == "unknown"


def test_topic_rules():
    old, new = pair()
    same = {**old, "topic": "a"}
    assert C.marks(new, [same, new], config()) == []
    none_old = {**old, "topic": None}
    assert len(C.marks(new, [none_old, new], config())) == 1                        # 주제 없음은 주제 있는 노트와 다르다
    none_new = {**new, "topic": None}
    assert len(C.marks(none_new, [old, none_new], config())) == 1
    both_none = {**none_new, "id": "n2"}
    assert C.marks(both_none, [none_old, both_none], config()) == []                # 없음끼리는 견주지 않는다


def test_common_concepts_hub_and_topics():
    notes = [note(f"o{i}", f"t{i}", 1, "스택", "스택은 하나.", ["스택"]) for i in range(6)]
    new = note("new", "x", 9, "글", "스택을 쓴다.", ["스택"])
    corpus = C.Corpus(notes + [new])
    assert corpus.df["스택"] == 7 and corpus.topic_count["스택"] == 7
    assert C.marks(new, corpus, config()) == []                                     # 7 > max(5, floor(7*0.15))
    assert len(C.marks(new, corpus, config(common={"min_hub": 7}))) == 1
    assert len(C.marks(new, corpus, config(common={"min_hub": 7, "max_topics": 7}))) == 1
    assert C.marks(new, corpus, config(common={"min_hub": 7, "max_topics": 6})) == []
    many = [note(f"p{i}", "t", 1, "다른", "x", []) for i in range(100)]
    c2 = C.Corpus(notes[:3] + many + [new])                                          # floor(104 * 0.15) = 15 가 문턱
    assert len(C.marks(new, c2, config())) == 1
    assert C.marks(new, c2, config(common={"hub_ratio": 0.01, "min_hub": 3})) == []   # df 4 > max(3, 1)


def test_topics_without_topic_are_not_counted():
    ns = [note("a", None, 1, "x", "스택", ["스택"]), note("b", "t", 1, "x", "스택", ["스택"])]
    assert C.Corpus(ns).topic_count["스택"] == 1


def test_shape_filters():
    def run(label, **shape):
        old = note("old", "b", 1, label, f"{label}은 뜻이다.", [label])
        new = note("new", "a", 5, "글", f"{label}을 쓴다.", [label])
        return C.marks(new, [old, new], config(shape=shape))
    assert run("가") == [] and len(run("가나")) == 1                                  # min_chars 기본 2
    assert run("가나", min_chars=3) == []
    assert run("스택", single_token_min_chars=3) == [] and len(run("스택", single_token_min_chars=2)) == 1
    assert len(run("해시 테이블", single_token_min_chars=9)) == 1                    # 공백 있는 key 는 낱말 하나가 아니다
    assert run("tcp", ascii_min_chars=4) == [] and len(run("tcp", ascii_min_chars=3)) == 1
    assert len(run("스택", ascii_min_chars=9)) == 1                                  # 한글 key 는 ascii 기준과 무관
    assert run("스택", deny=["스택"]) == [] and run("tcp", deny=["TCP"]) == []      # deny 도 정규화해서 견준다


def test_title_modes():
    def hits(mode, title):
        old = note("old", "b", 1, title, "스택은 뜻이다.", ["스택"])
        new = note("new", "a", 5, "글", "스택을 쓴다.", ["스택"])
        return len(C.marks(new, [old, new], config(explained={"title": mode}))) == 1
    assert hits("equals", "스택") and hits("equals", "03 스택") and hits("equals", "03-1 스택") and hits("equals", "스택 ")
    assert not hits("equals", "스택 구현") and not hits("equals", "03 스택 - 큐")
    assert hits("token", "스택 구현") and hits("token", "03 큐와 스택") and hits("token", "큐 - 스택, 큐")
    assert not hits("token", "스택과 큐") and not hits("token", "자바스택")
    assert hits("substring", "스택과 큐") and hits("substring", "자바스택")
    assert not hits("off", "스택")
    assert hits("token", "스택스택 스택")                                              # 앞쪽이 어긋나도 뒤에서 찾는다


def test_heading_condition():
    body = "# 큰 제목\n본문 첫 줄이다.\n## 스택 정리\n- 목록\n### 스택 세부\n"
    def hits(level):
        old = note("old", "b", 1, "무관한 제목", body, ["스택"])
        new = note("new", "a", 5, "글", "스택을 쓴다.", ["스택"])
        return C.marks(new, [old, new], config(explained={"title": "off", "heading_max_level": level}))
    assert hits(0) == [] and hits(1) == []
    [m] = hits(2)
    assert m["features"]["by"] == ["heading"] and m["source"]["sentence"]["text"] == "스택 정리"
    assert len(hits(3)) == 1
    plain = note("old", "b", 1, "무관한 제목", "본문에만 스택이 있다.\n", ["스택"])
    new = note("new", "a", 5, "글", "스택을 쓴다.", ["스택"])
    assert C.marks(new, [plain, new], config(explained={"title": "off", "heading_max_level": 6})) == []


def test_top_k_condition_with_ties():
    # 언급 수 알파 3, 베타 2, 감마 2, 델타 1: 동률은 key 오름차순이라 순위는 알파, 감마, 베타, 델타
    body = "알파 알파 알파 베타 베타 감마 감마 델타"
    old = note("old", "b", 1, "무관", body, ["알파", "베타", "감마", "델타"])
    corpus = C.Corpus([old])
    assert [k for k, _ in sorted(corpus.rank("old").items(), key=lambda kv: kv[1])] == ["알파", "감마", "베타", "델타"]
    new = note("new", "a", 5, "글", "알파 베타 감마 델타", ["알파", "베타", "감마", "델타"])
    def keys(k, m=0):
        got = C.marks(new, [old, new], config(explained={"title": "off", "mention_top_k": k, "min_mentions": m}, max_marks=9))
        return sorted(x["key"] for x in got), got
    assert keys(1)[0] == ["알파"]
    assert keys(2)[0] == ["감마", "알파"]
    assert keys(3)[0] == sorted(["알파", "감마", "베타"])
    assert keys(4, 2)[0] == sorted(["알파", "감마", "베타"])                           # 언급 수 2 이상만
    assert keys(4, 3)[0] == ["알파"]
    assert keys(1)[1][0]["features"]["by"] == ["top_k"]
    assert keys(0)[0] == []


def test_conditions_combine_with_or_and_report_all_reasons():
    old = note("old", "b", 1, "스택", "# 스택\n스택 스택 스택 둘.\n", ["스택"])
    new = note("new", "a", 5, "글", "스택", ["스택"])
    [m] = C.marks(new, [old, new], config(explained={"title": "token", "heading_max_level": 1, "mention_top_k": 1}))
    assert m["features"]["by"] == ["title", "heading", "top_k"]


def test_sentence_choice():
    body = "# 스택 개요\n짧은 스택.\n그래서 스택은 후입선출 구조이다. 스택: 정의.\n"
    old = note("old", "b", 1, "스택", body, ["스택"])
    new = note("new", "a", 5, "글", "스택을 쓴다.", ["스택"])
    def text(**sentence):
        [m] = C.marks(new, [old, new], config(sentence=sentence))
        return m["source"]["sentence"]["text"], m["features"]["definition"]
    assert text() == ("스택 개요", False)                                              # first: 맨 앞(제목줄도 센다)
    assert text(skip_headings=True) == ("짧은 스택.", False)
    assert text(skip_headings=True, min_chars=7) == ("그래서 스택은 후입선출 구조이다.", True)
    assert text(mode="definition_first") == ("그래서 스택은 후입선출 구조이다.", True)
    assert text(mode="definition_first", definition_patterns=[r"{K}\s*[:：]"]) == ("스택: 정의.", True)
    assert text(mode="definition_first", definition_patterns=[r"{K}\s*라고"]) == ("스택 개요", False)    # 정의 꼴이 없으면 맨 앞
    assert text(mode="definition_first", skip_headings=True, definition_patterns=[r"{K}\s*라고"]) == ("짧은 스택.", False)
    only_heading = note("old", "b", 1, "스택", "# 스택\n본문 없음\n", ["스택"])
    assert C.marks(new, [only_heading, new], config(sentence={"skip_headings": True})) == []   # 남는 문장이 없으면 그 O 는 후보가 아니다
    assert C.marks(new, [old, new], config(sentence={"min_chars": 99})) == []


def test_definition_pattern_is_escaped_and_case_insensitive():
    def run(label, body):
        old = note("old", "b", 1, label, body, [label])
        new = note("new", "a", 5, "글", f"{label}를 쓴다.", [label])
        [m] = C.marks(new, [old, new], config(sentence={"mode": "definition_first"}))
        return m["source"]["sentence"]["text"], m["features"]["definition"]
    assert run("TCP", "다른 TCP 글. TCP는 프로토콜이다.") == ("TCP는 프로토콜이다.", True)        # key 는 소문자, 문장은 대문자
    assert run("c++", "다른 c++ 글. c++는 언어이다. 그리고 c+는 아니다.") == ("c++는 언어이다.", True)   # c+ 처럼 이스케이프가 없으면 잘못 맞는다
    assert run("c++", "다른 c++ 글. c+는 아니다.") == ("다른 c++ 글.", False)


def test_score_weights_and_min():
    old = note("old", "b", 1, "스택", "# 스택\n스택은 **스택** 이다. 스택 스택.\n", ["스택"])
    new = note("new", "a", 5, "글", "스택", ["스택"])
    w = {"title": 1.0, "heading": 0.5, "definition": 0.25, "mentions": 2.0, "bold": 0.125}
    [m] = C.marks(new, [old, new], config(score={"weights": w, "cap": 10}, sentence={"mode": "definition_first"}))
    # 제목 1.0 + 제목줄 0.5 + 정의 꼴 0.25 + 언급 5개/10*2.0 + 굵게 0.125
    assert m["score"] == pytest.approx(1.0 + 0.5 + 0.25 + 2.0 * 5 / 10 + 0.125)
    [m] = C.marks(new, [old, new], config(score={"weights": w, "cap": 3}))
    assert m["score"] == pytest.approx(1.0 + 0.5 + 0.0 + 2.0 + 0.125)             # first 모드의 문장은 제목줄이라 정의 꼴이 아니고, 언급 수는 cap 3 에서 멈춘다
    assert C.marks(new, [old, new], config(score={"min": 4.5})) == []
    assert len(C.marks(new, [old, new], config(score={"min": 1.0}))) == 1
    plain = note("old", "b", 1, "스택", "스택 이다.\n", ["스택"])
    [m] = C.marks(new, [plain, new], config(score={"weights": {"bold": 1.0, "heading": 1.0}}))
    assert m["score"] == 0.0


def test_best_old_note_tie_breaks():
    new = note("new", "a", 9, "글", "스택", ["스택"])
    def best(*olds):
        [m] = C.marks(new, [*olds, new], config())
        return m["source"]["noteId"]
    a = note("a1", "b", 2, "스택", "스택. 스택.", ["스택"])
    b = note("b1", "c", 2, "스택", "스택. 스택. 스택.", ["스택"])
    assert best(a, b) == "b1"                                                          # 점수가 같으면 언급 수 많은 쪽
    c = note("c1", "c", 1, "스택", "스택. 스택.", ["스택"])
    assert best(a, c) == "c1"                                                          # 언급 수도 같으면 when 이 이른 쪽
    d = note("d1", "d", None, "스택", "스택. 스택.", ["스택"])
    assert best(a, d) == "a1"                                                          # when 없음은 뒤
    e = note("a0", "e", 2, "스택", "스택. 스택.", ["스택"])
    assert best(a, e) == "a0"                                                          # 끝으로 id 오름차순
    w = config(score={"weights": {"title": 0.0, "heading": 0.0, "definition": 1.0, "mentions": 0.0, "bold": 0.0}})
    defn = note("z", "f", 2, "스택", "스택은 뜻. 둘.", ["스택"])
    [m] = C.marks(new, [a, defn, new], {**w, "sentence": {"mode": "definition_first"}})
    assert m["source"]["noteId"] == "z"                                                # 점수가 높은 쪽이 먼저


def test_ordering_cap_and_dismissed():
    labels = ["가가", "나나", "다다", "라라", "마마", "바바", "사사"]
    old_body = " ".join(f"{k}." if i % 2 else f"{k}. {k}." for i, k in enumerate(labels))
    old = note("old", "b", 1, " ".join(labels), old_body, labels)
    new = note("new", "a", 5, "글", " ".join(labels), labels)
    corpus = C.Corpus([old, new])
    got = C.marks(new, corpus, config())
    # 점수가 같으니 언급 수(2개: 짝수 번째) 많은 순, 그다음 key 오름차순. 상한 5
    assert [m["key"] for m in got] == ["가가", "다다", "마마", "사사", "나나"]
    assert [m["key"] for m in C.marks(new, corpus, config(max_marks=2))] == ["가가", "다다"]
    assert [m["key"] for m in C.marks(new, corpus, config(), dismissed=frozenset({"가가", "나나"}))] == ["다다", "마마", "사사", "라라", "바바"]
    assert C.marks(new, corpus, config(max_marks=0)) == []


def test_corpus_object_and_list_agree_and_duplicate_keys():
    old, new = pair()
    assert C.marks(new, [old, new], config()) == C.marks(new, C.Corpus([old, new]), config())
    dup = {**old, "concepts": old["concepts"] + [{"label": "스택", "key": "스택", "mentions": []}]}
    assert len(C.marks(new, [dup, new], config())) == 1


def test_positive_denominator_and_compute():
    a = note("a", "x", 1, "스택", "스택.", ["스택"])
    b = note("b", "y", 2, "스택", "스택.", ["스택"])
    c = note("c", "x", 3, "또", "스택.", ["스택"])
    corpus = C.Corpus([a, b, c])
    res = C.compute([a, b, c], corpus, C.resolve_config(config()))
    assert res["stats"]["positive_denominator"] == 2          # a 는 다른 과목 노트가 모두 나중(b)이라 분모에서 빠진다. b 는 x 의 a, c 는 y 의 b 가 있다
    assert set(res["marks"]) == {"b", "c"} and res["stats"]["notes_with_marks"] == 2 and res["stats"]["marks"] == 2
    assert res["stats"]["quantity"] == 1.0
    res = C.compute([a, b, c], corpus, C.resolve_config(config(explained={"title": "equals"}, sentence={"min_chars": 99})))
    assert res["stats"]["positive_denominator"] == 2 and res["stats"]["notes_with_marks"] == 0 and res["stats"]["quantity"] == 0.0
    lone = [note("p", "x", 1, "t", "x", []), note("q", "x", 2, "t", "x", [])]
    assert C.compute(lone, C.Corpus(lone), C.resolve_config(config()))["stats"]["positive_denominator"] == 0
    only_later = [note("p", "x", 1, "t", "x", []), note("q", "y", 2, "t", "x", [])]
    assert C.has_basis(only_later[0], C.Corpus(only_later), 0) is False        # 다른 과목은 있지만 나중이다
    assert C.has_basis(only_later[0], C.Corpus(only_later), 5) is True


def test_script_and_tokens_features():
    assert C.script_of("tcp") == "ascii" and C.script_of("b+ tree") == "ascii" and C.script_of("스택") == "hangul"
    assert C.script_of("tcp 연결") == "mixed" and C.script_of("2진 트리") == "hangul" and C.script_of("σ 대수") == "hangul"
    assert C.script_of("σ") == "mixed"


def test_resolve_config_rejects_unknown_names_and_bad_values():
    with pytest.raises(ValueError):
        C.resolve_config({"shape": {"min_char": 2}})
    with pytest.raises(ValueError):
        C.resolve_config({"explained": {"title": "fuzzy"}})
    with pytest.raises(ValueError):
        C.resolve_config({"sentence": {"mode": "x"}})
    full = C.resolve_config({})
    assert full["max_marks"] == 5 and full["common"]["min_hub"] == 5 and full["explained"]["title"] == "token"
    assert C.resolve_config(full) == full


def test_shipped_configs():
    from reminder_util import CONFIGS
    r0 = json.loads((CONFIGS / "r0.json").read_text(encoding="utf-8"))
    narrow = json.loads((CONFIGS / "narrow.json").read_text(encoding="utf-8"))
    assert r0["name"] == "r0" and narrow["name"] == "narrow" and "제목" in narrow["description"]
    assert {k: v for k, v in r0.items() if k not in ("name", "description")} == {k: v for k, v in narrow.items() if k not in ("name", "description")}
    cfg = C.resolve_config(r0)
    assert cfg["explained"] == {"title": "token", "heading_max_level": 0, "mention_top_k": 0, "min_mentions": 0, "definition": False}
    assert cfg["sense"] == {"max_df": 15, "min_shared": 0, "min_topic_overlap": 0.0, "min_key_context": 0.0,
                            "decision": {"enabled": False, "prompt_version": "reminder-sense-1", "min_sense": 0.9, "min_explains": 0.9}}   # 새 항목은 꺼진 기본값
    assert cfg["shape"]["hangul_single_min_chars"] == 0 and cfg["sentence"]["skip_patterns"] == []
    assert cfg["sentence"]["mode"] == "first" and cfg["sentence"]["skip_headings"] is False and cfg["sentence"]["min_chars"] == 0
    assert cfg["score"]["min"] == 0 and cfg["score"]["weights"]["title"] == 1.0 and cfg["timing"]["window"] == 0 and cfg["max_marks"] == 5


def test_main_writes_marks_and_guards_split(tmp_path, capsys):
    cfgfile = tmp_path / "c.json"
    cfgfile.write_text(json.dumps(config(name="mini")), encoding="utf-8")
    old, new = pair()
    notes = [old, new]
    P.write_notes(tmp_path, [{**n} for n in notes])
    P.write_json(tmp_path / "split.json", {"seed": "s", "tune": ["new"], "confirm": ["old"]})
    C.main(["--out", str(tmp_path), "--config", str(cfgfile), "--split", "tune"])
    text = capsys.readouterr().out
    assert "대상 노트 1개" in text and "양의 분모 1" in text and "표시가 나온 노트 1개" in text and "표시 총수 1" in text
    data = json.loads((tmp_path / "rounds" / "mini" / "marks.json").read_text(encoding="utf-8"))
    assert data["split"] == "tune" and data["config"]["name"] == "mini" and list(data["marks"]) == ["new"]
    assert data["stats"]["quantity"] == 1.0
    with pytest.raises(SystemExit):
        C.main(["--out", str(tmp_path), "--config", str(cfgfile), "--split", "confirm"])        # 같은 회차 이름에 다른 분할
    C.main(["--out", str(tmp_path), "--config", str(cfgfile), "--split", "confirm", "--run", "other"])
    assert "표시가 나온 노트 0개" in capsys.readouterr().out


# ---------------------------------------------------------------- r1 에서 더한 항목 (기본값은 모두 꺼짐)

def test_hangul_single_token_filter():
    def run(label, n):
        old = note("old", "b", 1, label, f"{label}은 뜻이다.", [label])
        new = note("new", "a", 5, "글", f"{label}을 쓴다.", [label])
        return C.marks(new, [old, new], config(shape={"hangul_single_min_chars": n}))
    assert run("연산", 3) == [] and len(run("연산", 2)) == 1
    assert len(run("그래프 채색", 9)) == 1                                           # 공백 있는 key 는 낱말 하나가 아니다
    assert len(run("tcp", 9)) == 1 and len(run("tcp 연결", 9)) == 1                  # ascii, mixed 는 무관


def test_skip_patterns_and_definition_only():
    body = "원본: 스택은 슬라이드 3쪽이다.\n스택이란 무엇인가?\n스택을 쓴다.\n스택은 후입선출 구조이다.\n"
    old = note("old", "b", 1, "스택", body, ["스택"])
    new = note("new", "a", 5, "글", "스택을 쓴다.", ["스택"])
    def text(**sentence):
        got = C.marks(new, [old, new], config(sentence=sentence))
        return got[0]["source"]["sentence"]["text"] if got else None
    assert text() == "원본: 스택은 슬라이드 3쪽이다."
    assert text(skip_patterns=["^원본", r"\?$"]) == "스택을 쓴다."
    assert text(skip_patterns=["^원본", r"\?$"], mode="definition_first") == "스택은 후입선출 구조이다."
    assert text(skip_patterns=["^원본", r"\?$"], mode="definition_only") == "스택은 후입선출 구조이다."
    plain = note("old", "b", 1, "스택", "스택을 쓴다.\n", ["스택"])
    assert C.marks(new, [plain, new], config(sentence={"mode": "definition_only"})) == []            # 정의 꼴이 없으면 후보가 아니다
    assert len(C.marks(new, [plain, new], config(sentence={"mode": "definition_first"}))) == 1      # first 는 맨 앞으로 물러선다


def test_open_syllable_placeholder():
    assert len(C.OPEN_SYLLABLES) == 399 and C.OPEN_SYLLABLES[0] == "가" and C.OPEN_SYLLABLES[-1] == "히"
    pat = [r"^{K}(은|는)\s.*{V}다\.$"]
    assert C.is_definition(pat, "큐", "큐는 선입선출 구조다.")
    assert not C.is_definition(pat, "큐", "큐는 원소를 넣는다.")                       # '는' 은 받침이 있다
    assert not C.is_definition(pat, "큐", "큐는 원소를 뺀다.")


def test_explained_by_definition_sentence():
    old = note("old", "b", 1, "무관한 제목", "그냥 스택을 쓴다.\n스택은 후입선출 구조이다.\n", ["스택"])
    plain = note("old", "b", 1, "무관한 제목", "그냥 스택을 쓴다.\n", ["스택"])
    new = note("new", "a", 5, "글", "스택을 쓴다.", ["스택"])
    cfg = config(explained={"title": "off", "definition": True})
    [m] = C.marks(new, [old, new], cfg)
    assert m["features"]["by"] == ["definition"] and m["source"]["sentence"]["text"] == "그냥 스택을 쓴다."   # 문장 고르기는 mode 를 따른다
    assert C.marks(new, [plain, new], cfg) == []
    skipped = note("old", "b", 1, "무관한 제목", "원본: 스택은 후입선출 구조이다.\n그냥 스택.\n", ["스택"])
    assert C.marks(new, [skipped, new], config(explained={"title": "off", "definition": True},
                                                sentence={"skip_patterns": ["^원본"]})) == []      # 제외된 문장은 근거가 되지 않는다


def sense_corpus():
    """주제 a, b 는 큐·덱을 함께 쓰고, 주제 c 는 스택만 함께 쓴다. 모든 노트에 '스택' 이 있다."""
    n_a = note("na", "a", 9, "글", "스택 큐 덱 하나.", ["스택", "큐", "덱", "하나"])
    o_b = note("ob", "b", 1, "스택", "스택은 후입선출 구조이다. 큐 덱 둘.", ["스택", "큐", "덱", "둘"])
    o_c = note("oc", "c", 1, "스택", "스택은 후입선출 구조이다. 셋 넷.", ["스택", "셋", "넷"])
    return n_a, o_b, o_c, C.Corpus([n_a, o_b, o_c])


def test_sense_shared_and_topic_overlap():
    n_a, o_b, o_c, corpus = sense_corpus()
    assert C.shared_keys(corpus, frozenset(["스택", "큐", "덱", "하나"]), "ob", "스택", 15) == 2
    assert corpus.topic_overlap("a", "b", 15) == pytest.approx(3 / 4)                  # {스택,큐,덱} / min(4, 4)
    assert corpus.topic_overlap("a", "c", 15) == pytest.approx(1 / 3)
    assert corpus.topic_overlap("a", None, 15) is None
    def olds(**sense):
        return [m["source"]["noteId"] for m in C.marks(n_a, corpus, config(sense=sense, max_marks=9)) if m["key"] == "스택"]
    assert olds() == ["ob"]                                                               # 꺼져 있으면 점수·언급 수·id 순으로 ob
    assert olds(min_shared=2) == ["ob"] and olds(min_shared=3) == []
    m = [x for x in C.marks(n_a, corpus, config(sense={"min_shared": 1}, max_marks=9)) if x["key"] == "스택"][0]
    assert m["features"]["shared"] == 2 and m["features"]["topic_overlap"] == pytest.approx(0.75)
    no_b = C.Corpus([n_a, o_c])
    assert [x["source"]["noteId"] for x in C.marks(n_a, no_b, config(sense={"min_topic_overlap": 0.3}))] == ["oc"]
    assert C.marks(n_a, no_b, config(sense={"min_topic_overlap": 0.4})) == []
    assert C.marks(n_a, no_b, config(sense={"min_topic_overlap": 0.4, "max_df": 1})) == []     # max_df 1 이면 스택(df 2) 은 세지 않는다
    none_topic = {**o_c, "topic": None}
    assert len(C.marks(n_a, C.Corpus([n_a, none_topic]), config(sense={"min_topic_overlap": 0.9}))) == 1   # 주제가 없으면 보지 않는다


def test_sense_key_context():
    n_a, o_b, o_c, corpus = sense_corpus()
    nk = frozenset(["스택", "큐", "덱", "하나"])
    assert C.key_context_similarity(corpus, "스택", "a", nk, "ob", 15) == pytest.approx(2 / 3)   # {큐,덱,하나} ∩ {큐,덱,둘} / 3
    assert C.key_context_similarity(corpus, "스택", "a", nk, "oc", 15) == 0.0
    assert corpus.key_context("스택", None, 15) == frozenset()
    got = C.marks(n_a, C.Corpus([n_a, o_c]), config(sense={"min_key_context": 0.01}))
    assert got == []
    [m] = [x for x in C.marks(n_a, corpus, config(sense={"min_key_context": 0.5}, max_marks=9)) if x["key"] == "스택"]
    assert m["source"]["noteId"] == "ob" and m["features"]["key_context"] == pytest.approx(2 / 3, abs=1e-6)


def test_sense_off_keeps_feature_shape():
    n_a, o_b, o_c, corpus = sense_corpus()
    for m in C.marks(n_a, corpus, config()):
        assert set(m["features"]) == {"by", "df", "topics", "tokens", "script", "definition"}


def test_r1_config_resolves():
    from reminder_util import CONFIGS
    r1 = json.loads((CONFIGS / "r1.json").read_text(encoding="utf-8"))
    cfg = C.resolve_config(r1)
    assert cfg["name"] == "r1" and cfg["description"]
    assert cfg["sentence"]["mode"] == "definition_only" and cfg["explained"]["definition"] is True
    pats = cfg["sentence"]["definition_patterns"]
    for key, text in [("dfa", "DFA(Deterministic Finite Automaton)는 입력을 읽는 기계이다."),
                      ("parser", "이를 푸는 알고리즘을 **parser**라 한다."),
                      ("scope", "**Scope**: 변수가 보이는(visible) 문장의 범위"),
                      ("token", "| token | lexeme이 속하는 lexical category | `IDENT` |")]:
        assert C.is_definition(pats, key, text), key
    for key, text in [("heap", "그래서 heap은 정렬되어 있지 않다."),                     # 문장 앞이 key 가 아니다
                      ("bfs", "bfs(S): S, L, R, M"),                                      # 설명에 한글이 없다
                      ("variance", "**Variance**: $V$ 의 값은 다음과 같이 계산한다"),         # 설명이 수식으로 시작한다
                      ("mse", "| **MSE** | 제곱 | 낮음 | 높음 |")]:                       # 표의 설명 칸이 짧다
        assert not C.is_definition(pats, key, text), key


def test_production_config_is_r1_with_the_term_rule_and_the_current_rank():
    from reminder_util import CONFIGS
    r1 = C.resolve_config(json.loads((CONFIGS / "r1.json").read_text(encoding="utf-8")))
    prod = C.resolve_config(json.loads((CONFIGS / "production.json").read_text(encoding="utf-8")))
    assert prod["timing"] == {"window": 0, "source": "term"} and r1["timing"] == {"window": 0, "source": "when"}
    assert prod["rank"] == {"current": ["title_or_heading", "bold", "mentions"]} and r1["rank"] == {"current": []}
    assert {**prod, "name": "", "description": "", "timing": {}, "rank": {}} == {**r1, "name": "", "description": "", "timing": {}, "rank": {}}


def test_trace_gives_reasons_and_does_not_change_the_result():
    old = note("old", "b", 1, "스택 트리", "스택은 후입선출이다. 트리는 계층 구조이다.", ["스택", "트리"])
    new = note("new", "a", 5, "새 글", "스택을 쓴다. 트리도 쓴다. 해시도 쓴다. 큐도 쓴다.", ["스택", "트리", "해시", "큐"])
    same = note("same", "a", 1, "스택 트리", "스택 트리를 적었다.", ["스택", "트리"])
    notes = [old, new, same]
    cfg = config(max_marks=1)
    trace = []
    got = C.marks(new, notes, cfg, frozenset({"해시"}), trace=trace)
    assert len(got) == 1 and got == C.marks(new, notes, cfg, frozenset({"해시"}))
    assert all(e["noteId"] == "new" for e in trace)
    assert ("해시", "dismissed") in {(e["key"], e["reason"]) for e in trace}
    assert [(e["key"], e["detail"]) for e in trace if e["reason"] == "shape"] == [("큐", "min_chars")]
    assert {(e["key"], e["sourceId"]) for e in trace if e["reason"] == "same_topic"} == {("스택", "new"), ("스택", "same"), ("트리", "new"), ("트리", "same")}
    assert [e["key"] for e in trace if e["reason"] == "capped"] == [k for k in ("스택", "트리") if k != got[0]["key"]]
    late = note("late", "b", 9, "스택", "스택은 후입선출이다.", ["스택"])
    trace = []
    assert C.marks(new, [new, late], config(), trace=trace) == []
    assert {(e["reason"], e["sourceId"]) for e in trace if e["key"] == "스택"} == {("same_topic", "new"), ("later", "late")}


# ---------------------------------------------------------------- 5개를 고르는 순서: 지금 노트에서의 비중 (rank.current)

def rank_world():
    """예전 노트는 다섯 key 를 제목에 모두 두고 언급이 하나씩이라 기본 순서는 key 오름차순이다.
    지금 노트: 마마는 제목, 라라는 제목줄, 나나는 굵은 글씨(언급 2), 다다는 언급 3, 가가는 언급 1."""
    keys = ["가가", "나나", "다다", "라라", "마마"]
    old = note("old", "b", 1, " ".join(keys), "가가. 나나. 다다. 라라. 마마.", keys)
    new = note("new", "a", 5, "마마 노트", "# 라라 제목줄\n가가 설명. 나나 **나나**. 다다 다다 다다. 마마 하나.\n", keys)
    return old, new, C.Corpus([old, new])


def order(corpus, new, *names, **over):
    return [m["key"] for m in C.marks(new, corpus, config(rank={"current": list(names)}, max_marks=9, **over))]


def test_rank_current_each_value_changes_the_order():
    old, new, corpus = rank_world()
    assert order(corpus, new) == ["가가", "나나", "다다", "라라", "마마"]
    assert order(corpus, new, "title") == ["마마", "가가", "나나", "다다", "라라"]
    assert order(corpus, new, "heading") == ["라라", "가가", "나나", "다다", "마마"]
    assert order(corpus, new, "bold") == ["나나", "가가", "다다", "라라", "마마"]
    assert order(corpus, new, "mentions") == ["다다", "나나", "가가", "라라", "마마"]
    assert order(corpus, new, "title_or_heading") == ["라라", "마마", "가가", "나나", "다다"]
    assert order(corpus, new, "title_or_heading", "bold", "mentions") == ["라라", "마마", "나나", "다다", "가가"]
    assert order(corpus, new, "title_or_heading", "mentions") == ["라라", "마마", "다다", "나나", "가가"]
    assert order(corpus, new, "mentions", "title") == ["다다", "나나", "마마", "가가", "라라"]          # 목록의 앞쪽 값이 먼저다


def test_rank_current_goes_before_score_and_old_mentions():
    old, new, corpus = rank_world()
    heavy = note("old", "b", 1, old["title"], "가가. 나나. 다다. 다다. 다다. 라라. 마마.", ["가가", "나나", "다다", "라라", "마마"])   # 예전 노트의 언급 수는 기존 정렬 키다
    c2 = C.Corpus([heavy, new])
    assert order(c2, new) == ["다다", "가가", "나나", "라라", "마마"]
    assert order(c2, new, "bold") == ["나나", "다다", "가가", "라라", "마마"]                                      # 비중이 앞서고, 같으면 기존 키
    assert order(c2, new, "title") == ["마마", "다다", "가가", "나나", "라라"]


def test_rank_current_features_and_trace():
    old, new, corpus = rank_world()
    got = {m["key"]: m["features"]["current"] for m in C.marks(new, corpus, config(rank={"current": ["mentions"]}, max_marks=9))}
    assert got["나나"] == {"title": False, "heading": False, "bold": True, "mentions": 2}
    assert got["라라"] == {"title": False, "heading": True, "bold": False, "mentions": 1}
    assert got["마마"] == {"title": True, "heading": False, "bold": False, "mentions": 1}
    assert got["다다"] == {"title": False, "heading": False, "bold": False, "mentions": 3}
    trace = []
    C.marks(new, corpus, config(rank={"current": ["mentions"]}, max_marks=2), trace=trace)
    capped = [e for e in trace if e["reason"] == "capped"]
    assert [e["key"] for e in capped] == ["가가", "라라", "마마"] and capped[0]["current"]["mentions"] == 1
    trace = []
    C.marks(new, corpus, config(max_marks=2), trace=trace)
    assert [e for e in trace if e["reason"] == "capped"][0] == {"noteId": "new", "key": "다다", "reason": "capped"}      # 꺼져 있으면 사건 모양도 그대로


def test_rank_current_empty_list_keeps_the_result_exactly():
    old, new, corpus = rank_world()
    for kw in ({}, {"rank": {"current": []}}):
        got = C.marks(new, corpus, config(max_marks=3, **kw))
        assert [m["key"] for m in got] == ["가가", "나나", "다다"]
        assert all("current" not in m["features"] for m in got)
    assert C.marks(new, corpus, config(max_marks=3)) == C.marks(new, corpus, config(max_marks=3, rank={"current": []}))
    from experiments.reminder import parity                                        # 고정 입력에서도 빈 목록은 rank 항목이 없는 설정과 같다
    notes, cfg = parity.load()
    bare = {k: v for k, v in cfg.items() if k != "rank"}
    off = {**cfg, "rank": {"current": []}}
    for n in notes:
        got = C.marks(n, notes, bare)
        assert got == C.marks(n, notes, off) and all("current" not in m["features"] for m in got)
        assert C.marks(n, notes, {**off, "timing": {**cfg["timing"], "source": "created"}}) == got      # timing.source 는 결과에 쓰이지 않는다
    assert sum(len(C.marks(n, notes, bare)) for n in notes) > 0


def test_rank_current_and_timing_source_validation():
    for bad in (["제목"], ["mentions", "mentions"], "mentions", [["title"]]):
        with pytest.raises(ValueError):
            C.resolve_config({"rank": {"current": bad}})
    with pytest.raises(ValueError):
        C.resolve_config({"rank": {"cur": []}})
    for name in C.RANK_CURRENT:
        assert C.resolve_config({"rank": {"current": [name]}})["rank"]["current"] == [name]
    assert C.resolve_config({})["timing"] == {"window": 0, "source": "when"}
    for src in ("when", "term", "created"):
        assert C.resolve_config({"timing": {"source": src}})["timing"]["source"] == src
    with pytest.raises(ValueError):
        C.resolve_config({"timing": {"source": "updated"}})
    old, new, corpus = rank_world()
    assert C.marks(new, corpus, config(timing={"source": "created"})) == C.marks(new, corpus, config())              # 기준 모듈은 이 값을 쓰지 않는다


def test_candidates_are_the_uncapped_ordered_list():
    old, new, corpus = rank_world()
    cfg = config(rank={"current": ["mentions"]}, max_marks=2)
    cands = C.candidates(new, corpus, cfg)
    assert [m["key"] for m in cands] == ["다다", "나나", "가가", "라라", "마마"]
    assert C.marks(new, corpus, cfg) == cands[:2]
    assert C.candidates(old, corpus, cfg) == []


def test_compute_records_candidate_counts_before_the_cap():
    old, new, corpus = rank_world()
    one = note("one", "a", 6, "글", "가가를 쓴다.", ["가가"])
    corpus = C.Corpus([old, new, one])
    res = C.compute([new, one], corpus, C.resolve_config(config(max_marks=2)))
    assert res["candidates"] == {"new": 5, "one": 1}
    assert len(res["marks"]["new"]) == 2 and len(res["marks"]["one"]) == 1
    assert res["stats"]["candidates"] == 6 and res["stats"]["notes_over_cap"] == 1 and res["stats"]["marks"] == 3
    assert {"notes", "positive_denominator", "notes_with_marks", "quantity", "marks"} <= set(res["stats"])        # 기존 키는 그대로
    assert C.compute([old], corpus, C.resolve_config(config()))["candidates"] == {}


def test_heading_texts():
    body = "# 큰 제목\n본문 첫 줄이다.\n  ## **작은** 제목  \n| # 표 줄 | x |\n- # 목록 안\n#해시만\n"
    assert C.heading_texts(body) == ["큰 제목", "**작은** 제목", "목록 안"]
    assert C.heading_texts("제목 없음\n") == []


def test_rank_configs_are_r1_with_only_the_rank_changed():
    from reminder_util import CONFIGS
    r1 = json.loads((CONFIGS / "r1.json").read_text(encoding="utf-8"))
    want = {"o-mentions": ["mentions"], "o-heading": ["title_or_heading"], "o-combined": ["title_or_heading", "bold", "mentions"],
            "o-heading-mentions": ["title_or_heading", "mentions"]}
    for name, current in want.items():
        raw = json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8"))
        assert raw["name"] == name and "\n" not in raw["description"] and raw["description"]
        assert raw["rank"] == {"current": current}
        assert {k: v for k, v in raw.items() if k not in ("name", "description", "rank")} == {k: v for k, v in r1.items() if k not in ("name", "description")}
        assert C.resolve_config(raw)["rank"]["current"] == current
