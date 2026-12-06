"""LLM 판정 스크립트: 가짜 LLM 으로 항목 만들기·순서 뒤바꿈·집계·함정·invalid 를 확인한다. 네트워크는 쓰지 않는다."""

import json
from types import SimpleNamespace

import pytest

from experiments.analogy import judge as J
from experiments.analogy.llm import Result

INSTR = "두 문단을 비교해 JSON 으로 답해라.\n{{ITEM}}\n끝."


def seg(path, line, text, subject="s", heading=("H",)):
    return {"subject": subject, "path": path, "heading_path": list(heading), "start_line": line, "end_line": line + 1,
            "text": text, "embedded": True}


def item(i, a="문단A", b="문단B"):
    return {"item_id": i, "a": {"subject": "s1", "heading_path": ["x"], "text": a},
            "b": {"subject": "s2", "heading_path": ["y"], "text": b}}


class FakeLLM:
    """provider 와 prompt 로 답을 정한다. rule(provider, prompt) -> dict | str | None(오류)."""
    def __init__(self, rule):
        self.rule, self.jobs = rule, []

    def map(self, jobs):
        self.jobs.extend(jobs)
        out = []
        for provider, prompt, tag in jobs:
            v = self.rule(provider, prompt)
            if v is None:
                out.append(Result(error="boom"))
            elif isinstance(v, str):
                out.append(Result(text=v, json=None))
            else:
                out.append(Result(text=json.dumps(v), json=v))
        return out


PASS = {"same_structure": True, "helps_understanding": True, "reason": "ok"}
FAIL = {"same_structure": False, "helps_understanding": True, "reason": "no"}


def test_build_items_has_only_paragraph_fields(tmp_path):
    root = tmp_path
    (root / "a.md").write_text("# H\n본문 한 줄\n둘째\n", encoding="utf-8")
    (root / "b.md").write_text("# H\n다른 본문\n둘째\n", encoding="utf-8")
    segs = [seg("a.md", 1, "본문 한 줄", "s1"), seg("b.md", 1, "다른 본문", "s2")]
    pairs = [{"id": "g1", "a": {"path": "a.md", "line": 2, "quote": "본문"}, "b": {"path": "b.md", "line": 2},
              "idea": "비밀 설명", "mapping": [1], "kind": "trap", "lexical_overlap": "low", "confidence": "high"},
             {"id": "g2", "a": {"path": "a.md", "line": 99}, "b": {"path": "b.md", "line": 2}}]
    warnings = []
    items = J.build_items(pairs, segs, root, "gold", warnings)
    assert [i["item_id"] for i in items] == ["gold-g1"]
    assert any("g2" in w for w in warnings)
    assert set(items[0]) == {"item_id", "a", "b"}
    assert set(items[0]["a"]) == {"subject", "heading_path", "text"}
    blob = json.dumps(items, ensure_ascii=False)
    for leak in ("비밀 설명", "lexical", "confidence", "mapping"):
        assert leak not in blob


def test_swap_is_deterministic_and_mixed():
    ids = [f"gold-{i}" for i in range(200)]
    flips = [J.swapped(i) for i in ids]
    assert flips == [J.swapped(i) for i in ids]
    assert 60 < sum(flips) < 140


def test_pair_prompt_has_no_ids_or_trap_hints_and_swaps():
    items = [item("trap-random-1", "AAA", "BBB"), item("gold-7", "CCC", "DDD")]
    llm = FakeLLM(lambda p, pr: PASS)
    J.run_pairs(items, INSTR, llm)
    prompts = {pr for _, pr, _ in llm.jobs}
    assert len(llm.jobs) == 4
    for pr in prompts:
        assert "trap" not in pr and "random" not in pr and "gold" not in pr and "item_id" not in pr
        assert pr.startswith("두 문단을 비교해") and pr.endswith("끝.") and "{{ITEM}}" not in pr
    first = next(pr for _, pr, _ in llm.jobs if "AAA" in pr)
    a_first = first.index("AAA") < first.index("BBB")
    assert a_first == (not J.swapped("trap-random-1"))
    assert {t for _, _, t in llm.jobs} == {"judge-pair"}
    assert {p for p, _, _ in llm.jobs} == {"google", "openai"}


def test_fill_requires_placeholder():
    with pytest.raises(ValueError):
        J.fill("자리 없음", {})


def test_pair_pass_rules_and_summary():
    items = [item("gold-1"), item("gold-2"), item("gold-3")]
    verdicts = {"gold-1": (PASS, PASS), "gold-2": (PASS, FAIL), "gold-3": (FAIL, FAIL)}
    # 항목을 prompt 의 본문으로 구분한다
    items[0]["a"]["text"], items[1]["a"]["text"], items[2]["a"]["text"] = "T1", "T2", "T3"

    def rule(provider, prompt):
        k = "gold-1" if "T1" in prompt else "gold-2" if "T2" in prompt else "gold-3"
        return verdicts[k][0 if provider == "google" else 1]
    rows, merged, summary, _ = J.run_pairs(items, INSTR, FakeLLM(rule))
    assert [m["pass"] for m in merged] == [True, False, False]
    g = summary["by_prefix"]["gold"]
    assert (g["items"], g["pass_google"], g["pass_openai"], g["pass_both"]) == (3, 2, 1, 1)
    assert summary["agreement"] == pytest.approx(2 / 3)
    assert summary["trap_check"] == "n/a" and summary["traps"]["n"] == 0
    assert rows["google"][0]["item_id"] == "gold-1" and "swapped" in rows["google"][0]


def test_invalid_counts_as_not_pass_and_is_counted():
    items = [item("gold-1"), item("gold-2")]
    items[0]["a"]["text"], items[1]["a"]["text"] = "T1", "T2"

    def rule(provider, prompt):
        if provider == "google":
            return "JSON 아님" if "T1" in prompt else {"same_structure": "yes", "helps_understanding": True}
        return PASS if "T1" in prompt else None
    _, merged, summary, per = J.run_pairs(items, INSTR, FakeLLM(rule))
    assert [m["pass"] for m in merged] == [False, False]
    assert summary["by_prefix"]["gold"]["invalid_google"] == 2
    assert summary["by_prefix"]["gold"]["invalid_openai"] == 1
    assert per["openai"][1]["status"] == "invalid" and "boom" in per["openai"][1]["reason"]


def test_trap_rates_by_kind_and_check():
    items = [item(f"trap-random-{i}") for i in range(10)] + [item(f"trap-lexical-{i}") for i in range(10)]
    for i, it in enumerate(items):
        it["a"]["text"] = f"T{i:02d}"
    leak = {"T00", "T01", "T12"}                 # google 이 T00 T01 T12 를 통과시킨다. openai 는 T12 만

    def rule(provider, prompt):
        hit = any(t in prompt for t in leak)
        if provider == "google":
            return PASS if hit else FAIL
        return PASS if "T12" in prompt else FAIL
    _, merged, summary, _ = J.run_pairs(items, INSTR, FakeLLM(rule))
    t = summary["traps"]
    assert t["n"] == 20
    assert t["filtered_google"] == pytest.approx(17 / 20) and t["filtered_openai"] == pytest.approx(19 / 20)
    assert t["filtered_combined"] == pytest.approx(19 / 20)      # 둘 다 통과시킨 것은 T12 하나뿐
    assert t["by_kind"]["random"]["n"] == 10 and t["by_kind"]["lexical"]["n"] == 10
    assert t["by_kind"]["random"]["filtered_google"] == pytest.approx(0.8)
    assert t["by_kind"]["lexical"]["filtered_google"] == pytest.approx(0.9)
    assert summary["trap_check"] == "fail"           # google 0.85 < 0.9


def test_trap_check_pass_when_all_filtered():
    items = [item(f"trap-random-{i}") for i in range(4)]
    _, _, summary, _ = J.run_pairs(items, INSTR, FakeLLM(lambda p, pr: FAIL))
    assert summary["trap_check"] == "pass" and summary["traps"]["filtered_combined"] == 1.0


# ---------------------------------------------------------------- cards

def card(i, btext):
    return {"card_id": i, "a": {"subject": "s", "heading_path": ["h"], "text": f"A-{i}"},
            "b": {"subject": "s2", "heading_path": ["h"], "text": btext},
            "card": {"idea": f"idea-{i}", "mapping": [{"a_item": "x", "b_item": "y", "a_evidence": "e", "b_evidence": "f"}],
                     "difference": "d"}}


CPASS = {"mapping_grounded": True, "difference_correct": True, "analogy_sound": True, "reason": "ok"}


def test_shuffle_traps_deterministic_and_swap_b_only():
    cards = [card(f"c{i}", f"B{i}") for i in range(10)]
    t1, t2 = J.shuffle_traps(cards, 4), J.shuffle_traps(cards, 4)
    assert t1 == t2 and len(t1) == 4
    for t in t1:
        orig = next(c for c in cards if t["card_id"] == f"trap-shuffle-{c['card_id']}")
        assert t["card"] == orig["card"] and t["a"] == orig["a"] and t["b"] != orig["b"]
        assert any(t["b"] == c["b"] for c in cards)
    assert len({t["card_id"] for t in t1}) == 4
    assert len(J.shuffle_traps(cards, 50)) == 10


def test_shuffle_skips_when_no_other_b():
    cards = [card("c1", "same"), card("c2", "same")]
    w = []
    assert J.shuffle_traps(cards, 1, w) == [] and w


def test_card_judging_summary_and_prompt_has_no_trap_hint():
    cards = [card(f"c{i}", f"B{i}") for i in range(6)]

    def rule(provider, prompt):
        import re
        k = re.search(r'"text": "A-c(\d)"', prompt).group(1)
        if f'"text": "B{k}"' not in prompt:                  # 바꿔치기 함정: google 만 통과시킨다
            return CPASS if provider == "google" else {**CPASS, "mapping_grounded": False}
        if "idea-c1" in prompt:
            return {**CPASS, "analogy_sound": False}
        return CPASS
    llm = FakeLLM(rule)
    rows, merged, s, _ = J.run_cards(cards, INSTR, llm, n_traps=3)
    for _, pr, tag in llm.jobs:
        assert "trap" not in pr and "shuffle" not in pr and "card_id" not in pr and tag == "judge-card"
    assert s["cards"] == 6 and s["valid"] == 5 and s["precision"] == pytest.approx(5 / 6)
    assert s["pass_google"] == 5 and s["pass_openai"] == 5
    assert s["traps"]["n"] == 3
    # 함정 카드는 정밀도 분모에서 빠진다
    assert len(merged) == 9
    assert s["traps"]["filtered_google"] == pytest.approx(0.0) and s["traps"]["filtered_openai"] == pytest.approx(1.0)
    assert s["trap_check"] == "fail"


def test_card_trap_check_fail_below_threshold():
    cards = [card(f"c{i}", f"B{i}") for i in range(5)]
    _, _, s, _ = J.run_cards(cards, INSTR, FakeLLM(lambda p, pr: CPASS), n_traps=5)
    assert s["traps"]["filtered_google"] == 0.0 and s["trap_check"] == "fail"
    _, _, s2, _ = J.run_cards(cards, INSTR, FakeLLM(lambda p, pr: {**CPASS, "mapping_grounded": False}), n_traps=5)
    assert s2["traps"]["filtered_combined"] == 1.0 and s2["trap_check"] == "pass" and s2["valid"] == 0


def test_outputs_written(tmp_path):
    items = [item("gold-1"), item("trap-random-1")]
    rows, merged, summary, per = J.run_pairs(items, INSTR, FakeLLM(lambda p, pr: PASS))
    J.write_outputs(tmp_path / "o", per, merged, summary, rows)
    names = {p.name for p in (tmp_path / "o").iterdir()}
    assert names == {"verdicts-google.json", "verdicts-openai.json", "verdicts.json", "summary.json"}
    v = json.loads((tmp_path / "o" / "verdicts.json").read_text())
    assert v[0]["pass"] is True and set(v[0]) == {"item_id", "google", "openai", "pass"}
