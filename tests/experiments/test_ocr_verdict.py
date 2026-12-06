import json

from experiments.ocr import judge, verdict as v

OK = {"missing": False, "fabricated": False, "notes": ""}


def test_trap_caught_definition():
    assert v.trap_caught("swap", {"missing": True, "fabricated": False}) is False
    assert v.trap_caught("insert", {"missing": False, "fabricated": True}) is True
    assert v.trap_caught("delete", {"missing": True, "fabricated": False}) is True
    assert v.trap_caught("delete", {"error": "unparsable"}) is False


def test_judge_below_nine_in_ten_is_dropped_and_base_true_traps_are_skipped():
    hit = {"missing": False, "fabricated": True}
    rows = {"a": [("swap", hit)] * 18 + [("swap", OK)] * 2,
            "b": [("swap", hit)] * 17 + [("swap", OK)] * 3,
            "c": [("swap", hit, OK)] * 17 + [("swap", OK, {"fabricated": True})] * 3}   # 바탕이 true 인 3개는 뺀다
    r = v.judge_quality(rows)
    assert r["a"] == 0.9 and r["b"] == 0.85 and r["c"] == 1.0
    assert v.valid_judges(r) == ["a", "c"]


def test_own_company_judge_is_removed_and_two_must_agree():
    valid = list(v.JUDGES)
    assert v.usable_judges(valid, "anthropic") == ["gpt-6.2-sol", "gemini-4-neon"]
    ans = {"gpt-6.2-sol": OK, "gemini-4-neon": OK, "claude-opus-5.5": {"missing": True, "fabricated": True}}
    assert v.page_passes(ans, v.usable_judges(valid, "anthropic")) is True        # 같은 회사 판정은 무시
    assert v.page_passes(ans, v.usable_judges(valid, "openai")) is False
    assert v.page_passes({"gpt-6.2-sol": OK}, ["gpt-6.2-sol", "gemini-4-neon"]) is False


def test_evaluate_threshold_and_failure_kinds():
    per = {f"p{i}": {"gpt-6.2-sol": OK, "gemini-4-neon": OK} for i in range(6)}
    per["p0"]["gpt-6.2-sol"] = {"missing": True, "fabricated": False, "notes": ""}
    per["p1"]["gemini-4-neon"] = {"missing": True, "fabricated": True, "notes": ""}
    e = v.evaluate("anthropic", per, list(v.JUDGES))
    assert e["passed"] == 4 and e["meets"] is True
    assert e["failure_by_page"] == {"missing_only": 1, "both": 1}
    assert e["failure_by_judge"]["gpt-6.2-sol"] == {"missing_only": 1}
    per["p2"]["gpt-6.2-sol"] = {"missing": False, "fabricated": True, "notes": ""}
    assert v.evaluate("anthropic", per, list(v.JUDGES))["meets"] is False


def test_not_established_when_fewer_than_two_judges_usable():
    assert v.evaluate("anthropic", {"p": {}}, ["claude-opus-5.5", "gpt-6.2-sol"])["status"] == "판정 불성립"
    assert v.evaluate("openai", {"p": {}}, ["gpt-6.2-sol"])["status"] == "판정 불성립"
    assert v.evaluate("google", {"p": {}}, ["gpt-6.2-sol", "claude-opus-5.5"])["status"] == "판정됨"


def test_extract_json_and_schema_check():
    assert judge.extract_json('앞말 ```json\n{"a": 1}\n``` 뒷말') == {"a": 1}
    assert judge.extract_json("json 아님") is None
    sch = {"required": ["missing"], "properties": {"missing": {"type": "boolean"}, "k": {"enum": ["x"]}}}
    assert judge.conforms({"missing": True}, sch)
    assert not judge.conforms({"missing": "예"}, sch) and not judge.conforms({"k": "x"}, sch)


def test_delimiter_in_conversion_is_not_judged(tmp_path):
    md = tmp_path / "i.md"
    md.write_text("지시\n[[시작]]\n{{CONVERSION}}\n[[끝]]\n", encoding="utf-8")
    (tmp_path / "i.schema.json").write_text(json.dumps({"required": []}), encoding="utf-8")
    ins = judge.Instruction(md)
    assert ins.delimiters == ["[[시작]]", "[[끝]]"]
    assert ins.has_delimiter("본문\n[[끝]]\n더") and not ins.has_delimiter("본문")
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    assert judge.Judges(tmp_path).ask("gpt-6.2-sol", ins, img, "[[시작]]") == {"error": "separator"}
