import json
import types

from experiments.ocr import engines, report


def test_e4_rows_keep_providers_apart(tmp_path):
    rows = [("anthropic", "m1", "u1", 3000, 200, 5.0), ("anthropic", "m1", "u2", 3200, 250, 6.0),
            ("openai", "m2", "u1", 2000, 100, 3.0), ("openai", "m2", "u2", 2200, 120, 130.0)]
    with open(tmp_path / "calls.jsonl", "w") as f:
        for p, m, u, i, o, s in rows:
            f.write(json.dumps({"provider": p, "model": m, "unit": u, "cfg": {"dpi": 150}, "ok": True, "tokens_in": i,
                                "tokens_out": o, "seconds": s, "over_limit": s > 120, "page_call": True}) + "\n")
        f.write(json.dumps({"provider": "anthropic", "image_call": True, "ok": True, "seconds": 1}) + "\n")  # 쪽 단위가 아닌 기록은 센다지 않는다
    out = {r["provider"]: r for r in report.e4_rows(tmp_path / "calls.jsonl")}
    assert out["anthropic"]["in_median"] == 3100 and out["anthropic"]["in_max"] == 3200
    assert out["openai"]["in_median"] == 2100 and out["openai"]["over_120s"] == 1
    assert out["anthropic"]["pages"] == 2 and out["anthropic"]["cfg"] == "None/150/전체"


def test_google_thinking_level_follows_effort():
    class Level(dict):
        pass
    types_ = types.SimpleNamespace(
        ThinkingLevel={"LOW": "L", "MEDIUM": "M", "HIGH": "H"},
        ThinkingConfig=lambda thinking_level: ("cfg", thinking_level))
    assert engines._google_thinking(types_, "medium") == ("cfg", "M")
