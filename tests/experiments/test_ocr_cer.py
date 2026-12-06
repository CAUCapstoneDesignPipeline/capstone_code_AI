from experiments.ocr import cer


def test_normalize_strips_markdown_latex_and_folds_space():
    t = "# 제목\n\n- 항목 **굵게**\n| a | b |\n|---|---|\n$x^2$ 와 \\(y\\)\n```\ncode\n```"
    n = cer.normalize(t)
    assert "#" not in n and "*" not in n and "|" not in n and "$" not in n and "```" not in n
    assert n == "제목 항목 굵게 a b x^2 와 y code"


def test_normalize_nfc_ligature_bullet_and_case():
    assert cer.normalize("한") == "한"
    assert cer.normalize("ﬁnal • Item") == "final item"


def test_compare_identical_after_normalization_is_zero():
    r = cer.compare("• 첫째 줄\n둘째 줄", "- 첫째 줄 둘째 줄")
    assert r["cer"] == 0 and r["bag_cer"] == 0


def test_compare_counts_edits_and_bag_ignores_order():
    r = cer.compare("abcdef", "abcdxf")
    assert r["dist"] == 1 and abs(r["cer"] - 1 / 6) < 1e-9
    r = cer.compare("abcd", "dcba")
    assert r["bag_cer"] == 0 and r["cer"] > 0
    assert cer.compare("", "x")["cer"] is None


def test_edit_distance_fallback_matches(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_rf(name, *a, **k):
        if name.startswith("rapidfuzz"):
            raise ImportError
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_rf)
    assert cer.edit_distance("kitten", "sitting") == 3


def test_aggregate_reports_median_and_pooled():
    rows = [cer.compare("a" * 100, "a" * 100), cer.compare("b" * 100, "b" * 90), cer.compare("c" * 100, "c" * 100)]
    g = cer.aggregate(rows)
    assert g["median_cer"] == 0 and abs(g["pooled_cer"] - 10 / 300) < 1e-9
    assert g["pass"] is False          # 합산 기준을 넘는다
