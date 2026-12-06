from experiments.ocr import sample
from experiments.ocr.run_presence import split_e3, hand_pages


def fake_inventory(n_text=40, n_hw=14):
    inv = {}
    for i in range(n_text):
        pid = f"t{i}"
        inv[pid] = {"id": pid, "subject": f"s{i % 5}", "kind": "text", "handwriting_candidate": False,
                    "pages": [{"chars": 300 if j % 3 else 50} for j in range(12)]}
    for i in range(n_hw):
        pid = f"h{i}"
        inv[pid] = {"id": pid, "subject": f"s{i % 3}", "kind": "text", "handwriting_candidate": True,
                    "pages": [{"chars": 10} for _ in range(40)]}
    return inv


def test_same_seed_same_sample_and_different_seed_differs():
    inv = fake_inventory()
    assert sample.build(inv, 1) == sample.build(inv, 1)
    assert sample.build(inv, 1) != sample.build(inv, 2)


def test_e2_sets_do_not_share_pdfs_and_respect_limits():
    s = sample.build(fake_inventory(), 1)["e2"]
    assert len(s["tune"]) == 30 and len(s["confirm"]) == 30
    assert not ({x["pdf"] for x in s["tune"]} & {x["pdf"] for x in s["confirm"]})
    inv = fake_inventory()
    for x in s["tune"] + s["confirm"]:
        assert inv[x["pdf"]]["pages"][x["page"]]["chars"] >= 200
        assert not inv[x["pdf"]]["handwriting_candidate"]
    for name in s:
        per = {}
        for x in s[name]:
            per[x["pdf"]] = per.get(x["pdf"], 0) + 1
        assert max(per.values()) <= 2
        assert len({x["subject"] for x in s[name]}) == 5


def test_e3_candidates_capped_and_only_handwriting_pdfs():
    c = sample.build(fake_inventory(), 1)["e3"]["candidates"]
    assert len(c) == 120 and all(x["pdf"].startswith("h") for x in c)
    assert len({x["pdf"] for x in c}) == 14


def test_e3_split_is_pdf_disjoint_and_deterministic():
    pages = [{"pdf": f"h{i}", "page": j, "subject": "s"} for i in range(12) for j in range(8)]
    a, b = split_e3(pages, 1), split_e3(pages, 1)
    assert a == b
    assert not ({x["pdf"] for x in a["tune"]} & {x["pdf"] for x in a["confirm"]})
    assert len(a["tune"]) == 30 and len(a["confirm"]) == 30


def test_hand_pages_needs_two_votes():
    j = lambda v: {"handwriting": v, "amount": "some" if v else "none"}
    p = {"a": {"gpt-6.2-sol": j(True), "claude-opus-5.5": j(True), "gemini-4-neon": j(False)},
         "b": {"gpt-6.2-sol": j(True), "claude-opus-5.5": j(False), "gemini-4-neon": {"error": "x"}}}
    assert set(hand_pages(p)) == {"a"}
