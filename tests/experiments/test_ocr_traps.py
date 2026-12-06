from experiments.ocr import traps

SENT = "이 문장은 다른 강의에서 가져온 충분히 긴 온전한 문장이다 {}."


def pages():
    out = []
    for i in range(6):
        paras = [f"## 제목 {i}", f"첫 문단은 쪽 {i} 의 내용을 설명하는 충분히 긴 글이다 여러 항목을 차례로 길게 이어서 쓴다 번호 {i}.",
                 "![그림](x.png)", f"둘째 문단도 쪽 {i} 의 내용을 길게 풀어 쓴 글이다 여러 항목을 차례로 길게 이어서 쓴다 번호 {i}.", SENT.format(i)]
        out.append({"id": f"p{i}", "pdf": f"d{i // 2}", "subject": "s1" if i < 4 else "s2", "conversion": "\n\n".join(paras)})
    return out


def test_twenty_traps_balanced_and_deterministic():
    a = traps.make_traps(pages(), 1, 1)
    assert a == traps.make_traps(pages(), 1, 1)
    assert len(a) == 20
    counts = {k: sum(t["kind"] == k for t in a) for k in traps.KINDS}
    assert sorted(counts.values()) == [6, 7, 7]


def test_expectations_and_sources_come_from_other_pdfs():
    P = {p["id"]: p for p in pages()}
    for t in traps.make_traps(pages(), 3, 1):
        base = P[t["page"]]
        if t["kind"] == "delete":
            assert t["expect"] == {"missing": True} and len(t["conversion"]) < len(base["conversion"])
        else:
            assert t["expect"] == {"fabricated": True}
            assert P[t["source"]]["pdf"] != base["pdf"]
        if t["kind"] == "insert":
            assert P[t["source"]]["subject"] == base["subject"] or base["subject"] == "s2"
            assert t["conversion"] != base["conversion"] and len(t["conversion"]) > len(base["conversion"])


def test_delete_never_removes_figure_or_page_number_paragraph():
    p = [{"id": "a", "pdf": "d1", "subject": "s", "conversion": "![그림](x.png)\n\n12\n\n[읽지 못함: 손글씨]\n\n실제로 읽을 수 있는 긴 문단이다 이 문단만 지울 수 있다 정말로 그렇다 확실히 그렇다."}]
    t = traps._delete(p[0], p, __import__("random").Random(1))
    assert t["conversion"].count("\n\n") == 2 and "실제로" not in t["conversion"]
    assert not traps.substantive("![그림](x.png)") and not traps.substantive("12")
