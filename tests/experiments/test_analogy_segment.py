"""비슷한 개념 검색 실험: 마크다운 문단 나누기."""

from experiments.analogy import segment as S


def seg(text, limit=S.MAX_CHARS, min_chars=10):
    return S.make_segments("과목", "a.md", text.split("\n"), limit, min_chars)


def test_headings_split_with_original_line_numbers_and_path():
    text = "# A\n첫 문단 내용이다 길게\n\n## B\n둘째 문단 내용이다\n둘째 이어서\n# C\n셋째 문단 내용이다"
    segs = seg(text)
    assert [(s["start_line"], s["end_line"]) for s in segs] == [(1, 3), (4, 6), (7, 8)]
    assert [s["heading_path"] for s in segs] == [["A"], ["A", "B"], ["C"]]
    lines = text.split("\n")
    assert "둘째 이어서" in lines[segs[1]["end_line"] - 1] and "둘째 이어서" in segs[1]["text"]


def test_hash_inside_code_fence_is_not_heading():
    text = "# 제목\n설명 문장이 여기 있다\n```bash\n# 주석이지 제목이 아니다\necho hi\n```\n끝 문장도 있다"
    segs = seg(text)
    assert len(segs) == 1 and segs[0]["start_line"] == 1 and segs[0]["end_line"] == 7
    assert "# 주석이지 제목이 아니다" in segs[0]["text"] and "```" not in segs[0]["text"]


def test_file_without_heading_is_one_segment():
    segs = seg("그냥 본문이다 제목은 없다\n\n둘째 단락이다 역시")
    assert len(segs) == 1 and segs[0]["heading_path"] == [] and (segs[0]["start_line"], segs[0]["end_line"]) == (1, 3)


def test_short_body_is_excluded_but_keeps_its_lines():
    segs = seg("# A\n짧다\n# B\n충분히 긴 본문이 여기에 있어야 한다 정말로 길게", min_chars=20)
    assert [s["embedded"] for s in segs] == [False, True]
    assert segs[0]["excluded_reason"] == "short" and (segs[0]["start_line"], segs[0]["end_line"]) == (1, 2)


def test_long_section_splits_on_blank_lines_and_ranges_tile():
    paras = [f"문단{i} " + "가나다라마 " * 20 for i in range(6)]
    text = "# 긴 글\n" + "\n\n".join(paras)
    lines = text.split("\n")
    segs = seg(text, limit=260)
    assert len(segs) > 1 and all(s["parts"] == len(segs) for s in segs)
    assert segs[0]["start_line"] == 1 and segs[-1]["end_line"] == len(lines)
    for a, b in zip(segs, segs[1:]):
        assert b["start_line"] == a["end_line"] + 1                      # 줄 범위가 빈틈 없이 이어진다
    for s in segs:
        assert len(s["text"]) <= 260 + 5
        assert all(p in "\n".join(lines[s["start_line"] - 1:s["end_line"]]) for p in s["text"].split("\n\n"))


def test_noise_removed_from_embedding_text():
    text = "# 그림\n본문 ![img](data:image/png;base64,AAAA) 링크 [글자](http://x.com/a) 끝 문장이다"
    t = seg(text)[0]["text"]
    assert "base64" not in t and "http" not in t and "글자" in t


def test_embed_text_prefixes_heading_path():
    s = seg("# A\n## B\n본문이 여기에 충분히 있다")[-1]
    assert S.embed_text(s).startswith("A > B\n")


def test_resplit_gives_smaller_pieces_within_range(tmp_path):
    body = "\n\n".join("줄" * 100 for _ in range(6))
    f = tmp_path / "a.md"
    f.write_text("# T\n" + body, encoding="utf-8")
    s = S.make_segments("과목", "a.md", S.read_lines(f), limit=10_000)[0]
    parts = S.resplit({**s, "id": "x"}, tmp_path, 250)
    assert len(parts) > 1 and parts[0]["start_line"] == s["start_line"] and parts[-1]["end_line"] == s["end_line"]
