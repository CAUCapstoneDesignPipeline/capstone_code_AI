"""비슷한 개념 추천의 문단 분할: 계약의 예시, 코드 펜스 안의 '#', 제목 없는 노트, 한도를 넘는 블록과 한 줄, 80자 미만, 긴 제목, UTF-16 위치,
표 구분선·frontmatter·닫는 '#' 판정, 아주 긴 줄에서도 바로 끝나는가."""

import re
import time

import pytest

from app.services.analogy.segment import _TABLE_SEP, EMBED_LIMIT, MIN_CHARS, clean_line, heading, nonspace, segment_note

L80 = "가" * 85                                     # 공백을 뺀 글자가 80자를 넘는 한 줄
EXAMPLE = ("# 이더넷 🧵\n\n## 프레임 길이 상한\n\n"
           "여러 노드가 버스 하나를 함께 쓴다. 먼저 전송을 시작한 노드가 계속 보내면 다른 노드는 버스를 쓰지 못한다.\n"
           "그래서 프레임 길이를 1500바이트로 제한하고, 프레임 하나를 보낸 뒤에는 모든 노드가 다시 경쟁한다.\n")


def u16(s: str, start: int, end: int) -> str:
    return s.encode("utf-16-le")[2 * start:2 * end].decode("utf-16-le")


def check_invariants(body: str, seg):
    """모든 노트에서 지켜져야 하는 것: quote 는 UTF-16 구간의 원문 그대로, 구간은 줄 단위이고 겹치지 않으며 순서대로, 한도를 지킨다."""
    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    prev_end = -1
    for p in seg.paragraphs:
        assert u16(body, p.start_offset, p.end_offset) == p.quote
        assert p.start_offset > prev_end and p.start_offset < p.end_offset
        prev_end = p.end_offset
        assert p.quote == p.quote.strip("\r\n") and p.quote.split("\n")[-1].strip()      # 끝의 줄바꿈 문자도 빈 줄도 넣지 않는다
        assert 1 <= p.start_line <= p.end_line <= len(lines)
        assert "\n".join(lines[p.start_line - 1:p.end_line]) == p.quote.replace("\r\n", "\n").replace("\r", "\n")
        assert len(p.embedding_text) <= EMBED_LIMIT and len(p.text) <= EMBED_LIMIT
        assert p.char_count == nonspace(p.text) >= MIN_CHARS
        head = " > ".join(p.heading_path)[:200]
        assert p.embedding_text == (f"{head}\n{p.text}" if head else p.text)
        assert 0 <= p.part < p.parts and len(p.heading_path) <= 6 and all(0 < len(h) <= 200 for h in p.heading_path)
    return seg


def test_contract_example():
    seg = check_invariants(EXAMPLE, segment_note(EXAMPLE))
    assert len(seg.paragraphs) == 1 and (seg.short, seg.empty) == (0, 1)             # "# 이더넷" 은 제목만 있다
    p = seg.paragraphs[0]
    assert p.heading_path == ("이더넷 🧵", "프레임 길이 상한") and (p.heading_occurrence, p.part, p.parts) == (0, 0, 1)
    assert (p.start_offset, p.end_offset, p.start_line, p.end_line, p.char_count) == (10, 143, 3, 6, 90)   # 이모지가 UTF-16 으로 두 칸
    assert p.quote.startswith("## 프레임 길이 상한\n\n여러") and p.quote.endswith("다시 경쟁한다.")
    assert p.text.startswith("여러 노드가") and p.embedding_text.startswith("이더넷 🧵 > 프레임 길이 상한\n여러")


def test_same_body_same_result():
    assert segment_note(EXAMPLE) == segment_note(EXAMPLE)


def test_hash_inside_code_fences_is_not_a_heading():
    body = f"# 제목\n\n{L80}\n\n```python\n# 주석이다\n## 이것도\nprint('x')\n```\n\n~~~\n# 물결 펜스 안\n~~~\n\n끝 {L80}\n"
    seg = check_invariants(body, segment_note(body))
    assert all(p.heading_path == ("제목",) for p in seg.paragraphs)
    assert "주석이다" in seg.paragraphs[0].text and "물결 펜스 안" in seg.paragraphs[0].text      # 코드 줄은 본문이다 (펜스 줄만 뺀다)
    assert "```" not in seg.paragraphs[0].text and "~~~" not in seg.paragraphs[0].text
    assert seg.empty == 0 and len(seg.paragraphs) == 1


def test_an_unclosed_fence_runs_to_the_end_of_the_note():
    body = f"# 제목\n\n{L80}\n\n```\n# 안 닫힌 펜스\n## 아직 코드\n{L80}\n"
    seg = check_invariants(body, segment_note(body))
    assert [p.heading_path for p in seg.paragraphs] == [("제목",)]


def test_note_without_headings_is_one_paragraph_with_an_empty_path():
    body = f"{L80}\n둘째 줄\n"
    seg = check_invariants(body, segment_note(body))
    assert len(seg.paragraphs) == 1
    p = seg.paragraphs[0]
    assert p.heading_path == () and p.embedding_text == p.text and (p.start_offset, p.start_line) == (0, 1)
    assert (seg.short, seg.empty) == (0, 0)


def test_blank_start_and_front_matter_are_not_part_of_the_first_paragraph():
    body = f"---\ntitle: 노트\ntags: [a]\n---\n\n\n{L80}\n"
    seg = check_invariants(body, segment_note(body))
    p, = seg.paragraphs
    assert p.heading_path == () and p.start_line == 7 and p.quote == L80 and "title" not in p.text
    fm = f"---\ntitle: x\n---\n# 제목\n\n{L80}\n"                    # frontmatter 안의 줄은 제목 후보도 본문도 아니다
    assert [q.heading_path for q in segment_note(fm).paragraphs] == [("제목",)]


def test_empty_note_and_note_with_only_headings():
    assert segment_note("") == segment_note("\n\n") and not segment_note("").paragraphs
    seg = segment_note("# 하나\n\n## 둘\n\n### 셋\n")
    assert not seg.paragraphs and (seg.short, seg.empty) == (0, 3)


def test_paragraphs_with_fewer_than_80_characters_are_excluded_and_counted():
    short = "가" * 79
    body = f"# 짧다\n{short}\n\n# 공백이 많다\n{'가 ' * 79}\n\n# 길다\n{'가' * 80}\n"
    seg = check_invariants(body, segment_note(body))
    assert [p.heading_path for p in seg.paragraphs] == [("길다",)] and (seg.short, seg.empty) == (2, 0)
    assert nonspace("가 " * 79) == 79 and seg.paragraphs[0].char_count == 80                # 공백은 세지 않는다


def test_a_title_longer_than_200_characters_is_cut_and_the_path_line_is_cut_at_200():
    long_title = "긴" * 250
    body = f"# {long_title}\n\n{L80}\n"
    p, = check_invariants(body, segment_note(body)).paragraphs
    assert p.heading_path == ("긴" * 200,) and p.embedding_text == "긴" * 200 + "\n" + p.text
    deep = "".join(f"{'#' * (i + 1)} {chr(0xAC00 + i) * 90}\n" for i in range(3)) + f"\n{L80}\n"
    q, = check_invariants(deep, segment_note(deep)).paragraphs
    assert len(q.heading_path) == 3 and q.embedding_text.split("\n")[0] == " > ".join(q.heading_path)[:200]
    assert len(q.embedding_text.split("\n")[0]) == 200


def test_headings_that_clean_to_nothing_are_left_out_of_the_path():
    body = f"# 바깥\n\n## ![그림](a.png)\n\n### 안쪽\n\n{L80}\n"
    p, = check_invariants(body, segment_note(body)).paragraphs
    assert p.heading_path == ("바깥", "안쪽")


def test_cleaning_removes_images_links_html_urls_and_table_rules():
    body = (f"# 정리\n\n![그림](x.png) [링크 글자](https://a.b/c) <b>굵게</b> https://example.com/path {L80}\n"
            "| 이름 | 값 |\n|---|---|\n| a | b |\n")
    p, = check_invariants(body, segment_note(body)).paragraphs
    assert "링크 글자" in p.text and "굵게" in p.text and "x.png" not in p.text and "https" not in p.text and "<b>" not in p.text
    assert "|---|" not in p.text and "| a | b |" in p.text
    assert "x.png" in p.quote                                                          # quote 는 원문 그대로다


def test_a_block_over_the_limit_without_blank_lines_is_split_by_lines():
    line = "나" * 300
    body = "# 긴 덩어리\n" + "\n".join(line for _ in range(14)) + "\n"            # 줄 14개 = 4,213자, 빈 줄 없음
    seg = check_invariants(body, segment_note(body))
    limit = EMBED_LIMIT - len("긴 덩어리") - 1
    assert len(seg.paragraphs) == 3 and all(p.parts == 3 for p in seg.paragraphs) and [p.part for p in seg.paragraphs] == [0, 1, 2]
    assert all(len(p.text) <= limit for p in seg.paragraphs) and all(len(p.embedding_text) <= EMBED_LIMIT for p in seg.paragraphs)
    assert [p.start_line for p in seg.paragraphs] == [1, 8, 14] and seg.paragraphs[0].end_line == 7 and seg.paragraphs[-1].end_line == 15
    assert seg.paragraphs[0].quote.startswith("# 긴 덩어리\n")                       # 첫 조각만 제목 줄부터
    assert not seg.paragraphs[1].quote.startswith("#")


def test_long_sections_split_at_blank_lines_and_pieces_merge_up_to_the_limit():
    para = "다" * 700
    body = "# 구역\n" + "\n\n".join(para for _ in range(7)) + "\n"                # 700자 문단 7개 = 조각 하나에 두 개씩 (700+2+700 ≤ 1993)
    seg = check_invariants(body, segment_note(body))
    assert [p.text.count("\n\n") for p in seg.paragraphs] == [1, 1, 1, 0] and all(p.parts == 4 for p in seg.paragraphs)
    assert seg.paragraphs[0].heading_occurrence == 0 and (seg.short, seg.empty) == (0, 0)


def test_one_line_over_the_limit_is_one_piece_with_the_front_part_as_text():
    huge = "라" * 5000
    body = f"# 한 줄\n\n{L80}\n\n{huge}\n\n{L80}\n"
    seg = check_invariants(body, segment_note(body))
    limit = EMBED_LIMIT - len("한 줄") - 1
    cut = [p for p in seg.paragraphs if p.quote == huge]
    assert len(cut) == 1 and len(cut[0].text) == limit and cut[0].text == huge[:limit]       # text 는 앞부분만, 구간과 quote 는 줄 전체
    assert len(cut[0].embedding_text) == EMBED_LIMIT and u16(body, cut[0].start_offset, cut[0].end_offset) == huge
    assert len(seg.paragraphs) == 3 and cut[0].parts == 3                              # 줄 앞뒤의 문단은 따로 조각이다


def test_a_short_tail_is_not_merged_into_the_previous_piece_but_still_counts_as_a_part():
    para = "마" * 1995                                  # 한도 1,997자 (제목 "꼬리" 와 줄바꿈 몫을 뺀다) 에 꼬리가 들어갈 자리가 없다
    body = f"# 꼬리\n\n{para}\n\n짧은 꼬리\n"
    seg = check_invariants(body, segment_note(body))
    assert len(seg.paragraphs) == 1 and seg.paragraphs[0].parts == 2 and seg.short == 1
    assert "짧은 꼬리" not in seg.paragraphs[0].text and "짧은 꼬리" not in seg.paragraphs[0].quote


def test_heading_occurrence_counts_sections_with_the_same_path_including_excluded_ones():
    body = f"# 반복\n짧다\n\n# 반복\n{L80}\n\n# 반복\n{L80}가\n\n# 다른\n{L80}\n"
    seg = check_invariants(body, segment_note(body))
    assert [(p.heading_path, p.heading_occurrence) for p in seg.paragraphs] == [(("반복",), 1), (("반복",), 2), (("다른",), 0)]
    assert seg.short == 1                                                              # 첫 "반복" 은 80자 미만이라 빠졌지만 순번은 센다


def test_nested_headings_build_the_path_and_pop_on_a_shallower_heading():
    body = f"# A\n\n## B\n\n### C\n{L80}\n\n## D\n{L80}\n\n# E\n{L80}\n"
    paths = [p.heading_path for p in check_invariants(body, segment_note(body)).paragraphs]
    assert paths == [("A", "B", "C"), ("A", "D"), ("E",)]


def test_utf16_offsets_with_hangul_and_emoji_and_crlf():
    emoji = "😀" * 3
    body = f"서문 {emoji} {L80}\r\n\r\n# 제목 🧵\r\n\r\n본문 {emoji}입니다 {L80}\r\n마지막 줄 {emoji}\r\n"
    seg = check_invariants(body, segment_note(body))
    assert [p.heading_path for p in seg.paragraphs] == [(), ("제목 🧵",)]
    first, second = seg.paragraphs
    assert first.quote == f"서문 {emoji} {L80}" and first.start_offset == 0
    assert second.quote == f"# 제목 🧵\r\n\r\n본문 {emoji}입니다 {L80}\r\n마지막 줄 {emoji}"          # 줄바꿈은 원문 그대로, 끝의 줄바꿈은 뺀다
    py = body.index("# 제목")
    assert second.start_offset == len(body[:py].encode("utf-16-le")) // 2 > py                       # 이모지 때문에 코드 포인트 위치와 다르다
    assert second.start_line == 3 and second.end_line == 6 and second.text.count("\n") == 1


def test_lone_carriage_returns_and_separator_characters_in_a_line():
    body = f"# 제목\r{L80} 이 줄 안의 구분자\x0c도 줄이 아니다\r마지막\n"
    seg = check_invariants(body, segment_note(body))
    p, = seg.paragraphs
    assert p.start_line == 1 and p.end_line == 3 and " " in p.quote


def test_indented_fences_and_fences_in_lists_are_code():
    body = f"# 목록\n\n- 항목\n  ```\n  # 들여쓴 코드의 해시\n  ```\n\n{L80}\n"
    seg = check_invariants(body, segment_note(body))
    assert [p.heading_path for p in seg.paragraphs] == [("목록",)]


def test_every_piece_is_inside_the_note_in_a_large_mixed_note():
    parts = []
    for i in range(30):
        parts.append(f"{'#' * (1 + i % 3)} 제목 {i} 🧵\n\n" + "\n".join(f"{i}번 구역의 {j}번째 줄 " + "가" * 120 for j in range(1 + i % 9)) + "\n")
    body = "\n".join(parts)
    seg = check_invariants(body, segment_note(body))
    assert len(seg.paragraphs) > 20 and len(seg.paragraphs) <= 400


def test_the_cleaned_text_is_nfc_even_when_removing_markup_joins_jamo():
    import unicodedata
    body = f"# 제목\n\n\u1100<br>\u1161{L80}\n"                       # 본문은 NFC 지만 태그를 지우면 \u1100\u1161 이 이어져 '가' 로 합쳐진다
    assert unicodedata.normalize("NFC", body) == body
    p, = check_invariants(body, segment_note(body)).paragraphs
    assert unicodedata.normalize("NFC", p.text) == p.text and p.text.startswith("가") and "<br>" in p.quote


# ---------------------------------------------------------------- 표 구분선

OLD_TABLE_SEP = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|?)+\s*$")       # 고치기 전의 식. 짧은 줄에서만 쓴다 (긴 줄에서는 지수 시간이 걸린다)
TABLE_RULES = ["---", "|---|", "| --- | --- |", "|:---|---:|:---:|", "--- | ---", "  | ---- | ----- |  ", ":---", "---:", "|---", "---|", "\t|\t---\t|\t---\t|",
               "--- ---", "---:---", "---::---", "| --- --- |", "------", "---|---", "\u00a0---\u00a0|\u3000---", "---  :---:  ---"]
NOT_TABLE_RULES = ["", " ", "--", "| -- |", "- - -", "***", "___", "---> 다음", "--- a", "| --- | x |", "||---", "---||---", "|| --- |", "---| |---", "---:::---", ": ---", "--- :",
                   "| :-: |", "--:--", "가---", "---가", "# ---", "--- # ---", "<!-- --- -->", "- ---", "+---+", "=== ==="]


@pytest.mark.parametrize("line", TABLE_RULES)
def test_table_rules_are_recognized(line):
    assert _TABLE_SEP.match(line) and OLD_TABLE_SEP.match(line) and clean_line(line) == ""


@pytest.mark.parametrize("line", NOT_TABLE_RULES)
def test_lines_that_are_not_table_rules(line):
    assert not _TABLE_SEP.match(line) and not OLD_TABLE_SEP.match(line)


def test_the_table_rule_judgement_is_the_same_as_before_on_every_short_line():
    """식을 바꿔도 표 구분선으로 보던 줄과 아니던 줄이 그대로다: 다섯 글자로 만든 길이 8 이하의 모든 줄."""
    import itertools
    for n in range(9):
        for t in itertools.product("-:| a", repeat=n):
            line = "".join(t)
            assert bool(_TABLE_SEP.match(line)) == bool(OLD_TABLE_SEP.match(line)), line


@pytest.mark.parametrize("line", ["-" * 200 + "> 다음", "| " + "--- | " * 200 + "x", "---   " * 5000 + "x", "---:" * 5000 + "x", " " * 20000 + "-" * 20000 + " " * 20000 + "x",
                                  "---: | :" * 5000 + "--"])
def test_a_long_run_of_hyphens_that_is_not_a_table_rule_ends_at_once(line):
    """고치기 전의 식은 하이픈 하나마다 약 1.5배 느려져 200개면 끝나지 않았다 (정규식이 도는 동안 서버 전체가 멈춘다)."""
    t0 = time.perf_counter()
    assert not _TABLE_SEP.match(line)
    body = f"# 제목\n\n{line}\n{L80}\n"
    seg = segment_note(body)
    assert time.perf_counter() - t0 < 0.5
    assert check_invariants(body, seg).paragraphs


@pytest.mark.parametrize("line", ["# a" + " " * 50000 + "x", "# " + "# " * 25000 + "x", "[" * 50000, "[a](" * 12500, "[a]" * 16000 + "(", "<a" * 25000, "</b " * 12000,
                                  "![" * 25000, "![a](" * 10000, "![a][" * 10000, "data:" * 10000])
def test_a_very_long_line_takes_time_in_proportion_to_its_length(line):
    """한 줄 5만 자에서 제목·링크·그림·HTML 정리가 줄 길이의 제곱만큼 걸리지 않는다 (고치기 전에는 수 초)."""
    t0 = time.perf_counter()
    seg = segment_note(f"# 제목\n\n{L80}\n{line}\n")
    assert time.perf_counter() - t0 < 0.5
    check_invariants(f"# 제목\n\n{L80}\n{line}\n", seg)


def test_cleaning_gives_the_same_text_as_the_regular_expressions_it_replaced():
    """링크·그림·HTML 태그를 한 번 훑어 지우는 함수가 예전 정규식과 같은 글을 낸다."""
    img = re.compile(r"!\[[^\]]*\]\([^)]*\)|!\[[^\]]*\]\[[^\]]*\]")
    link = re.compile(r"\[([^\]]*)\]\([^)]*\)")
    html = re.compile(r"</?[A-Za-z][^>\n]*>")

    def old(line):
        return html.sub("", link.sub(r"\1", img.sub("", line))).rstrip()

    import random
    rng = random.Random(3)
    tokens = ["[", "]", "(", ")", "![", "](", "][", "<", ">", "</", "/", "a", "Z", " ", "가", "!", "1", "x y"]
    for _ in range(20000):
        line = "".join(rng.choice(tokens) for _ in range(rng.randint(0, 14)))
        if not re.fullmatch(r"\s*\|?(?:\s*:?-{3,}:?\s*\|?)+\s*", old(line)):
            assert clean_line(line) == old(line), line
    assert clean_line("가 [링크 [안쪽](u) 와 ![그림][ref] <b>굵게</b> </i> < b> <1> a<b") == "가 링크 [안쪽 와  굵게  < b> <1> a<b"


# ---------------------------------------------------------------- frontmatter

def test_front_matter_needs_a_key_line():
    """첫 줄이 구분선이고 뒤에 구분선이 또 있어도, 그 사이에 'key:' 줄이 없으면 본문이다 (응답에서 사라지지 않는다)."""
    between = f"{L80}\n\n둘째 줄도 본문이다 {L80}"
    seg = segment_note(f"---\n{between}\n---\n\n# 제목\n\n{L80}\n")
    assert [p.heading_path for p in seg.paragraphs] == [(), ("제목",)]
    assert seg.paragraphs[0].text == between and (seg.paragraphs[0].start_line, seg.paragraphs[0].end_line) == (2, 5)
    check_invariants(f"---\n{between}\n---\n\n# 제목\n\n{L80}\n", seg)
    for fm in ("title: 노트", "tags:\n  - a\n  - b", "제목: 한글 키", "date created: 2026-01-01\naliases: []", "키만:"):
        seg = segment_note(f"---\n{fm}\n{L80}\n---\n# 제목\n\n{L80}\n")
        assert [(p.heading_path, p.start_line) for p in seg.paragraphs] == [(("제목",), fm.count("\n") + 5)], fm
    for body in ("여기서 중요한 점: 문장 안의 쌍점", "  들여쓴: 줄", "- 목록: 항목", "# 제목: 아님", "http://example.com/a", ": 값만"):
        seg = segment_note(f"---\n{body}\n{L80}\n---\n# 제목\n\n{L80}\n")
        assert len(seg.paragraphs) == 2 and L80 in seg.paragraphs[0].text and seg.paragraphs[0].start_line <= 3, body     # 구분선 사이의 줄이 본문으로 남는다


def test_a_short_block_between_two_rules_is_counted_as_excluded_not_lost():
    seg = segment_note(f"---\n짧은 본문\n---\n\n# 제목\n\n{L80}\n")
    assert [p.heading_path for p in seg.paragraphs] == [("제목",)] and seg.short == 1


# ---------------------------------------------------------------- 제목 줄

@pytest.mark.parametrize("line, want", [
    ("# C#", (1, "C#")), ("## F# 과 C#", (2, "F# 과 C#")), ("# 제목 #", (1, "제목")), ("### 제목 ###   ", (3, "제목")), ("# 제목 ##########", (1, "제목")),
    ("# 제목#", (1, "제목#")), ("# a # b", (1, "a # b")), ("# a # #", (1, "a #")), ("# #", (1, "")), ("#", (1, "")), ("###### ", (6, "")), ("#\t탭 뒤", (1, "탭 뒤")),
    ("   # 세 칸 들여쓰기", (1, "세 칸 들여쓰기")), ("    # 네 칸은 코드", None), ("#해시태그", None), ("####### 일곱", None), ("본문 # 아님", None), ("", None),
])
def test_heading_lines_and_closing_hashes(line, want):
    """닫는 '#' 은 앞에 공백이 있을 때만 닫는 표시다 (CommonMark). '# C#' 의 제목이 'C' 가 되지 않는다."""
    assert heading(line) == want


def test_a_title_that_ends_with_a_hash_keeps_it_in_the_path():
    seg = segment_note(f"# C#\n\n## 값 형식 ##\n\n{L80}\n")
    assert [p.heading_path for p in seg.paragraphs] == [("C#", "값 형식")] and seg.paragraphs[0].embedding_text.startswith("C# > 값 형식\n")
