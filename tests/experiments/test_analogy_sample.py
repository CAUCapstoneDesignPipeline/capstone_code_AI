"""비슷한 개념 검색 실험: 표본 파일 옵션."""

import json
from pathlib import Path
import unicodedata

import pytest

from experiments.analogy import check_sample, search, segment as S

BODY = "본문 내용이 충분히 길게 이어지는 문장이다 " * 6


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "cs"
    for rel in ("os/a.md", "os/b.md", "net/c.md", "net/d.md", "db/README.md"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# 제목\n{BODY}\n", encoding="utf-8")
    (root / "README.md").write_text("# 목차\n", encoding="utf-8")
    sample = {"status": "draft", "corpus_root": str(root),
              "notes": [{"path": "os/a.md", "subject": "os", "tier": "core_single", "structural_themes": 1, "themes": ["t01"], "chars": 10},
                        {"path": "net/c.md", "subject": "net", "tier": "core_single", "structural_themes": 1, "themes": ["t01"], "chars": 10},
                        {"path": "os/b.md", "subject": "os", "tier": "knowledge_only", "chars": 10}],
              "excluded": [{"path": "db/README.md", "subject": "db", "tier": "no_knowledge", "reason": "목차"},
                           {"path": "net/d.md", "subject": "net", "tier": "knowledge_only", "reason": "x"}],
              "themes": [{"id": "t01", "kind": "structural"}]}
    f = tmp_path / "my-sample.json"
    f.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    return root, f, sample


def test_tier_filter_and_subject_assignment(corpus):
    _, f, _ = corpus
    _, files = S.load_sample(f, ("core",))
    assert [(s, r) for s, r, _ in files] == [("net", "net/c.md"), ("os", "os/a.md")]
    _, files = S.load_sample(f, ("core", "knowledge_only"))
    assert [r for _, r, _ in files] == ["net/c.md", "net/d.md", "os/a.md", "os/b.md"]
    root, files = S.load_sample(f, ("core",))
    segs = S.build_all(root, files=files, log=lambda *_: None)
    assert {(s["subject"], s["path"]) for s in segs} == {("net", "net/c.md"), ("os", "os/a.md")}


def test_core_alias_and_new_tiers(corpus):
    _, f, sample = corpus
    assert S.expand_tiers(("core",)) == ("core_strong", "core_single", "core_repeat")
    assert S.expand_tiers(("core", "core_single", "knowledge_only")) == ("core_strong", "core_single", "core_repeat", "knowledge_only")
    _, a = S.load_sample(f, ("core",))
    _, b = S.load_sample(f, ("core_single",))
    assert [r for _, r, _ in a] == [r for _, r, _ in b] == ["net/c.md", "os/a.md"]
    _, none = S.load_sample(f, ("core_strong",))
    assert none == []
    _, ko = S.load_sample(f, ("core_repeat", "knowledge_only"))
    assert [r for _, r, _ in ko] == ["net/d.md", "os/b.md"]
    assert S.parse_tiers("core_strong,core_single") == ("core_strong", "core_single")
    assert S.sample_out_dir(f, S.parse_tiers("core_strong,core_single"), Path("o")) == Path("o") / "my-sample-core_strong+core_single"


def test_check_sample_tier_rules(corpus):
    _, _, sample = corpus
    sample["themes"].append({"id": "t02", "kind": "repeat"})
    sample["notes"][0]["themes"] = ["t01", "t02"]
    sample["notes"][0]["structural_themes"] = 2
    sample["notes"][1]["themes"] = ["t02"]
    problems, _ = check_sample.check(sample)
    joined = "\n".join(problems)
    assert "structural 테마 0개면 core_repeat 인데 tier 가 core_single" in joined
    assert "structural_themes 2 가 실제 개수 1" in joined
    sample["notes"][1]["themes"] = []
    assert any("테마가 없다" in p for p in check_sample.check(sample)[0])
    sample["notes"][1]["tier"] = "core"
    assert any("core_strong" in p and "아니다" in p for p in check_sample.check(sample)[0])
    assert "core_repeat" in check_sample.table(check_sample.check(sample)[1]).splitlines()[0]


def test_nfc_path_matches_nfd_on_disk(tmp_path):
    root = tmp_path / "cs"
    nfd = unicodedata.normalize("NFD", "운영체제")
    (root / nfd).mkdir(parents=True)
    (root / nfd / "a.md").write_text(f"# t\n{BODY}\n", encoding="utf-8")
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"corpus_root": str(root), "notes": [{"path": "운영체제/a.md", "subject": "운영체제", "tier": "core_repeat"}]}), encoding="utf-8")
    _, files = S.load_sample(f)
    assert files[0][2].is_file()


def test_unknown_tier_is_rejected(corpus):
    with pytest.raises(SystemExit):
        S.load_sample(corpus[1], ("core", "nope"))


def test_out_dir_separation(corpus, tmp_path):
    _, f, _ = corpus
    assert S.sample_out_dir(None, ("core",), tmp_path) == tmp_path
    assert S.sample_out_dir(f, ("core",), tmp_path) == tmp_path / "my-sample-core"
    assert S.sample_out_dir(f, ("core", "knowledge_only"), tmp_path) == tmp_path / "my-sample-core+knowledge_only"


def test_build_writes_only_into_sample_dir_and_other_subject_candidates(corpus, tmp_path, monkeypatch):
    root, f, _ = corpus
    base = tmp_path / "out"
    monkeypatch.setattr(search, "OUT", base)
    out = S.sample_out_dir(f, ("core",), base)
    r, files = S.load_sample(f)
    search.build("hash", False, out, r, files, {"sample": str(f)})
    assert (out / "segments.json").exists() and not (base / "segments.json").exists()
    segs = search.load_segments(out)
    vecs = search.load_vectors("hash", segs, out, r)
    cand = search.rank_candidates(segs, vecs, 0)
    assert cand and all(segs[i]["subject"] != segs[0]["subject"] for i, _ in cand)


def test_check_sample_ok_and_problems(corpus):
    root, f, sample = corpus
    problems, rows = check_sample.check(sample)
    assert problems == [] and len(rows) == 5
    assert check_sample.main([str(f)]) == 0
    (root / "os" / "new.md").write_text("x", encoding="utf-8")
    sample["notes"][0]["subject"] = "net"
    sample["notes"][1]["themes"] = ["t99"]
    problems, _ = check_sample.check(sample)
    joined = "\n".join(problems)
    assert "new.md" in joined and "최상위 폴더" in joined and "t99" in joined
    f.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    assert check_sample.main([str(f)]) == 1
