"""비슷한 개념 추천 파이프라인(experiments/analogy/pipeline.py) 시험. 가짜 문단·벡터·가짜 LLM만 쓰고 모델·API 는 부르지 않는다."""
import json
from dataclasses import dataclass

import numpy as np
import pytest

from experiments.analogy import pipeline as P
from experiments.analogy import redesign as R
from experiments.analogy import search as S

PROMPT = "지시문\n## 입력\n{{INPUT}}"
TOKENS = {"select": (50, 5), "gen": (100, 20), "pick": (300, 10), "write": (200, 40)}
A_TEXT = "먼저 온 작업이 CPU 를 독점하지 못하게 time quantum 이 지나면 선점한다.   다음 작업에게 넘긴다."
D_TEXT = "먼저 잡은 노드가 회선을 독점하지 못하게 프레임 길이 상한을 둔다.\n상한에서 끊고 다시 경쟁한다."


def seg(i, subject, path, text="본문 " * 40, line=None, embedded=True, heading=("제목",), chars=None):
    line = line or i * 10 + 1
    return {"id": f"s{i:05d}", "subject": subject, "path": path, "heading_path": list(heading), "start_line": line,
            "end_line": line + 5, "text": text, "chars": chars if chars is not None else (100 if embedded else 10), "part": 0, "parts": 1,
            "embedded": embedded, "excluded_reason": None if embedded else "short"}


def world():
    segs = [seg(0, "A", "a.md", text=A_TEXT), seg(1, "B", "b.md", text="B1 " * 40), seg(2, "B", "b.md", text="B2 " * 40),
            seg(3, "B", "c.md", text="B3 " * 40), seg(4, "C", "d.md", text=D_TEXT), seg(5, "C", "d.md", embedded=False),
            seg(6, "A", "a2.md")]
    rows = S.embedded_rows(segs)
    v = {0: [1, 0, 0], 1: [0.8, 0.6, 0], 2: [0.9, 0.1, 0.3], 3: [0.5, 0.5, 0.5], 4: [0.1, 0.9, 0], 6: [0, 0, 1]}
    return segs, np.array([v[i] for i in rows], dtype=np.float32)


GOLD = [{"id": "p1", "lexical_overlap": "low", "a": {"path": "a.md", "line": 3, "subject": "A"}, "b": {"path": "d.md", "line": 41, "subject": "C"}}]
PID = {i: f"s{i:05d}" for i in range(7)}


@dataclass
class Res:
    text: str = ""
    json: object = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    error: object = None


class FakeLLM:
    """handler(tag, payload) -> dict | None(JSON 아님) | 예외. 호출 기록을 남긴다."""

    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def call(self, provider, prompt, tag=None, cache=True):
        assert provider == "anthropic"
        payload = json.loads(prompt.rsplit("\n", 1)[1])
        self.calls.append({"tag": tag, "payload": payload, "cache": cache, "prompt": prompt})
        out = self.handler(tag, payload)
        i, o = TOKENS[tag]
        if out is None:
            return Res(text="아님", json=None, input_tokens=i, output_tokens=o)
        return Res(text=json.dumps(out), json=out, input_tokens=i, output_tokens=o)

    def map(self, reqs):
        return [self.call(p, pr, tag=t) for p, pr, t in reqs]

    def of(self, tag):
        return [c for c in self.calls if c["tag"] == tag]


def embed_fn(texts):
    return np.array([[0.1, 0.9, 0.0] for _ in texts], dtype=np.float32)       # 생성 글은 s4 쪽을 가리킨다


def cfg_of(tmp_path, **over):
    paths = {}
    for n in ("select", "gen", "pick", "write"):
        p = tmp_path / f"{n}.md"
        p.write_text(PROMPT, encoding="utf-8")
        paths[n] = str(p)
    cfg = P.copy.deepcopy(P.DEFAULTS)
    cfg["select"]["prompt"], cfg["gen"]["prompt"], cfg["pick"]["prompt"], cfg["write"]["prompt"] = (paths[n] for n in ("select", "gen", "pick", "write"))
    for k, v in over.items():
        cfg[k].update(v)
    return cfg


def default_handler(pick=None, write=None, select=None):
    def h(tag, payload):
        if tag == "gen":
            return {"summary": "구조 요약", "analogs": [{"subject": "C", "text": "대응 설명"}]}
        if tag == "pick":
            ids = [c["cid"] for c in payload["candidates"]]
            return {"ranked": pick(payload) if pick else ids}
        if tag == "select":
            return {"queries": select(payload) if select else [p["pid"] for p in payload["paragraphs"]]}
        if tag == "write":
            return write(payload) if write else {"card": None}
    return h


def gold_first(pl):
    ids = [c["cid"] for c in pl["candidates"]]
    return sorted(ids, key=lambda c: c not in (PID[0], PID[4]))


def run_cand(tmp_path, cfg, handler, gold=GOLD, name="out"):
    segs, vecs = world()
    llm = FakeLLM(handler)
    summ, saved = P.run_candidates(cfg, segs, vecs, tmp_path, gold, llm, tmp_path / name, embed_fn, log=lambda *a: None)
    return summ, saved, llm


# ---------------------------------------------------------------- 순위·pick 입력

def test_rank_modes(tmp_path):
    segs, vecs = world()
    orders = {}
    for mode in ("orig", "gen", "fused"):
        cfg = cfg_of(tmp_path, rank={"mode": mode})
        pipe = P.Pipeline(cfg, segs, vecs, FakeLLM(default_handler()), P.CallLog(tmp_path / f"c-{mode}.jsonl"), embed_fn, log=lambda *a: None)
        store = {}
        pipe.run_queries([0], store)
        orders[mode] = store[0]["order"]
        assert store[0]["failure"] is None
    m0 = [si for si, _ in S.rank_candidates(segs, vecs, 0)]
    assert orders["orig"] == m0 == [2, 1, 3, 4]
    assert orders["gen"] == [4, 1, 3, 2]                       # 생성 글([0.1,0.9,0])과 가까운 순
    assert orders["fused"] == R.rrf_fuse(m0, orders["gen"])
    # orig 는 gen 호출을 건너뛴다
    llm = FakeLLM(default_handler())
    P.Pipeline(cfg_of(tmp_path, rank={"mode": "orig"}), segs, vecs, llm, P.CallLog(tmp_path / "x.jsonl"), embed_fn).run_queries([0], {})
    assert not llm.of("gen") and len(llm.of("pick")) == 1


def test_pick_input_has_no_rank_or_gold(tmp_path):
    cfg = cfg_of(tmp_path, pick={"top_n": 50, "cand_chars": 5})
    orders = {}
    for mode in ("orig", "gen"):
        cfg["rank"]["mode"] = mode
        _, _, llm = run_cand(tmp_path, cfg, default_handler(), name=f"o-{mode}")
        pk = llm.of("pick")[0]["payload"]
        assert set(pk) == {"query", "candidates"} and set(pk["query"]) == {"subject", "heading_path", "text"}
        assert all(set(c) == {"cid", "subject", "heading_path", "text"} for c in pk["candidates"])
        assert all(len(c["text"]) <= 5 for c in pk["candidates"])
        orders[mode] = [c["cid"] for c in pk["candidates"]]
        assert orders[mode] == sorted(orders[mode], key=lambda c: P.sha(c))          # 해시 순
        assert "target" not in json.dumps(pk) and "gold" not in json.dumps(pk)
    assert orders["orig"] == orders["gen"]                                           # 순위 방법이 달라도 후보 순서는 같다


# ---------------------------------------------------------------- 적중·실패 이유

def test_hit_and_pick_rank(tmp_path):
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 5})
    pick = lambda pl: [PID[4], PID[0], PID[1]]       # 질의에 없는 cid 는 입력 검사로 걸러진다
    summ, saved, _ = run_cand(tmp_path, cfg, default_handler(pick=pick))
    d = saved[0]["directions"]
    assert d["a->b"]["failure"] is None and d["a->b"]["pick_rank"] == 1 and d["a->b"]["rank"] == 4
    assert d["a->b"]["ranked"] == [PID[4], PID[1]]   # s0 은 과목이 같아 후보에 없던 cid 라 버린다
    assert d["b->a"]["failure"] is None and d["b->a"]["pick_rank"] == 1   # s4 는 질의 자신이라 버리고 [s0, s1]
    assert summ["primary_hit"] == 1.0 and summ["pick_rank"]["top1"] == 1.0 and summ["pick_rank"]["top3"] == 1.0
    assert summ["rank_hit"]["10"] == 1.0
    assert summ["by"]["lexical_overlap"]["low"]["hit"] == 1.0


def test_pick_dedup_and_cap(tmp_path):
    segs = [seg(0, "A", "a.md")] + [seg(i, "B", f"b{i}.md") for i in range(1, 15)]
    vecs = np.array([[1, 0]] + [[1, i / 20] for i in range(1, 15)], dtype=np.float32)
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 14})
    llm = FakeLLM(default_handler(pick=lambda pl: [c["cid"] for c in pl["candidates"]] * 2))
    pipe = P.Pipeline(cfg, segs, vecs, llm, P.CallLog(tmp_path / "c.jsonl"), embed_fn)
    store = {}
    pipe.run_queries([0], store)
    assert len(store[0]["ranked"]) == 10 and len(set(store[0]["ranked"])) == 10


def test_failure_reasons(tmp_path):
    # not_in_top_n: 기준 순위에서 목표가 4위인데 top_n=2
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 2})
    summ, saved, _ = run_cand(tmp_path, cfg, default_handler())
    assert saved[0]["directions"]["a->b"]["failure"] == "not_in_top_n"
    assert summ["fail_reasons"]["not_in_top_n"] >= 1 and summ["primary_hit"] < 1
    # not_picked: 상위 N 에는 있으나 pick 이 목표를 넣지 않음
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 5})
    summ, saved, _ = run_cand(tmp_path, cfg, default_handler(pick=lambda pl: [PID[1], PID[2]]), name="o2")
    assert saved[0]["directions"]["a->b"]["failure"] == "not_picked"
    assert summ["fail_reasons"]["not_picked"] == 2 and summ["fail_reasons"]["not_in_top_n"] == 0
    # not_selected: llm_note 가 정답 문단을 질의로 뽑지 않음
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, select={"mode": "llm_note", "max_per_note": 1})
    cfg["select"]["prompt"] = cfg["gen"]["prompt"]
    summ, saved, llm = run_cand(tmp_path, cfg, default_handler(select=lambda pl: ["없는pid"]), name="o3")
    assert {r["failure"] for r in saved[0]["directions"].values()} == {"not_selected"}
    assert summ["fail_reasons"]["not_selected"] == 2 and not llm.of("pick")
    sel = llm.of("select")[0]["payload"]
    assert set(sel) == {"subject", "note_title", "max", "paragraphs"} and sel["max"] == 1
    assert set(sel["paragraphs"][0]) == {"pid", "heading_path", "text"}
    # unmatched: 줄이 문단에 없음 / 임베딩 대상이 아님. 분모에는 들어간다
    gold = GOLD + [{"id": "p2", "a": {"path": "d.md", "line": 51, "subject": "C"}, "b": {"path": "a.md", "line": 3, "subject": "A"}}]
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 5})
    summ, _, _ = run_cand(tmp_path, cfg, default_handler(), gold=gold, name="o4")
    assert summ["n_directions"] == 4 and summ["fail_reasons"]["unmatched"] == 2 and summ["hits"] == 2 and summ["primary_hit"] == 0.5


def test_llm_note_select_truncates_and_filters(tmp_path):
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, select={"mode": "llm_note", "max_per_note": 1})
    cfg["select"]["prompt"] = cfg["gen"]["prompt"]
    segs = [seg(0, "A", "a.md"), seg(1, "A", "a.md", line=11), seg(2, "B", "b.md")]
    vecs = np.eye(3, dtype=np.float32)
    pipe = P.Pipeline(cfg, segs, vecs, FakeLLM(default_handler(select=lambda pl: ["x", "s00001", "s00000"])), P.CallLog(tmp_path / "c.jsonl"))
    store = {}
    pipe.select_notes(["a.md"], store)
    assert store["a.md"]["queries"] == [1]                                  # 없는 pid 는 버리고 최대 1개
    assert store["a.md"]["tokens"] == sum(TOKENS["select"])


# ---------------------------------------------------------------- 호출 실패·예산

def test_retry_once_without_cache_then_fail(tmp_path):
    state = {"n": 0}

    def handler(tag, payload):
        if tag == "gen":
            state["n"] += 1
            return None if state["n"] == 1 else {"summary": "s", "analogs": []}
        return default_handler()(tag, payload)

    cfg = cfg_of(tmp_path, rank={"mode": "fused"})
    _, _, llm = run_cand(tmp_path, cfg, handler)
    gens = llm.of("gen")
    assert len(gens) == 3 and gens[0]["cache"] is True and gens[2]["cache"] is False        # 실패한 질의만 cache=False 로 한 번 더
    summ, saved, _ = run_cand(tmp_path, cfg, lambda t, p: None if t == "gen" else default_handler()(t, p), name="o2")
    assert {r["failure"] for r in saved[0]["directions"].values()} == {"llm_failed"}
    assert summ["fail_reasons"]["llm_failed"] == 2                           # 멈추지 않고 실패로 기록


def test_a_retry_that_raises_is_recorded_as_a_failure_and_the_run_goes_on(tmp_path):
    """다시 시도한 호출이 LLMCallError 로 끝나도 회차가 멈추지 않는다. 토큰 상한을 넘은 것만 그대로 올라온다."""
    from experiments.analogy.llm import BudgetExceeded, LLMCallError

    class RetryRaises(FakeLLM):
        def __init__(self, handler, error):
            super().__init__(handler)
            self.error = error

        def call(self, provider, prompt, tag=None, cache=True):
            if not cache:
                self.calls.append({"tag": tag, "payload": None, "cache": cache, "prompt": prompt})
                raise self.error
            return super().call(provider, prompt, tag=tag, cache=cache)

    handler = lambda t, p: None if t == "gen" else default_handler()(t, p)
    segs, vecs = world()
    llm = RetryRaises(handler, LLMCallError("빈 응답 (stop=max_tokens)"))
    summ, saved = P.run_candidates(cfg_of(tmp_path), segs, vecs, tmp_path, GOLD, llm, tmp_path / "out", embed_fn, log=lambda *a: None)
    assert summ["fail_reasons"]["llm_failed"] == 2 and {r["failure"] for r in saved[0]["directions"].values()} == {"llm_failed"}
    assert [c["cache"] for c in llm.of("gen")] == [True, True, False, False]            # 두 질의 모두 한 번씩 다시 불렀다
    calls = [json.loads(x) for x in (tmp_path / "out" / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["ok"] for c in calls if c["stage"] == "gen"] == [False, False]
    with pytest.raises(BudgetExceeded):
        P.run_candidates(cfg_of(tmp_path), segs, vecs, tmp_path, GOLD, RetryRaises(handler, BudgetExceeded("상한")), tmp_path / "o2", embed_fn, log=lambda *a: None)


def test_budget_exceeded_propagates_and_saves(tmp_path, monkeypatch):
    class BudgetExceeded(Exception):
        pass

    monkeypatch.setattr(P, "CHUNK", 1)
    done = {"gen": 0}

    def handler(tag, payload):
        if tag == "gen":
            done["gen"] += 1
            if done["gen"] == 2:
                raise BudgetExceeded("예산")
        return default_handler()(tag, payload)

    segs, vecs = world()
    out = tmp_path / "out"
    with pytest.raises(BudgetExceeded):
        P.run_candidates(cfg_of(tmp_path), segs, vecs, tmp_path, GOLD, FakeLLM(handler), out, embed_fn, log=lambda *a: None)
    cand = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    assert cand["complete"] is False
    assert (out / "summary-candidates.json").exists() and (out / "calls.jsonl").exists()
    calls = [json.loads(x) for x in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 1 and calls[0]["stage"] == "gen"


def test_prompt_without_marker_is_error(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text("입력 자리가 없다", encoding="utf-8")
    with pytest.raises(P.ConfigError):
        P.read_prompt(str(bad))
    cfg = cfg_of(tmp_path)
    cfg["pick"]["prompt"] = str(bad)
    segs, vecs = world()
    with pytest.raises(SystemExit):
        P.run_candidates(cfg, segs, vecs, tmp_path, GOLD, FakeLLM(default_handler()), tmp_path / "o")


def test_config_and_index_summary(tmp_path):
    cfg = P.load_config(P.AI_ROOT / "experiments/analogy/configs/r0.json")
    assert cfg["rank"]["mode"] == "fused" and cfg["pick"]["top_n"] == 50 and cfg["index"]["mode"] == "raw"
    bad = tmp_path / "s.json"
    bad.write_text(json.dumps({"index": {"mode": "summary"}}), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="index.summary"):
        P.load_config(bad)


# ---------------------------------------------------------------- write 규칙 검사

def ev(a, b, ai="가", bi="나"):
    return {"a_item": ai, "b_item": bi, "a_evidence": a, "b_evidence": b}


def card_of(mapping, idea="독점 상한", diff="선점 방식이 다르다"):
    return {"idea": idea, "mapping": mapping, "difference": diff}


GOOD = [ev("time quantum 이 지나면 선점한다", "프레임 길이 상한을 둔다"), ev("CPU 를 독점하지 못하게", "회선을 독점하지 못하게")]


def test_check_card_rules():
    ok, why, dropped = P.check_card(card_of(GOOD), A_TEXT, D_TEXT)
    assert why is None and dropped == 0 and len(ok["mapping"]) == 2
    # 근거가 본문에 없는 항목은 제거되고, 남은 항목이 둘 미만이면 카드가 없다
    c, why, dropped = P.check_card(card_of(GOOD + [ev("본문에 없는 문장", "프레임 길이 상한을 둔다")]), A_TEXT, D_TEXT)
    assert why is None and dropped == 1 and len(c["mapping"]) == 2
    c, why, dropped = P.check_card(card_of([GOOD[0], ev("없는 문장", "상한에서 끊고")]), A_TEXT, D_TEXT)
    assert c is None and why == "too_few_items" and dropped == 1
    # b 쪽 근거만 틀려도 버린다
    c, why, _ = P.check_card(card_of([GOOD[0], ev("CPU 를 독점", "CPU 를 독점")]), A_TEXT, D_TEXT)
    assert c is None and why == "too_few_items"
    # 다른 점·발상이 비면 카드 없음
    assert P.check_card(card_of(GOOD, diff="  "), A_TEXT, D_TEXT)[1] == "empty_difference"
    assert P.check_card(card_of(GOOD, idea=""), A_TEXT, D_TEXT)[1] == "empty_idea"
    assert P.check_card(None, A_TEXT, D_TEXT)[1] == "llm_null"
    assert P.check_card({"idea": "x"}, A_TEXT, D_TEXT)[1] == "bad_format"
    # 공백·NFC 차이는 허용
    import unicodedata
    nfd = unicodedata.normalize("NFD", "먼저 온 작업이 CPU 를 독점하지 못하게")
    spaced = [ev("먼저  온\n작업이 CPU   를 독점하지 못하게", "먼저 잡은 노드가\n회선을 독점하지 못하게"), ev(nfd, "상한에서 끊고 다시 경쟁한다")]
    c, why, _ = P.check_card(card_of(spaced), A_TEXT, D_TEXT)
    assert why is None and len(c["mapping"]) == 2
    # 빈 근거는 통과하지 않는다
    assert P.check_card(card_of([ev("", "프레임"), GOOD[0]]), A_TEXT, D_TEXT)[1] == "too_few_items"


# ---------------------------------------------------------------- cards·함정

def write_handler(payload):
    if "독점" in payload["a"]["text"] and "상한" in payload["b"]["text"]:
        return {"card": card_of(GOOD)}
    return {"card": None}


def test_cards_traps_and_ids(tmp_path):
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 5}, write={"per_query": 2})
    handler = default_handler(pick=gold_first, write=write_handler)
    segs, vecs = world()
    out = tmp_path / "out"
    llm = FakeLLM(handler)
    P.run_candidates(cfg, segs, vecs, tmp_path, GOLD, llm, out, embed_fn, log=lambda *a: None)
    cand = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    traps = {"pairs": [{"id": "t1", "a": GOLD[0]["a"], "b": GOLD[0]["b"]},
                       {"id": "t2", "a": GOLD[0]["a"], "b": {"path": "b.md", "line": 11}},
                       {"id": "t3", "a": GOLD[0]["a"], "b": {"path": "없는.md", "line": 1}}]}
    summ = P.run_cards(cfg, segs, tmp_path, cand, llm, out, traps, log=lambda *a: None)
    cards = json.loads((out / "cards.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "cards-meta.json").read_text(encoding="utf-8"))
    dropped = json.loads((out / "cards-dropped.json").read_text(encoding="utf-8"))
    # 질의 s0 의 pick 위 2개(per_query=2) 중 s4 만 카드가 된다. 질의 s4 쪽은 a(D 문단)에 독점이 없어 카드 없음
    assert summ["write_calls"] == 4 and summ["cards"] == len(cards) == 1
    assert set(cards[0]) == {"card_id", "a", "b", "card"} and set(cards[0]["a"]) == {"subject", "heading_path", "text"}
    cid = cards[0]["card_id"]
    assert cid == P.card_id_of(PID[0], PID[4]) and len(cid) == 16
    assert meta[cid] == {"query_pid": PID[0], "cand_pid": PID[4], "pick_rank": 1, "dropped_items": 0, "is_gold_target": True}
    assert summ["cards_gold_target"] == 1 and summ["card_rate"] == 0.25
    assert {x["reason"] for x in dropped} == {"llm_null"} and len(dropped) == 3
    # 함정: t1 은 카드가 나오고(거르지 못함), t2 는 null. t3 은 문단을 못 찾아 센다
    tr = summ["trap"]
    assert tr["write_calls"] == 2 and tr["cards"] == 1 and tr["trap_refusal_rate"] == 0.5 and tr["unlocated"] == 1
    trap_cards = json.loads((out / "cards-traps.json").read_text(encoding="utf-8"))
    assert len(trap_cards) == 1 and cid not in [c["card_id"] for c in cards if c["card_id"] not in (cid,)]
    # card_id 는 문단 id 만의 함수 — 설정 이름·회차·정답 여부가 바뀌어도 같다
    cfg2 = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 5}, write={"per_query": 2})
    cfg2["name"] = "다른이름-R9"
    out2 = tmp_path / "out2"
    P.run_candidates(cfg2, segs, vecs, tmp_path, GOLD, FakeLLM(handler), out2, embed_fn, log=lambda *a: None)
    P.run_cards(cfg2, segs, tmp_path, json.loads((out2 / "candidates.json").read_text(encoding="utf-8")), FakeLLM(handler), out2, log=lambda *a: None)
    assert json.loads((out2 / "cards.json").read_text(encoding="utf-8"))[0]["card_id"] == cid
    assert P.sha(f"{PID[0]}|{PID[4]}")[:16] == cid
    for token in ("r0", "R9", "gold", "gen", "pick", "hit"):
        assert token not in cid
    # 함정 호출은 비용 평균에 들어가지 않는다
    calls = P.CallLog(out / "calls.jsonl")
    assert sum(1 for d in calls.recs.values() if d["stage"] == "write" and d.get("trap")) == 2
    assert calls.mean_tokens("write")[1] == sum(1 for d in calls.recs.values() if d["stage"] == "write" and not d.get("trap"))


def test_write_failure_and_dropped_items(tmp_path):
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 5}, write={"per_query": 1})
    mapping = GOOD + [ev("없는 근거", "프레임 길이 상한을 둔다")]
    segs, vecs = world()
    out = tmp_path / "out"
    P.run_candidates(cfg, segs, vecs, tmp_path, GOLD, FakeLLM(default_handler(pick=gold_first)), out, embed_fn, log=lambda *a: None)
    cand = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    summ = P.run_cards(cfg, segs, tmp_path, cand, FakeLLM(default_handler(write=lambda pl: {"card": card_of(mapping)} if "CPU" in pl["a"]["text"] else None)), out, log=lambda *a: None)
    meta = json.loads((out / "cards-meta.json").read_text(encoding="utf-8"))
    assert summ["cards"] == 1 and summ["llm_failed"] == 1 and summ["dropped_items_total"] == 1
    assert list(meta.values())[0]["dropped_items"] == 1 and summ["card_rate"] == 1.0   # 실패한 호출은 분모에서 뺀다


# ---------------------------------------------------------------- 비용

def test_cost_formula_and_full_notes(tmp_path):
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 5}, write={"per_query": 1, "per_note": 3})
    segs, vecs = world()
    out = tmp_path / "out"
    llm = FakeLLM(default_handler(write=write_handler))
    P.run_candidates(cfg, segs, vecs, tmp_path, GOLD, llm, out, embed_fn, log=lambda *a: None)
    cand = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    P.run_cards(cfg, segs, tmp_path, cand, llm, out, log=lambda *a: None)
    # rank=orig 라 gen 기록이 없다 -> gen 평균은 0
    avg = {"gen": 0.0, "pick": 310.0, "write": 240.0}
    e = P.estimate_note(cfg, 0, 5, avg)
    assert e["write_calls"] == 3 and e["total"] == 5 * (0 + 310) + 3 * 240
    assert P.estimate_note(cfg, 7, 2, avg)["total"] == 7 + 2 * 310 + 2 * 240          # min(per_note, 질의 수 x per_query)
    # 다른 과목 노트가 있는 노트를 경로 해시 순으로 고른다
    assert P.pick_notes(segs, 3) == sorted({s["path"] for s in segs if s["embedded"]}, key=P.sha)[:3]
    assert len(P.pick_notes(segs, 40)) == 5
    notes = P.pick_notes(segs, 2)
    res = P.run_cost(cfg, segs, vecs, FakeLLM(default_handler(write=write_handler)), out, notes, 0, embed_fn, log=lambda *a: None)
    q = {p: sum(1 for s in segs if s["path"] == p and s["embedded"]) for p in notes}
    expect = [q[p] * 310 + min(3, q[p]) * 240 for p in notes]
    assert [r["total"] for r in res["notes"]] == expect
    assert res["per_note"]["mean"] == sum(expect) / 2 and res["per_note"]["max"] == max(expect)
    assert (out / "summary-cost.json").exists()
    # 실제 실행과 비교: 토큰이 호출마다 일정하니 추정과 같다
    res = P.run_cost(cfg, segs, vecs, FakeLLM(default_handler(write=write_handler)), out, notes, 2, embed_fn, log=lambda *a: None)
    for f in res["full"]["notes"]:
        assert f["actual_total"] == f["estimate_total"], f
    assert (out / "calls-cost.jsonl").exists()
    # candidates·cards 의 calls.jsonl 은 cost 가 건드리지 않는다
    assert all(d["key"].split(":")[0] == d["stage"] for d in P.CallLog(out / "calls.jsonl").recs.values())


def test_cost_llm_note_select_tokens(tmp_path):
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 5}, select={"mode": "llm_note", "max_per_note": 2})
    cfg["select"]["prompt"] = cfg["gen"]["prompt"]
    segs, vecs = world()
    out = tmp_path / "out"
    cl = P.CallLog(out / "calls.jsonl")
    for st in ("pick", "write"):
        i, o = TOKENS[st]
        cl.add(st, "x" + st, Res(json={}, input_tokens=i, output_tokens=o))
    cl.save()
    res = P.run_cost(cfg, segs, vecs, FakeLLM(default_handler()), out, ["b.md"], 0, embed_fn, log=lambda *a: None)
    n = res["notes"][0]
    assert n["queries"] == 2 and n["stages"]["select"] == 55 and n["total"] == 55 + 2 * 310 + 2 * 240


# ---------------------------------------------------------------- merge_short

def test_merge_short_into_previous_and_range():
    segs = [seg(0, "A", "a.md", text="앞 본문", line=1, chars=300), seg(1, "A", "a.md", text="짧은 글", line=7, embedded=False, chars=20),
            seg(2, "A", "a.md", text="뒤 본문", line=13, chars=300), seg(3, "B", "b.md", text="짧은 첫 문단", line=1, embedded=False, chars=20),
            seg(4, "B", "b.md", text="그다음 본문", line=7, chars=300)]
    m = P.merge_short_segments(segs)
    assert [s["id"] for s in m] == ["s00000", "s00002", "s00004"]
    assert m[0]["start_line"] == 1 and m[0]["end_line"] == 12 and m[0]["text"] == "앞 본문\n\n짧은 글" and m[0]["chars"] == 320
    assert m[0]["embedded"] and m[0]["merged_from"] == ["s00000", "s00001"]
    # 노트의 첫 문단이 짧으면 뒤 문단에 합친다. 제목 경로·id 는 뒤 문단의 것
    assert m[2]["start_line"] == 1 and m[2]["end_line"] == 12 and m[2]["text"].startswith("짧은 첫 문단") and m[2]["embedded"]
    assert segs[1]["text"] == "짧은 글"                                                   # 원본은 바뀌지 않는다


def test_merge_short_respects_max_and_note_boundary():
    from experiments.analogy import segment as seg_mod
    segs = [seg(0, "A", "a.md", chars=seg_mod.MAX_CHARS - 5, line=1), seg(1, "A", "a.md", embedded=False, chars=20, line=7),
            seg(2, "B", "b.md", embedded=False, chars=20, line=1)]
    m = P.merge_short_segments(segs)
    assert len(m) == 3 and not m[1]["embedded"] and not m[2]["embedded"]                  # 너무 길면 합치지 않고, 노트 경계를 넘지 않는다


def test_merge_builds_separate_vectors(tmp_path, monkeypatch):
    monkeypatch.setenv(S.CACHE_ENV, str(tmp_path / "cache"))
    base = tmp_path / "base"
    segs = [seg(0, "A", "a.md", text="앞 본문 " * 20, line=1, chars=300), seg(1, "A", "a.md", text="짧은 글", line=7, embedded=False, chars=20)]
    S.save_segments(segs, base)

    class Emb:
        calls = 0

        def embed(self, texts):
            Emb.calls += 1
            return [[1.0, float(len(t) % 7), 0.5] for t in texts]

    out = P.build_merged(base, tmp_path, Emb(), log=lambda *a: None)
    assert out == tmp_path / "base-merged"
    merged = S.load_segments(out)
    assert len(merged) == 1 and merged[0]["end_line"] == 12
    assert S.load_vectors("bge-m3", merged, out, tmp_path).shape == (1, 3)
    assert len(S.load_segments(base)) == 2                                                # 기존 폴더는 그대로
    n = Emb.calls
    P.build_merged(base, tmp_path, Emb(), log=lambda *a: None)                            # 최신이면 다시 만들지 않는다
    assert Emb.calls == n


def test_summary_and_cli_parse(tmp_path):
    out = tmp_path / "o"
    P.dump(out / "summary-candidates.json", {"primary_hit": 0.5, "hits": 1, "n_directions": 2, "fail_reasons": {"not_picked": 1}, "rank_hit": {"10": 1.0}, "complete": True})
    P.dump(out / "summary-cards.json", {"cards": 2, "write_calls": 3, "card_rate": 0.67, "cards_gold_target": 1, "trap": {"trap_refusal_rate": 0.5}})
    P.dump(out / "summary-cost.json", {"per_note": {"mean": 1000.0, "median": 900.0, "max": 2000.0}})
    lines = []
    res = P.run_summary(out, log=lines.append)
    assert res["cost"]["tokens_per_note_mean"] == 1000.0 and res["cards"]["trap_refusal_rate"] == 0.5 and res["card_precision"] is None
    assert (out / "summary.json").exists() and len(lines) >= 5
    a = P.build_parser().parse_args(["cost", "--config", "c.json", "--out", "o", "--full-notes", "3"])
    assert a.notes == 40 and a.full_notes == 3


# ---------------------------------------------------------------- 기존 설정의 프롬프트·호출 순서 고정

def test_legacy_prompts_and_call_order_are_pinned(tmp_path):
    """새 키가 없는 설정으로 candidates·cards 를 돌릴 때 LLM 에 보내는 프롬프트와 호출 순서가 바뀌면 LLM 캐시가 빗나간다."""
    import hashlib
    cfg = cfg_of(tmp_path, rank={"mode": "fused"}, select={"mode": "llm_note", "max_per_note": 2}, pick={"top_n": 5}, write={"per_query": 2})
    handler = default_handler(pick=gold_first, write=write_handler)
    segs, vecs = world()
    out = tmp_path / "out"
    llm = FakeLLM(handler)
    P.run_candidates(cfg, segs, vecs, tmp_path, GOLD, llm, out, embed_fn, log=lambda *a: None)
    cand = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    P.run_cards(cfg, segs, tmp_path, cand, llm, out, log=lambda *a: None)
    seq = [(c["tag"], c["cache"], c["prompt"]) for c in llm.calls]
    assert [t for t, _, _ in seq] == ["select"] * 2 + ["gen"] * 2 + ["pick"] * 2 + ["write"] * 4
    digest = hashlib.sha256(json.dumps(seq, ensure_ascii=False).encode("utf-8")).hexdigest()
    assert digest == "2aacab6fe46e6399b006551d6a1364982508c98207b8bf873445425e91cfecf0"


# ---------------------------------------------------------------- strong 관문

def test_strong_is_saved_in_ranked_order_and_none_when_missing(tmp_path):
    cfg = cfg_of(tmp_path, rank={"mode": "orig"}, pick={"top_n": 5})
    # 질의 s0: strong 에 후보에 없던 cid·질의 자신·문자열이 아닌 값이 섞여 있다. 질의 s4: strong 키가 없다
    def pick(pl):
        if pl["query"]["text"] == A_TEXT:
            return {"ranked": [PID[4], PID[1], PID[2]], "strong": [PID[2], "ghost", PID[0], 7, PID[4]]}
        return {"ranked": [PID[0], PID[6]]}
    base = default_handler()

    def h(tag, payload):
        return pick(payload) if tag == "pick" else base(tag, payload)
    summ, saved, _ = run_cand(tmp_path, cfg, h)
    d = saved[0]["directions"]
    assert d["a->b"]["ranked"] == [PID[4], PID[1], PID[2]] and d["a->b"]["strong"] == [PID[4], PID[2]]     # ranked 순서, 입력에 없던 것 제거
    assert d["b->a"]["ranked"] == [PID[0], PID[6]] and d["b->a"]["strong"] is None                          # 키가 없으면 null
    assert summ["strong"] == {"directions_with_strong": 1, "target_in_strong": 1, "queries": 1,
                              "per_query_count": {"0": 0, "1": 0, "2": 1, "3+": 0}}
    # 빈 목록은 "없음"과 다르다. 적중 계산은 ranked 기준 그대로
    def h2(tag, payload):
        return {"ranked": [PID[4]], "strong": []} if tag == "pick" else base(tag, payload)
    summ, saved, _ = run_cand(tmp_path, cfg, h2, name="o2")
    assert saved[0]["directions"]["a->b"]["strong"] == []
    assert summ["strong"]["target_in_strong"] == 0 and summ["strong"]["per_query_count"]["0"] == 2 and summ["primary_hit"] == 0.5
    # strong 키가 하나도 없는 응답뿐이면 요약에 strong 항목을 더하지 않는다
    summ, saved, _ = run_cand(tmp_path, cfg, default_handler(), name="o3")
    assert "strong" not in summ and all(dd["strong"] is None for dd in saved[0]["directions"].values())


def test_strong_count_buckets(tmp_path):
    rows = [{"id": str(i), "pair": {}, "status": "ok", "directions": {
        "a->b": {"failure": None, "rank": 1, "pick_rank": 1, "query_pid": f"q{i}a", "target_pid": "t", "strong": ["t"] * i},
        "b->a": {"failure": None, "rank": 1, "pick_rank": 1, "query_pid": f"q{i}b", "target_pid": "t", "strong": None}}} for i in range(5)]
    out = P.summarize_candidates(rows, P.copy.deepcopy(P.DEFAULTS), True, [], {})
    assert out["strong"]["per_query_count"] == {"0": 1, "1": 1, "2": 1, "3+": 2}
    assert out["strong"]["directions_with_strong"] == 5 and out["strong"]["target_in_strong"] == 4


def test_require_strong_gates_write(tmp_path):
    def make(strong_a, strong_d):
        def h(tag, payload):
            if tag == "pick":
                if payload["query"]["text"] == A_TEXT:
                    out = {"ranked": [PID[4], PID[1]]}
                    if strong_a is not None:
                        out["strong"] = strong_a
                else:
                    out = {"ranked": [PID[0], PID[6]]}
                    if strong_d is not None:
                        out["strong"] = strong_d
                return out
            return default_handler(write=write_handler)(tag, payload)
        return h

    def go(cfg, handler, name):
        segs, vecs = world()
        out = tmp_path / name
        llm = FakeLLM(handler)
        P.run_candidates(cfg, segs, vecs, tmp_path, GOLD, llm, out, embed_fn, log=lambda *a: None)
        cand = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
        summ = P.run_cards(cfg, segs, tmp_path, cand, llm, out, log=lambda *a: None)
        return summ, json.loads((out / "cards-dropped.json").read_text(encoding="utf-8")), llm

    base = dict(rank={"mode": "orig"}, pick={"top_n": 5})
    # 꺼져 있으면 strong 과 무관하게 질의마다 1위로 write 한다
    summ, dropped, llm = go(cfg_of(tmp_path, **base), make([PID[1]], None), "off")
    assert summ["write_calls"] == 2 and "not_strong" not in summ and len(llm.of("write")) == 2
    # 켜면: 질의 s0 은 1위(s4)가 strong 이 아니라 not_strong, 질의 s4 는 strong 키가 없어 no_strong_field. write 는 부르지 않는다
    cfg = cfg_of(tmp_path, write={"require_strong": True}, **base)
    summ, dropped, llm = go(cfg, make([PID[1]], None), "on1")
    assert not llm.of("write") and summ["write_calls"] == 0 and summ["cards"] == 0
    assert {(x["query_pid"], x["reason"], x["cand_pid"]) for x in dropped} == {(PID[0], "not_strong", PID[4]), (PID[4], "no_strong_field", PID[0])}
    assert summ["not_strong"] == 1 and summ["no_strong_field"] == 1 and summ["queries"] == 2 and summ["queries_written"] == 0 and summ["write_query_rate"] == 0.0
    # 1위가 strong 인 질의만 write 한다
    summ, dropped, llm = go(cfg, make([PID[4]], [PID[6]]), "on2")
    assert [c["payload"]["a"]["text"] for c in llm.of("write")] == [A_TEXT]
    assert summ["write_calls"] == 1 and summ["cards"] == 1 and summ["not_strong"] == 1 and summ["no_strong_field"] == 0
    assert summ["queries_written"] == 1 and summ["write_query_rate"] == 0.5
    # per_query=2: 위 두 개 가운데 strong 에 있는 것만. pick_rank 는 pick 안의 순위 그대로
    cfg = cfg_of(tmp_path, write={"require_strong": True, "per_query": 2}, **base)
    summ, dropped, llm = go(cfg, make([PID[1]], [PID[0], PID[6]]), "on3")
    pairs = sorted((c["payload"]["a"]["text"], c["payload"]["b"]["text"][:2]) for c in llm.of("write"))
    assert pairs == sorted([(A_TEXT, "B1"), (D_TEXT, A_TEXT[:2]), (D_TEXT, "본문")])
    assert len(llm.of("write")) == 3                       # s0: s1 만, s4: s0·s6 둘 다
    assert summ["write_query_rate"] == 1.0


def test_require_strong_must_be_bool(tmp_path):
    bad = tmp_path / "c.json"
    bad.write_text(json.dumps({"write": {"require_strong": "yes"}}), encoding="utf-8")
    with pytest.raises(P.ConfigError):
        P.load_config(bad)
    assert P.load_config(P.AI_ROOT / "experiments/analogy/configs/r0.json")["write"]["require_strong"] is False


# ---------------------------------------------------------------- notes

def note_world():
    """a.md(과목 A, 질의 Q0·Q1·Q2), z.md(과목 A, 질의 Z0), b.md(과목 B, 후보 B0·B1·B2)."""
    segs = [seg(i, "A", "a.md", text=f"Q{i} " * 40, line=i * 10 + 1) for i in range(3)]
    segs += [seg(3, "A", "z.md", text="Z0 " * 40, line=1)]
    segs += [seg(4 + i, "B", "b.md", text=f"B{i} " * 40, line=i * 10 + 1) for i in range(3)]
    rows = S.embedded_rows(segs)
    vecs = np.array([[1, i / 10, 0] for i in rows], dtype=np.float32)
    return segs, vecs


NID = {f"Q{i}": f"s{i:05d}" for i in range(3)} | {"Z0": "s00003"} | {f"B{i}": f"s{4 + i:05d}" for i in range(3)}


def note_handler(first=None, strong=None, write_for=("Q",), select=None, hook=None):
    """first[질의 앞 두 글자] = pick 1위로 삼을 후보. 나머지 후보는 그 뒤에 붙는다. strong[질의] = strong 목록(없으면 키를 넣지 않는다)."""
    first = first or {"Q0": "B0", "Q1": "B1", "Q2": "B2", "Z0": "B0"}

    def h(tag, payload):
        if hook:
            hook(tag, payload)
        if tag == "gen":
            return {"summary": "요약", "analogs": [{"subject": "B", "text": "대응"}]}
        if tag == "select":
            return {"queries": select(payload) if select else [p["pid"] for p in payload["paragraphs"]]}
        if tag == "pick":
            key = payload["query"]["text"][:2]
            top = NID[first[key]]
            out = {"ranked": [top] + [c["cid"] for c in payload["candidates"] if c["cid"] != top]}
            if strong is not None and key in strong:
                out["strong"] = [NID[x] for x in strong[key]]
            return out
        a, b = payload["a"]["text"], payload["b"]["text"]
        if not a.startswith(write_for):
            return {"card": None}
        return {"card": card_of([ev(a[:5], b[:5]), ev(a[3:8], b[3:8])])}
    return h


def run_notes_case(tmp_path, cfg, handler, notes=("a.md", "z.md"), name="o", llm=None):
    segs, vecs = note_world()
    llm = llm or FakeLLM(handler)
    out = tmp_path / name
    summ = P.run_notes(cfg, segs, vecs, llm, out, list(notes), embed_fn, log=lambda *a: None)
    return summ, out, llm


def load_out(out, name):
    return json.loads((out / name).read_text(encoding="utf-8"))


def test_notes_write_in_query_order_up_to_per_note(tmp_path):
    cfg = cfg_of(tmp_path, pick={"top_n": 10}, write={"per_note": 2})
    summ, out, llm = run_notes_case(tmp_path, cfg, note_handler())
    notes = {n["path"]: n for n in load_out(out, "notes.json")}
    a = notes["a.md"]
    assert a["queries"] == [NID["Q0"], NID["Q1"], NID["Q2"]] and a["write_calls"] == 2        # Q2 는 per_note 에 막혀 쓰지 않는다
    assert a["cards"] == [P.card_id_of(NID["Q0"], NID["B0"]), P.card_id_of(NID["Q1"], NID["B1"])]
    assert a["paragraphs"] == 3 and a["subject"] == "A" and a["failed"] is False and a["dropped"] == []
    writes = [(c["payload"]["a"]["text"][:2], c["payload"]["b"]["text"][:2]) for c in llm.of("write")]
    assert sorted(writes) == [("Q0", "B0"), ("Q1", "B1"), ("Z0", "B0")]
    cards = load_out(out, "note-cards.json")
    assert [c["card_id"] for c in cards] == sorted(c["card_id"] for c in cards)
    assert all(set(c) == {"card_id", "a", "b", "card"} and set(c["a"]) == {"subject", "heading_path", "text"} for c in cards)
    meta = load_out(out, "note-cards-meta.json")
    assert meta[P.card_id_of(NID["Q1"], NID["B1"])] == {"note": "a.md", "query_pid": NID["Q1"], "cand_pid": NID["B1"]}
    assert (out / "calls-notes.jsonl").exists() and not (out / "calls.jsonl").exists()


def test_notes_never_write_the_same_b_twice(tmp_path):
    cfg = cfg_of(tmp_path, pick={"top_n": 10}, write={"per_note": 3})
    summ, out, llm = run_notes_case(tmp_path, cfg, note_handler(first={"Q0": "B0", "Q1": "B0", "Q2": "B1", "Z0": "B0"}), notes=("a.md",))
    a = load_out(out, "notes.json")[0]
    assert a["write_calls"] == 2 and a["dropped"] == ["dup_b"]                                  # Q1 의 1위 B0 는 이미 썼다
    assert [P.card_id_of(NID[q], NID[b]) for q, b in (("Q0", "B0"), ("Q2", "B1"))] == a["cards"]
    assert summ["dropped_reasons"] == {"dup_b": 1}
    # 다른 노트에서는 같은 b 를 다시 쓸 수 있다
    summ, out, llm = run_notes_case(tmp_path, cfg, note_handler(first={"Q0": "B0", "Q1": "B1", "Q2": "B2", "Z0": "B0"}), name="o2")
    assert sorted(c["payload"]["b"]["text"][:2] for c in llm.of("write")) == ["B0", "B0", "B1", "B2"]


def test_notes_follow_select_order_and_stage_batching(tmp_path):
    cfg = cfg_of(tmp_path, select={"mode": "llm_note", "max_per_note": 3}, pick={"top_n": 10}, write={"per_note": 1})
    handler = note_handler(select=lambda pl: [NID["Q2"], NID["Q0"]] if pl["note_title"] == "a" else [NID["Z0"]])
    summ, out, llm = run_notes_case(tmp_path, cfg, handler)
    a = next(n for n in load_out(out, "notes.json") if n["path"] == "a.md")
    assert a["queries"] == [NID["Q2"], NID["Q0"]]                                              # select 가 돌려준 순서
    assert a["cards"] == [P.card_id_of(NID["Q2"], NID["B2"])]
    # 노트를 하나씩이 아니라 단계별로 묶어 부른다: select 둘 -> gen 셋 -> pick 셋 -> write
    assert [c["tag"] for c in llm.calls] == ["select"] * 2 + ["gen"] * 3 + ["pick"] * 3 + ["write"] * 2


def test_notes_ratio_tokens_and_summary(tmp_path):
    cfg = cfg_of(tmp_path, pick={"top_n": 10}, write={"per_note": 2})
    summ, out, _ = run_notes_case(tmp_path, cfg, note_handler(write_for=("Q",)))
    notes = {n["path"]: n for n in load_out(out, "notes.json")}
    g, p, w = sum(TOKENS["gen"]), sum(TOKENS["pick"]), sum(TOKENS["write"])
    assert notes["a.md"]["tokens"] == {"select": 0, "gen": 3 * g, "pick": 3 * p, "write": 2 * w, "total": 3 * g + 3 * p + 2 * w}
    assert notes["z.md"]["tokens"]["total"] == g + p + w and notes["z.md"]["cards"] == [] and notes["z.md"]["dropped"] == ["llm_null"]
    assert summ["n_notes"] == 2 and summ["notes_with_card"] == 0.5 and summ["cards_per_note"] == {"0": 1, "1": 0, "2": 1, "3+": 0}
    totals = [notes["a.md"]["tokens"]["total"], notes["z.md"]["tokens"]["total"]]
    assert summ["tokens_per_note"] == {"mean": sum(totals) / 2, "median": sum(totals) / 2, "max": max(totals)}
    assert summ["stage_mean"]["write"] == (2 * w + w) / 2 and summ["write_calls"] == 3 and summ["cards"] == 2
    assert summ["card_rate"] == 2 / 3 and summ["dropped_reasons"] == {"llm_null": 1} and summ["complete"] is True
    assert load_out(out, "summary-notes.json")["notes_with_card"] == 0.5


def test_notes_require_strong(tmp_path):
    cfg = cfg_of(tmp_path, pick={"top_n": 10}, write={"per_note": 3, "require_strong": True})
    # Q0 은 1위가 strong, Q1 은 strong 이 아님, Q2 는 strong 키 없음. Z0 도 strong 키 없음
    handler = note_handler(strong={"Q0": ["B0", "B2"], "Q1": ["B2"]})
    summ, out, llm = run_notes_case(tmp_path, cfg, handler)
    notes = {n["path"]: n for n in load_out(out, "notes.json")}
    assert notes["a.md"]["write_calls"] == 1 and notes["a.md"]["strong_queries"] == 1
    assert notes["a.md"]["dropped"] == ["not_strong", "no_strong_field"] and notes["z.md"]["dropped"] == ["no_strong_field"]
    assert len(llm.of("write")) == 1 and summ["strong_queries_total"] == 1
    # 꺼져 있으면 strong 과 무관하게 질의 순서대로 쓴다
    cfg = cfg_of(tmp_path, pick={"top_n": 10}, write={"per_note": 3})
    summ, out, llm = run_notes_case(tmp_path, cfg, handler, name="o2")
    assert len(llm.of("write")) == 4 and summ["strong_queries_total"] == 1


def test_notes_limit_is_deterministic_by_path_hash():
    paths = ["가.md", "나.md", "다.md", "라.md", "마.md"]
    first = P.limit_notes(paths, 3)
    assert first == sorted(paths, key=P.sha)[:3]
    assert P.limit_notes(list(reversed(paths)), 3) == first and P.limit_notes(paths, None) == paths
    a = P.build_parser().parse_args(["notes", "--config", "c.json", "--out", "o", "--notes", "5", "--limit", "2", "--run", "r"])
    assert (a.cmd, a.notes, a.limit, a.note_list) == ("notes", 5, 2, None)
    with pytest.raises(SystemExit):
        P.build_parser().parse_args(["notes", "--config", "c.json", "--out", "o"])


def test_notes_budget_exceeded_saves_finished_waves(tmp_path, monkeypatch):
    class BudgetExceeded(Exception):
        pass

    monkeypatch.setattr(P, "NOTE_WAVE", 1)

    def hook(tag, payload):
        if tag == "gen" and payload["text"].startswith("Z0"):
            raise BudgetExceeded("예산")

    cfg = cfg_of(tmp_path, pick={"top_n": 10})
    segs, vecs = note_world()
    out = tmp_path / "out"
    with pytest.raises(BudgetExceeded):
        P.run_notes(cfg, segs, vecs, FakeLLM(note_handler(hook=hook)), out, ["a.md", "z.md"], embed_fn, log=lambda *a: None)
    assert [n["path"] for n in load_out(out, "notes.json")] == ["a.md"]
    s = load_out(out, "summary-notes.json")
    assert s["complete"] is False and s["n_notes"] == 1 and s["n_notes_planned"] == 2
    assert len(load_out(out, "note-cards.json")) == 3 and (out / "calls-notes.jsonl").exists()      # a.md 의 카드 3장
