"""지어낸 작은 자료(fixtures/analogy)로 평가 스크립트가 끝까지 도는지 본다.
개인 노트도 모델 내려받기도 API 호출도 없다: 임베더는 hash, LLM 은 가짜다.
pipeline.py 의 candidates·cards·cost 와 judge.py 의 items·pairs·cards 를 차례로 돌린다."""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from experiments.analogy import judge as J
from experiments.analogy import pipeline as P
from experiments.analogy import search as S
from experiments.analogy import segment as seg_mod

FIX = Path(__file__).parent / "fixtures" / "analogy"
CONFIG = Path(__file__).parents[2] / "experiments" / "analogy" / "configs" / "r1.json"
TIERS = ("core_strong",)
# 정답 쌍에 든 문단의 제목. 가짜 LLM 이 "이 쌍은 같은 발상"이라고 답할 때 쓴다 (함정 쌍의 제목은 들어 있지 않다)
GOLD_HEADS = {("페이지 캐시", "버퍼 풀"), ("자원 순서 부여", "락 순서와 교착 상태"), ("페이지 캐시", "이름 해석 캐시"),
              ("낙관적 동시성 제어", "충돌 감지와 재시도")}
HEADS = {h for pair in GOLD_HEADS for h in pair}
PARTNERS = {h: {b if a == h else a for a, b in GOLD_HEADS if h in (a, b)} for h in HEADS}


def head(p):
    return p["heading_path"][-1]


def related(a, b):
    return (head(a), head(b)) in GOLD_HEADS or (head(b), head(a)) in GOLD_HEADS


@dataclass
class Res:
    text: str = ""
    json: object = None
    input_tokens: int = 100
    output_tokens: int = 20
    cached: bool = False
    error: object = None


def payload_of(prompt):
    return json.loads(prompt.rstrip().rsplit("\n", 1)[1])


class PipelineLLM:
    """select/gen/pick/write 단계마다 정해진 모양의 답을 낸다."""

    def __init__(self):
        self.tags = []

    def call(self, provider, prompt, tag=None, cache=True):
        self.tags.append(tag)
        pl = payload_of(prompt)
        if tag == "select":
            out = {"queries": [p["pid"] for p in pl["paragraphs"] if head(p) in HEADS][:pl["max"]]}
        elif tag == "gen":
            out = {"summary": "구조 요약", "analogs": [{"subject": s, "text": "그 과목에서 같은 발상을 설명하는 글"} for s in pl["other_subjects"][:1]]}
        elif tag == "pick":
            cands = pl["candidates"]
            ids = [c["cid"] for c in cands if related(pl["query"], c)] + [c["cid"] for c in cands if not related(pl["query"], c)]
            out = {"ranked": ids[:10], "strong": [c["cid"] for c in cands if related(pl["query"], c)]}
        elif tag == "write":
            a, b = pl["a"], pl["b"]
            if not related(a, b):
                out = {"card": None, "reason": "구조가 다르다"}
            else:
                sa = [s.strip() + "." for s in a["text"].split(".") if s.strip()][:2]
                sb = [s.strip() + "." for s in b["text"].split(".") if s.strip()][:2]
                out = {"card": {"idea": "자주 쓰는 것을 가까이 두거나 순서를 정해 낭비를 줄인다", "difference": "한쪽은 대가를 적고 다른 쪽은 적지 않았다",
                                "mapping": [{"a_item": f"항목{i}", "b_item": f"항목{i}", "a_evidence": x, "b_evidence": y} for i, (x, y) in enumerate(zip(sa, sb))]}}
        else:
            raise AssertionError(f"모르는 단계 {tag}")
        return Res(text=json.dumps(out, ensure_ascii=False), json=out)

    def map(self, reqs):
        return [self.call(p, pr, tag=t) for p, pr, t in reqs]


class JudgeLLM:
    """두 모델 모두 정답 쌍과 같은 발상의 카드만 통과시킨다. 판정 지시문의 입력 JSON 은 여러 줄이라 {{ITEM}} 뒤를 통째로 읽는다."""

    def __init__(self, instructions):
        self.head, _, self.tail = instructions.partition(J.PLACEHOLDER)

    def call(self, provider, prompt, tag=None, cache=True):
        body = prompt[len(self.head):len(prompt) - len(self.tail)]
        item = json.loads(body)
        ok = related(item["a"], item["b"])
        out = {"same_structure": ok, "helps_understanding": ok, "reason": "시험"} if tag == "judge-pair" else \
              {"mapping_grounded": ok, "difference_correct": ok, "analogy_sound": ok, "reason": "시험"}
        return Res(text=json.dumps(out), json=out)

    def map(self, jobs):
        return [self.call(p, pr, tag=t) for p, pr, t in jobs]


def hash_embed_fn(texts):
    return np.array(S.make_embedder("hash").embed(list(texts)), dtype=np.float32)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """표본 파일을 만들고 hash 벡터를 bge-m3 자리에 놓는다. 결과물은 tmp_path 에 쌓인다."""
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    sample = json.loads((FIX / "sample.json").read_text(encoding="utf-8"))
    sample["corpus_root"] = str(FIX / "notes")
    sample_path = tmp_path / "fixture-sample.json"
    sample_path.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    out = seg_mod.sample_out_dir(sample_path, TIERS, S.OUT)
    root, files = seg_mod.load_sample(sample_path, TIERS)
    S.build("hash", True, out, root, files, {"sample": str(sample_path), "tiers": list(TIERS)})
    for suffix in (".npy", ".json"):
        shutil.copy(out / f"vectors-hash{suffix}", out / f"vectors-bge-m3{suffix}")
    return sample_path


def sample_args(sample_path):
    return ["--sample", str(sample_path), "--tiers", ",".join(TIERS)]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_pipeline_candidates_cards_cost(world, tmp_path, capsys):
    out, llm = tmp_path / "run", PipelineLLM()
    common = ["--config", str(CONFIG), "--run", "fixture", "--out", str(out), *sample_args(world)]
    assert P.main(["candidates", str(FIX / "gold.json"), *common], llm=llm, embed_fn=hash_embed_fn) == 0
    cand = read(out / "summary-candidates.json")
    assert cand["n_directions"] == 8                              # 정답 4쌍 x 양방향
    assert cand["hits"] == 8 and cand["primary_hit"] == 1.0       # 가짜 pick 이 정답 쌍을 앞에 둔다
    assert {"gen", "pick"} <= set(llm.tags)

    assert P.main(["cards", str(FIX / "gold.json"), "--traps", str(FIX / "traps.json"), *common], llm=llm, embed_fn=hash_embed_fn) == 0
    cards = read(out / "summary-cards.json")
    assert cards["cards"] >= 1 and cards["write_calls"] >= 1
    assert cards["trap"]["traps"] == 3 and cards["trap"]["cards"] == 0
    assert cards["trap"]["trap_refusal_rate"] == 1.0              # 함정에는 카드를 내지 않는다
    assert len(read(out / "cards.json")) == cards["cards"]

    assert P.main(["cost", "--notes", "3", *common], llm=llm, embed_fn=hash_embed_fn) == 0
    cost = read(out / "summary-cost.json")
    assert cost["n_notes"] == 3 and cost["per_note"]["mean"] > 0
    capsys.readouterr()

    P.main(["summary", "--out", str(out)])                       # 앞의 결과를 모아 보여 준다


def test_judge_items_pairs_cards(world, tmp_path, capsys):
    out, llm = tmp_path / "run", PipelineLLM()
    common = ["--config", str(CONFIG), "--run", "fixture", "--out", str(out), *sample_args(world)]
    P.main(["candidates", str(FIX / "gold.json"), *common], llm=llm, embed_fn=hash_embed_fn)
    P.main(["cards", str(FIX / "gold.json"), *common], llm=llm, embed_fn=hash_embed_fn)

    gold_items, trap_items = tmp_path / "gold-items.json", tmp_path / "trap-items.json"
    J.main(["items", str(FIX / "gold.json"), *sample_args(world), "--prefix", "gold", "--out", str(gold_items)])
    J.main(["items", str(FIX / "traps.json"), *sample_args(world), "--prefix", "trap", "--out", str(trap_items)])
    assert len(read(gold_items)) == 4 and len(read(trap_items)) == 3

    pair_instr = tmp_path / "pair.md"
    pair_instr.write_text("두 문단을 비교한다.\n{{ITEM}}\n끝.", encoding="utf-8")
    card_instr = tmp_path / "card.md"
    card_instr.write_text("카드를 판정한다.\n{{ITEM}}\n끝.", encoding="utf-8")

    def fake_llm_for(instr):
        return lambda run: JudgeLLM(instr.read_text(encoding="utf-8"))

    pairs_out, cards_out = tmp_path / "judge-pairs", tmp_path / "judge-cards"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(J, "LLM", fake_llm_for(pair_instr))
        J.main(["pairs", "--items", str(gold_items), str(trap_items), "--instructions", str(pair_instr), "--out", str(pairs_out)])
        mp.setattr(J, "LLM", fake_llm_for(card_instr))
        J.main(["cards", "--cards", str(out / "cards.json"), "--instructions", str(card_instr), "--out", str(cards_out), "--shuffle-traps", "1"])

    ps = read(pairs_out / "summary.json")
    assert ps["by_prefix"]["gold"]["pass_both"] == 4              # 정답 쌍은 두 모델 모두 통과
    assert ps["traps"]["n"] == 3 and ps["traps"]["filtered_combined"] == 1.0 and ps["trap_check"] == "pass"
    cs = read(cards_out / "summary.json")
    assert cs["cards"] >= 1 and cs["valid"] == cs["cards"]
    assert cs["traps"]["n"] == 1
    capsys.readouterr()
