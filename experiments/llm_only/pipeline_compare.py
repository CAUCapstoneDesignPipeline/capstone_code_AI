"""새 지식 제안이 노트마다 몇 개 나오는가: 운영 설정(규칙 관계·규칙 간선 판정) 대 LLM 관계·LLM 간선 판정.

  uv run --env-file .env python experiments/llm_only/pipeline_compare.py --arm A
  AI_RELATION_LLM=1 uv run --env-file .env python experiments/llm_only/pipeline_compare.py --arm B

같은 노트 묶음(data/private/notes 에서 seed 로 corpus 개를 고르고 그중 targets 개를 분석 노트로)에서 BE 와 같은 흐름
(app.client.suggest_knowledge: note-links → 매개·간선 검사 → 경로 고르기 → 설명·설명 검증)을 돌린다. 후보 노트는 묶음의 나머지 전부다.

  A  운영과 같다: links-det-1 · edges-det-1 · explanation-det-3 (설명은 explain-llm-8)
  B  관계·간선만 LLM: links-hybrid-1 · edges-llm-2 · explanation-det-3. 같은 노트를 explanation-hybrid-2 로 한 번 더 검증한 수(B+judge)도 남긴다
  C  B 에 설명 검증만 explanation-hybrid-3 (합성 규칙이 없어도 LLM 판정으로 정한다)
결과와 해석: README.md

개념 추출은 두 쪽 모두 note-links 안의 extract-det-3 이다 (LLM 개념은 note-links 에 이어져 있지 않다).
캐시는 실행마다 새 폴더를 써서 지연이 실제 호출 시간이다. Anthropic SDK 호출을 감싸 토큰을 세고 비용 상한(--cap, 달러)을 넘으면 멈춘다.
노트 내용이 LLM 제공자로 나간다. 결과(노트 문장 포함)는 data/private/compare/ 에 쓴다.
"""

import argparse
import asyncio
import json
import os
import random
import sys
import threading
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/private/compare"
# claude-opus-5-5 달러/백만 토큰. 캐시 쓰기는 5분 캐시(입력의 1.25배)로 본다
PRICE = {"input_tokens": 4.0, "output_tokens": 20.0, "cache_read_input_tokens": 0.20, "cache_creation_input_tokens": 5.0}
SPENT = OUT / "spent.json"


class Meter:
    def __init__(self):
        self.lock = threading.Lock()
        self.usage = {k: 0 for k in PRICE}
        self.calls = 0

    def add(self, usage):
        if usage is None:
            return
        with self.lock:
            self.calls += 1
            for k in PRICE:
                self.usage[k] += getattr(usage, k, 0) or 0

    def dollars(self):
        with self.lock:
            return sum(self.usage[k] * PRICE[k] / 1e6 for k in PRICE)


METER = Meter()
CAP = [float("inf")]     # 이 실행의 비용 상한. 넘으면 새 호출을 보내기 전에 막는다 (요청 시간 초과 뒤에도 도는 thread 까지)


def guard():
    if METER.dollars() > CAP[0]:
        raise RuntimeError("비용 상한을 넘었다")


def meter_sdk():
    from anthropic.lib.streaming import MessageStream
    from anthropic.resources.messages import Messages

    create = Messages.create

    def counted_create(self, *a, **kw):
        guard()
        r = create(self, *a, **kw)
        METER.add(getattr(r, "usage", None))
        return r
    Messages.create = counted_create
    final = MessageStream.get_final_message

    def counted_final(self):
        r = final(self)
        METER.add(getattr(r, "usage", None))
        return r
    MessageStream.get_final_message = counted_final
    stream = Messages.stream

    def guarded_stream(self, *a, **kw):
        guard()
        return stream(self, *a, **kw)
    Messages.stream = guarded_stream


def pick(seed: int, corpus: int, targets: int):
    paths = sorted((ROOT / "data/private/notes").glob("*.md"))
    rnd = random.Random(seed)
    chosen = rnd.sample(paths, corpus)
    texts = {unicodedata.normalize("NFC", p.stem): unicodedata.normalize("NFC", p.read_text(encoding="utf-8")) for p in chosen}
    names = sorted(texts)
    return texts, rnd.sample(names, targets)


def spent_before() -> float:
    return json.loads(SPENT.read_text())["dollars"] if SPENT.exists() else 0.0


async def run(arm: str, seed: int, corpus: int, targets: int, cap: float, max_paths: int):
    import httpx

    from app.client import AiCallError, AiClient, snapshot, suggest_knowledge, uid
    from app.core.config import Settings
    from app.dev.router import playground_policy
    from app.main import create_app

    texts, target_names = pick(seed, corpus, targets)
    snaps = {n: snapshot(uid("note", n), n, t) for n, t in texts.items()}
    names = {s["noteId"]: n for n, s in snaps.items()}
    settings = Settings.from_env()
    app = create_app(settings)
    base = spent_before()
    out = OUT / f"{arm}.jsonl"
    out.write_text("")
    profiles = {"A": dict(links_profile="links-det-1", edges_profile="edges-det-1", verify_profile="explanation-det-3"),
                "B": dict(links_profile="links-hybrid-1", edges_profile="edges-llm-2", verify_profile="explanation-det-3"),
                "C": dict(links_profile="links-hybrid-1", edges_profile="edges-llm-2", verify_profile="explanation-hybrid-3")}[arm]
    async with app.router.lifespan_context(app):
        st = app.state
        if st.explainer is None or (arm != "A" and (st.typer is None or st.edge_judge is None or st.explanation_judge is None)):
            sys.exit("필요한 LLM 이 준비되지 않았다 (ANTHROPIC_API_KEY, B 는 AI_RELATION_LLM=1)")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ai", timeout=300) as http:
            client = AiClient("http://ai", settings.service_token, http, concurrency=max(1, min(6, settings.max_inflight - 1)))
            for i, name in enumerate(target_names):
                others = [s for n, s in snaps.items() if n != name]
                row = {"arm": arm, "note": name}
                before = METER.dollars()
                t0 = time.monotonic()
                try:
                    res = await suggest_knowledge(client, snaps[name], others, playground_policy(), max_paths=max_paths, **profiles)
                except AiCallError as e:
                    row.update(error=f"{e.path} {e.status} {(e.error or {}).get('code')}", seconds=round(time.monotonic() - t0, 1))
                    res = None
                if res is not None:
                    sc = res["screened"]
                    row.update(seconds=round(time.monotonic() - t0, 1), links=len(res["links"]),
                               linkedWithPaths=sum(1 for l in res["links"] if l["paths"]), paths=sc["paths"],
                               excluded=sc["excluded"], explained=sc["explained"], suggestions=len(res["suggestions"]),
                               held=len(sc["held"]), rejected=len(sc["rejected"]),
                               heldItems=[{"source": h["source"], "bridge": h["bridge"], "target": h["target"], "knowledge": h["knowledge"],
                                           "reasons": h["reasons"], "verdict": h.get("explanationVerdict")} for h in sc["held"]],
                               items=[{"linked": names.get(s["noteId"], s["noteId"]), "source": s["source"], "bridge": s["bridge"],
                                       "target": s["target"], "knowledge": s["knowledge"],
                                       "evidence": [e["quote"] for stp in s["steps"] for e in stp.get("evidence", [])]}
                                      for s in res["suggestions"]])
                    if arm == "B":      # 같은 경로·같은 설명(캐시)에 LLM 설명 검증만 더한다
                        t1 = time.monotonic()
                        try:
                            judged = await suggest_knowledge(client, snaps[name], others, playground_policy(), max_paths=max_paths,
                                                             **{**profiles, "verify_profile": "explanation-hybrid-2"})
                            row.update(judgedSuggestions=len(judged["suggestions"]), judgeSeconds=round(time.monotonic() - t1, 1),
                                       judgedKept=[s["knowledge"] for s in judged["suggestions"]])
                        except AiCallError as e:
                            row.update(judgeError=f"{e.path} {e.status}")
                row["dollars"] = round(METER.dollars() - before, 4)
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                total = base + METER.dollars()
                SPENT.write_text(json.dumps({"dollars": round(total, 4), "usage": METER.usage, "calls": METER.calls}))
                print(f"[{arm} {i + 1}/{len(target_names)}] {row.get('seconds')}s 제안 {row.get('suggestions', 'ERR')}"
                      f" 경로 {row.get('paths', '-')} 누적 ${total:.2f}", flush=True)
                if METER.dollars() > cap:
                    print(f"비용 상한 ${cap} 을 넘어 멈춘다", flush=True)
                    break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B", "C"], required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--corpus", type=int, default=50)
    ap.add_argument("--targets", type=int, default=25)
    ap.add_argument("--cap", type=float, default=5.0, help="이 실행에서 쓸 달러 상한")
    ap.add_argument("--max-paths", type=int, default=6, help="노트마다 설명할 경로 수 (운영 기본 6)")
    ap.add_argument("--cache", help="이전 실행의 캐시 폴더를 다시 쓴다 (지연은 캐시가 찬 상태의 값이 된다)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fresh = Path(a.cache) if a.cache else OUT / f"cache-{a.arm}-{int(time.time())}"
    for var, sub in (("AI_RELATION_CACHE", "relations"), ("AI_EXPLAIN_CACHE", "explanations"), ("AI_VERIFY_CACHE", "verifications")):
        os.environ[var] = str(fresh / sub)
    os.environ.setdefault("AI_RELATION_LLM", "0" if a.arm == "A" else "1")
    os.environ.setdefault("AI_SERVICE_TOKEN", __import__("secrets").token_hex(16))     # 같은 프로세스 안의 호출에만 쓴다
    meter_sdk()
    CAP[0] = a.cap
    asyncio.run(run(a.arm, a.seed, a.corpus, a.targets, a.cap, a.max_paths))


if __name__ == "__main__":
    main()
