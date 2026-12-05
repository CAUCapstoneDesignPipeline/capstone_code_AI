"""비슷한 개념 추천의 후보 선정·카드 작성 방법을 설정 파일대로 돌리고 세 기준(후보, 카드, 비용)을 잰다.

  python -m experiments.analogy.pipeline candidates <정답.json> --config <설정.json> --run <회차> --out <폴더> [--sample S --tiers T]
  python -m experiments.analogy.pipeline cards      <정답.json> --config <설정.json> --run <회차> --out <폴더> [--sample S --tiers T] [--traps <함정.json>]
  python -m experiments.analogy.pipeline cost       --config <설정.json> --run <회차> --out <폴더> [--sample S --tiers T]
                                                    [--notes 40 | --note-list <파일>] [--full-notes M]
  python -m experiments.analogy.pipeline notes      --config <설정.json> --run <회차> --out <폴더> [--sample S --tiers T]
                                                    (--note-list <파일> | --notes N) [--limit M]
  python -m experiments.analogy.pipeline summary    --out <폴더>

흐름: select(질의 고르기) -> gen(가상 대응) -> rank(과목이 다른 문단 순위) -> pick(LLM이 최대 10개 고름, 이 10개가 후보)
-> write(카드 작성 + 규칙 검사). LLM 단계는 모두 llm.call("anthropic", ...) 이고 tag 는 select/gen/pick/write.
candidates 가 calls.jsonl 과 candidates.json 을, cards 가 cards*.json 과 calls.jsonl 을, cost 가 calls.jsonl 의 실제 토큰 평균으로
노트당 토큰을 추정해 summary-cost.json 을 쓴다. cards 와 cost 는 같은 --out 폴더의 candidates 결과를 먼저 읽는다.
notes 는 노트 목록의 노트마다 운영에서 노트 하나를 저장했을 때의 흐름(select -> 질의마다 gen·rank·pick -> 질의 순서대로 write.per_note 장까지
write -> 규칙 검사)을 끝까지 돌려 note-cards.json(judge.py cards 가 읽는 모양), note-cards-meta.json, notes.json, summary-notes.json,
calls-notes.jsonl 을 쓴다. 노트는 10개씩 묶어 단계별로 한꺼번에 호출한다. --limit M 이면 목록을 경로 해시 순으로 정렬해 앞 M개만 쓴다.
pick 응답에 strong(카드를 만들 만한 cid 목록)이 있으면 저장하고, 설정 write.require_strong 이 true 이면 1위가 strong 인 질의만 write 한다
(strong 키가 없는 응답은 no_strong_field, 1위가 strong 이 아니면 not_strong 으로 버린다). 기본은 false 이고 이때 동작은 전과 같다.
정답 폴더(gold/)와 판정 지시문은 읽지 않는다. 정답 파일은 인자로만 받는다. 설정 예: experiments/analogy/configs/r0.json
"""

import argparse
import copy
import hashlib
import json
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.analogy import measure as M
from experiments.analogy import redesign as R
from experiments.analogy import search as S
from experiments.analogy import segment as seg_mod

PROVIDER = "anthropic"
AI_ROOT = Path(__file__).resolve().parents[2]
PICK_MAX = 10
CHUNK = 20                                  # llm.map 에 한 번에 넘기는 요청 수. 중간에 멈춰도 앞 묶음의 결과가 남는다
RANK_KEY = {"orig": "M0", "gen": "R2-gen", "fused": "R2-fused"}
RANK_KS = (10, 20, 30, 50, 100)
DEFAULTS = {
    "name": "r0",
    "segment": {"merge_short": False},
    "select": {"mode": "all", "max_per_note": None, "prompt": None},
    "gen": {"prompt": "experiments/analogy/prompts/gen.v1.md"},
    "rank": {"mode": "fused"},
    "pick": {"top_n": 50, "cand_chars": 700, "prompt": "experiments/analogy/prompts/pick.v1.md"},
    "write": {"per_query": 1, "per_note": 3, "require_strong": False, "prompt": "experiments/analogy/prompts/write.v1.md"},
    "index": {"mode": "raw"},
}


class ConfigError(SystemExit):
    pass


# ---------------------------------------------------------------- 설정·프롬프트

def load_config(path) -> dict:
    user = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(DEFAULTS)
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    check_config(cfg)
    return cfg


def check_config(cfg: dict):
    if cfg["select"]["mode"] not in ("all", "llm_note"):
        raise ConfigError(f"select.mode 는 all 또는 llm_note: {cfg['select']['mode']!r}")
    if cfg["rank"]["mode"] not in RANK_KEY:
        raise ConfigError(f"rank.mode 는 {'/'.join(RANK_KEY)} 중 하나: {cfg['rank']['mode']!r}")
    if cfg["index"]["mode"] == "summary":
        raise NotImplementedError("index.summary")
    if cfg["index"]["mode"] != "raw":
        raise ConfigError(f"index.mode 는 raw 또는 summary: {cfg['index']['mode']!r}")
    if int(cfg["pick"]["top_n"]) < 1 or int(cfg["pick"]["cand_chars"]) < 1:
        raise ConfigError("pick.top_n, pick.cand_chars 는 1 이상")
    if int(cfg["write"]["per_query"]) < 1 or int(cfg["write"]["per_note"]) < 1:
        raise ConfigError("write.per_query, write.per_note 는 1 이상")
    if not isinstance(cfg["write"]["require_strong"], bool):
        raise ConfigError(f"write.require_strong 은 true 또는 false: {cfg['write']['require_strong']!r}")


def read_prompt(path) -> str:
    if not path:
        raise ConfigError("프롬프트 경로가 없다")
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = AI_ROOT / p
    if not p.is_file():
        raise ConfigError(f"프롬프트 파일이 없다: {path}")
    text = p.read_text(encoding="utf-8")
    if "{{INPUT}}" not in text:
        raise ConfigError(f"프롬프트에 {{{{INPUT}}}} 이 없다: {path}")
    return text


def render(template: str, obj) -> str:
    head, _, tail = template.rpartition("{{INPUT}}")           # 마지막 자리표시자에 넣는다
    return head + json.dumps(obj, ensure_ascii=False) + tail


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def dump(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def stages_needed(cfg: dict, stages) -> list[str]:
    out = []
    for st in stages:
        if st == "select" and cfg["select"]["mode"] != "llm_note":
            continue
        if st == "gen" and cfg["rank"]["mode"] == "orig":
            continue
        out.append(st)
    return out


def validate_prompts(cfg: dict, stages) -> dict[str, str]:
    return {st: read_prompt(cfg[st]["prompt"]) for st in stages_needed(cfg, stages)}


# ---------------------------------------------------------------- 문단 목록 후처리 (merge_short)

def _combine(first: dict, second: dict, keep: dict) -> dict:
    """줄 범위를 잇고 본문을 이어 붙인다. 제목 경로·id·조각 정보는 keep(first 또는 second)의 것."""
    text = "\n\n".join(t for t in (first["text"], second["text"]) if t.strip())
    chars = first["chars"] + second["chars"]
    emb = keep["embedded"] or chars >= seg_mod.MIN_CHARS
    m = {**keep, "start_line": min(first["start_line"], second["start_line"]),
         "end_line": max(first["end_line"], second["end_line"]), "text": text, "chars": chars,
         "embedded": emb, "excluded_reason": None if emb else ("empty" if chars == 0 else "short")}
    m["merged_from"] = sorted(set(keep.get("merged_from", [keep["id"]]) + first.get("merged_from", [first["id"]]) + second.get("merged_from", [second["id"]])))
    return m


def _fits(a: dict, b: dict) -> bool:
    return a["chars"] + b["chars"] <= seg_mod.MAX_CHARS


def merge_short_segments(segs: list[dict]) -> list[dict]:
    """임베딩에서 빠진 짧은 문단을 같은 노트의 바로 앞 문단(없으면 뒤 문단)에 합친다. 합친 길이가 MAX_CHARS 를 넘으면 합치지 않는다."""
    out: list[dict] = []
    i, n = 0, len(segs)
    while i < n:
        j = i
        while j < n and segs[j]["path"] == segs[i]["path"]:
            j += 1
        note: list[dict] = []
        carry = None
        for k in range(i, j):
            cur = dict(segs[k])
            if carry is not None:
                if _fits(carry, cur):
                    cur = _combine(carry, cur, keep=cur)
                else:
                    note.append(carry)
                carry = None
            if cur["embedded"]:
                note.append(cur)
            elif note:
                if _fits(note[-1], cur):
                    note[-1] = _combine(note[-1], cur, keep=note[-1])
                else:
                    note.append(cur)
            else:
                carry = cur
        if carry is not None:
            note.append(carry)
        out.extend(note)
        i = j
    return out


def merged_dir(base: Path) -> Path:
    base = Path(base)
    return S.OUT / "base-merged" if base == S.OUT else base.with_name(base.name + "-merged")


def build_merged(base: Path, root: Path, embedder=None, log=print) -> Path:
    """기본 폴더의 문단을 합쳐 <폴더>-merged/ 에 문단·벡터를 만든다. 이미 최신이면 건너뛴다. 벡터는 디스크 캐시를 쓴다."""
    out = merged_dir(base)
    base_segs = S.load_segments(base)
    src = S.digest(base_segs)
    npy, meta = S.vec_paths("bge-m3", out)
    seg_file = out / "segments.json"
    if seg_file.exists() and npy.exists() and meta.exists():
        saved = json.loads(seg_file.read_text(encoding="utf-8"))
        if saved["meta"].get("merged_from") == src and json.loads(meta.read_text())["digest"] == S.digest(saved["segments"]):
            return out
    merged = merge_short_segments(base_segs)
    cache = S.VectorDiskCache(S.cache_dir(), "bge-m3", S.BGE_MODEL, S.BGE_REVISION)
    emb = embedder or S.LazyEmbedder("bge-m3", cache)
    new_segs, vecs = S.embed_segments(emb, merged, root, cache=cache, log=log)
    S.save_segments(new_segs, out, {"merged_from": src})
    np.save(npy, vecs)
    meta.write_text(json.dumps({"digest": S.digest(new_segs), "embedder": "bge-m3", "model": S.BGE_MODEL,
                                "revision": S.BGE_REVISION, "dims": int(vecs.shape[1]) if vecs.size else 0}))
    log(f"짧은 문단을 합친 문단 {len(new_segs)}개 (원래 {len(base_segs)}개) 저장: {out}")
    return out


def load_corpus(cfg, sample, tiers, embedder=None, log=print):
    """(문단 목록, 벡터, 정답 경로의 기준 폴더). merge_short 이면 합친 문단·벡터를 따로 만들어 쓴다."""
    base = seg_mod.sample_out_dir(sample, tiers, S.OUT)
    root = seg_mod.load_sample(sample, tiers)[0] if sample else seg_mod.REFERENCES
    out = build_merged(base, root, embedder, log) if cfg["segment"]["merge_short"] else base
    segs = S.load_segments(out)
    return segs, S.load_vectors("bge-m3", segs, out, root, log), root


# ---------------------------------------------------------------- LLM 호출 기록

def tok(r) -> int:
    return int(r.input_tokens or 0) + int(r.output_tokens or 0)


def result_ok(r) -> bool:
    return not r.error and r.json is not None


class CallLog:
    """호출마다 단계·입력 토큰·출력 토큰. (단계, 프롬프트 해시)가 같은 호출은 한 줄만 남겨 다시 돌려도 평균이 흔들리지 않는다."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.recs: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.recs[d["key"]] = d

    def add(self, stage: str, prompt: str, r, **extra):
        key = f"{stage}:{sha(prompt)[:16]}"
        self.recs[key] = {"stage": stage, "key": key, "input_tokens": int(r.input_tokens or 0), "output_tokens": int(r.output_tokens or 0),
                          "cached": bool(r.cached), "ok": result_ok(r), **extra}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in self.recs.values()), encoding="utf-8")

    def mean_tokens(self, stage: str):
        v = [d["input_tokens"] + d["output_tokens"] for d in self.recs.values() if d["stage"] == stage and d["ok"] and not d.get("trap")]
        return (sum(v) / len(v), len(v)) if v else (None, 0)


class Caller:
    def __init__(self, llm, log: CallLog):
        self.llm, self.log = llm, log

    def many(self, stage: str, prompts: list[str], on_result, **extra):
        """프롬프트 순서대로 호출한다. 실패(error 또는 JSON 아님)는 cache=False 로 한 번만 다시 시도한다."""
        for lo in range(0, len(prompts), CHUNK):
            idx = list(range(lo, min(lo + CHUNK, len(prompts))))
            rs = self.llm.map([(PROVIDER, prompts[i], stage) for i in idx]) if idx else []
            for i, r in zip(idx, rs):
                if not result_ok(r):
                    r = self.retry(stage, prompts[i])
                self.log.add(stage, prompts[i], r, **extra)
                on_result(i, r)

    def retry(self, stage: str, prompt: str):
        """다시 시도도 실패하면(LLMCallError 등) 회차를 멈추지 않고 실패 결과로 남긴다 (llm.map 과 같다). 토큰 상한을 넘은 것은 그대로 올린다."""
        from experiments.analogy.llm import BudgetExceeded, Result
        try:
            return self.llm.call(PROVIDER, prompt, tag=stage, cache=False)
        except BudgetExceeded:
            raise
        except Exception as e:                               # noqa: BLE001
            return Result(error=str(e) or type(e).__name__, provider=PROVIDER, tag=stage)


def fail_text(r) -> str:
    return str(r.error) if r.error else "응답이 JSON 이 아니다"


# ---------------------------------------------------------------- write 규칙 검사

MAP_KEYS = ("a_item", "b_item", "a_evidence", "b_evidence")


def _s(v) -> str:
    return v.strip() if isinstance(v, str) else ""


def check_card(card, a_text: str, b_text: str):
    """LLM 없이 하는 규칙 검사. (카드 또는 None, 버린 이유 또는 None, 버려진 대응 항목 수).
    근거(evidence)는 연속 공백을 하나로 줄이고 NFC 로 맞춘 뒤 문단 본문의 부분 문자열이어야 한다."""
    if card is None:
        return None, "llm_null", 0
    if not isinstance(card, dict) or not isinstance(card.get("mapping"), list):
        return None, "bad_format", 0
    na, nb = M.norm_ws(a_text), M.norm_ws(b_text)
    kept, dropped = [], 0
    for m in card["mapping"]:
        if not isinstance(m, dict) or not all(_s(m.get(k)) for k in MAP_KEYS):
            dropped += 1
            continue
        if M.norm_ws(m["a_evidence"]) not in na or M.norm_ws(m["b_evidence"]) not in nb:
            dropped += 1
            continue
        kept.append({k: m[k].strip() for k in MAP_KEYS})
    if not _s(card.get("idea")):
        return None, "empty_idea", dropped
    if not _s(card.get("difference")):
        return None, "empty_difference", dropped
    if len(kept) < 2:
        return None, "too_few_items", dropped
    return {"idea": card["idea"].strip(), "mapping": kept, "difference": card["difference"].strip()}, None, dropped


def card_id_of(a_pid: str, b_pid: str) -> str:
    """방법·회차·정답 여부와 무관하게 두 문단 id 만으로 만든 값."""
    return sha(f"{a_pid}|{b_pid}")[:16]


def choose_cands(ranked: list[str], strong, per_query: int, require_strong: bool):
    """질의 하나에서 write 할 후보 목록과, 못 고를 때의 이유. 설정이 꺼져 있으면 위에서 per_query 개 그대로.
    켜져 있으면 위에서 per_query 개 가운데 strong 에 있는 것만(per_query=1 이면 1위가 strong 일 때만)."""
    top = ranked[:per_query]
    if not require_strong:
        return top, None
    if strong is None:
        return [], "no_strong_field"
    keep = [c for c in top if c in set(strong)]
    return keep, (None if keep else "not_strong")


# ---------------------------------------------------------------- 파이프라인

def qid_of(s) -> str:
    return R.qid_of(s)


class Pipeline:
    def __init__(self, cfg, segs, vecs, llm, calllog: CallLog, embed_fn=None, log=print):
        self.cfg, self.segs, self.vecs, self.log = cfg, segs, vecs, log
        self.caller = Caller(llm, calllog)
        self.calllog = calllog
        self.embed_fn = embed_fn
        self.tmpl: dict[str, str] = {}
        self.subjects = sorted({s["subject"] for s in segs if s["embedded"]})
        self.index_of = {qid_of(s): i for i, s in enumerate(segs)}
        if cfg["index"]["mode"] == "summary":
            raise NotImplementedError("index.summary")

    def prompt(self, stage: str) -> str:
        if stage not in self.tmpl:
            self.tmpl[stage] = read_prompt(self.cfg[stage]["prompt"])
        return self.tmpl[stage]

    def note_paragraphs(self, path: str) -> list[int]:
        return [i for i, s in enumerate(self.segs) if s["path"] == path and s["embedded"]]

    def para(self, i: int, full=True) -> dict:
        s = self.segs[i]
        return {"subject": s["subject"], "heading_path": list(s["heading_path"]), "text": s["text"]}

    # -- select
    def select_notes(self, paths: list[str], store: dict):
        """store[path] = {"queries": [segs 인덱스], "tokens": int, "failed": bool}. all 이면 호출 없이 임베딩 대상 문단 전부."""
        mode = self.cfg["select"]["mode"]
        paths = list(dict.fromkeys(paths))
        for p in paths:
            store[p] = {"queries": self.note_paragraphs(p), "tokens": 0, "failed": mode == "llm_note", "pending": mode == "llm_note"}
        if mode == "all":
            return
        mx = self.cfg["select"]["max_per_note"]
        prompts, metas = [], []
        for p in paths:
            idx = self.note_paragraphs(p)
            if not idx:
                store[p].update(failed=False, pending=False, queries=[])
                continue
            k = len(idx) if mx is None else int(mx)
            body = {"subject": self.segs[idx[0]]["subject"], "note_title": Path(p).stem, "max": k,
                    "paragraphs": [{"pid": qid_of(self.segs[i]), "heading_path": list(self.segs[i]["heading_path"]), "text": self.segs[i]["text"]} for i in idx]}
            prompts.append(render(self.prompt("select"), body))
            metas.append((p, idx, k))

        def on_result(n, r):
            p, idx, k = metas[n]
            rec = store[p]
            rec["tokens"] = tok(r)
            rec["pending"] = False
            j = r.json
            if not result_ok(r) or not isinstance(j, dict) or not isinstance(j.get("queries"), list):
                rec.update(failed=True, queries=[], error=fail_text(r) if not result_ok(r) else "queries 가 없다")
                return
            valid = {qid_of(self.segs[i]): i for i in idx}
            chosen = []
            for pid in j["queries"]:
                if isinstance(pid, str) and pid in valid and valid[pid] not in chosen:
                    chosen.append(valid[pid])
            rec.update(failed=False, queries=chosen[:k])

        self.caller.many("select", prompts, on_result)

    # -- gen / rank / pick
    def gen_prompt(self, qi: int) -> str:
        s = self.segs[qi]
        body = {"subject": s["subject"], "heading_path": list(s["heading_path"]), "text": s["text"],
                "other_subjects": [x for x in self.subjects if x != s["subject"]]}
        return render(self.prompt("gen"), body)

    def pick_input(self, qi: int, order: list[int]) -> tuple[str, list[str]]:
        n, cc = int(self.cfg["pick"]["top_n"]), int(self.cfg["pick"]["cand_chars"])
        cands = [{"cid": qid_of(self.segs[c]), "subject": self.segs[c]["subject"], "heading_path": list(self.segs[c]["heading_path"]),
                  "text": self.segs[c]["text"][:cc]} for c in order[:n]]
        cands.sort(key=lambda c: sha(c["cid"]))                    # 순위가 드러나지 않게 해시 순
        s = self.segs[qi]
        body = {"query": {"subject": s["subject"], "heading_path": list(s["heading_path"]), "text": s["text"]}, "candidates": cands}
        return render(self.prompt("pick"), body), [c["cid"] for c in cands]

    def run_queries(self, qidx: list[int], store: dict):
        """질의마다 gen -> rank -> pick. store[qi] 를 단계마다 갱신하므로 중간에 멈춰도 그때까지의 결과가 남는다.
        failure: None(완료) | "incomplete" | "llm_failed"."""
        qidx = list(dict.fromkeys(qidx))
        for qi in qidx:
            store[qi] = {"qid": qid_of(self.segs[qi]), "failure": "incomplete", "error": None, "gen_empty": False, "order": None,
                         "ranked": [], "strong": None, "tokens": {"gen": 0, "pick": 0}}
        mode = self.cfg["rank"]["mode"]
        gen_texts = None
        if mode != "orig":
            gen_texts = {}

            def on_gen(n, r):
                rec = store[qidx[n]]
                rec["tokens"]["gen"] = tok(r)
                j = r.json
                if not result_ok(r) or not isinstance(j, dict) or not ("summary" in j or "analogs" in j):
                    rec.update(failure="llm_failed", error="gen: " + (fail_text(r) if not result_ok(r) else "summary·analogs 가 없다"))
                    return
                analogs = j.get("analogs") if isinstance(j.get("analogs"), list) else []
                texts = [str(j.get("summary") or "").strip()] + [str(a.get("text") or "").strip() for a in analogs if isinstance(a, dict)]
                texts = [t for t in texts if t]
                gen_texts[rec["qid"]] = texts
                rec["gen_empty"] = not texts
                rec["failure"] = "gen_done"

            self.caller.many("gen", [self.gen_prompt(qi) for qi in qidx], on_gen)
        alive = [qi for qi in qidx if store[qi]["failure"] != "llm_failed"]
        ranker = R.Ranker(self.segs, self.vecs, gen_texts, self.embed_fn)
        ranker.prepare(alive)
        prompts, metas = [], []
        for qi in alive:
            rec = store[qi]
            order = ranker.lists(qi)[RANK_KEY[mode]]
            rec["order"] = order
            if not order:
                rec.update(failure=None, ranked=[])
                continue
            prompt, cids = self.pick_input(qi, order)
            prompts.append(prompt)
            metas.append((qi, cids))

        def on_pick(n, r):
            qi, cids = metas[n]
            rec = store[qi]
            rec["tokens"]["pick"] = tok(r)
            j = r.json
            if not result_ok(r) or not isinstance(j, dict) or not isinstance(j.get("ranked"), list):
                rec.update(failure="llm_failed", error="pick: " + (fail_text(r) if not result_ok(r) else "ranked 가 없다"))
                return
            allowed, ranked = set(cids), []
            for c in j["ranked"]:
                if isinstance(c, str) and c in allowed and c not in ranked:
                    ranked.append(c)
            ranked = ranked[:PICK_MAX]
            strong = None                                           # None: 응답에 strong 키가 없다. []: 하나도 고르지 않았다
            if isinstance(j.get("strong"), list):
                said = {c for c in j["strong"] if isinstance(c, str)}
                strong = [c for c in ranked if c in said]            # 입력에 있던 cid 이고 ranked 에 남은 것만, ranked 순서로
            rec.update(failure=None, ranked=ranked, strong=strong)

        self.caller.many("pick", prompts, on_pick)

    # -- write
    def write_many(self, items: list[tuple[int, int]], trap=False) -> list[dict]:
        """items = [(a 문단, b 문단)]. 결과마다 {"card","reason","dropped_items","tokens","failed"}."""
        outs = [{"card": None, "reason": "incomplete", "dropped_items": 0, "tokens": 0, "failed": False} for _ in items]
        prompts = [render(self.prompt("write"), {"a": self.para(a), "b": self.para(b)}) for a, b in items]

        def on_result(n, r):
            o = outs[n]
            o["tokens"] = tok(r)
            j = r.json
            if not result_ok(r) or not isinstance(j, dict) or "card" not in j:
                o.update(reason="llm_failed", failed=True, error=fail_text(r) if not result_ok(r) else "card 키가 없다")
                return
            a, b = items[n]
            card, reason, dropped = check_card(j["card"], self.segs[a]["text"], self.segs[b]["text"])
            o.update(card=card, reason=reason, dropped_items=dropped)

        self.caller.many("write", prompts, on_result, **({"trap": True} if trap else {}))
        return outs


# ---------------------------------------------------------------- candidates

def direction_failure(side_status, selected, sel_failed, run, target_pid, rank, top_n) -> str | None:
    if side_status in ("unmatched", "no_segment"):
        return "unmatched"
    if side_status == "same_subject":
        return "same_subject"
    if sel_failed:
        return "llm_failed"
    if not selected:
        return "not_selected"
    if run is None or run["failure"] == "incomplete":
        return "incomplete"
    if run["failure"] == "llm_failed":
        return "llm_failed"
    if target_pid not in set(run["ranked"]):
        return "not_in_top_n" if rank is None or rank > top_n else "not_picked"
    return None


def frac(n, d):
    return n / d if d else None


def summarize_candidates(rows: list[dict], cfg, complete: bool, warnings, tokens) -> dict:
    dirs = [(r, d) for r in rows for d in R.DIRS]
    n = len(dirs)
    fails = Counter(r["directions"][d]["failure"] for r, d in dirs if r["directions"][d]["failure"])
    hits = sum(1 for r, d in dirs if r["directions"][d]["failure"] is None)
    ranks = [r["directions"][d]["rank"] for r, d in dirs]
    pr = [r["directions"][d]["pick_rank"] for r, d in dirs]
    out = {"config": cfg["name"], "complete": complete, "n_pairs": len(rows), "n_directions": n,
           "primary_hit": frac(hits, n), "hits": hits,
           "fail_reasons": {k: fails.get(k, 0) for k in ("not_selected", "not_in_top_n", "not_picked", "unmatched")} | {k: v for k, v in fails.items() if k not in ("not_selected", "not_in_top_n", "not_picked", "unmatched")},
           "rank_hit": {str(k): frac(sum(1 for x in ranks if x is not None and x <= k), n) for k in RANK_KS},
           "pick_rank": {"top1": frac(sum(1 for x in pr if x == 1), n), "top3": frac(sum(1 for x in pr if x is not None and x <= 3), n),
                         "top10": frac(sum(1 for x in pr if x is not None and x <= PICK_MAX), n)},
           "tokens": tokens, "warnings": warnings}
    has_family = any("same_family" in r["pair"] for r in rows)
    groups = {"lexical_overlap": lambda r: str(r["pair"].get("lexical_overlap", "unknown"))}
    if has_family:
        groups["same_family"] = lambda r: str(r["pair"].get("same_family", "unknown")).lower()
    with_strong = [(r, d) for r, d in dirs if r["directions"][d].get("strong") is not None]
    if with_strong:                                          # strong 키가 있는 pick 응답이 하나라도 있을 때만
        per_q = {}
        for r, d in with_strong:
            per_q[r["directions"][d]["query_pid"]] = len(r["directions"][d]["strong"])
        dist = Counter("3+" if k >= 3 else str(k) for k in per_q.values())
        out["strong"] = {"directions_with_strong": len(with_strong),
                         "target_in_strong": sum(1 for r, d in with_strong if r["directions"][d]["target_pid"] in set(r["directions"][d]["strong"])),
                         "queries": len(per_q), "per_query_count": {k: dist.get(k, 0) for k in ("0", "1", "2", "3+")}}
    out["by"] = {}
    for key, fn in groups.items():
        g = defaultdict(list)
        for r in rows:
            g[fn(r)].extend(r["directions"][d]["failure"] is None for d in R.DIRS)
        out["by"][key] = {k: {"queries": len(v), "hit": frac(sum(v), len(v))} for k, v in sorted(g.items())}
    sel = [r for r in rows if str(r["pair"].get("lexical_overlap")) == "low" and (not has_family or r["pair"].get("same_family") is False)]
    v = [r["directions"][d]["failure"] is None for r in sel for d in R.DIRS]
    out["hard_subset"] = {"label": "same_family=false & lexical_overlap=low" if has_family else "lexical_overlap=low",
                          "queries": len(v), "hit": frac(sum(v), len(v))}
    return out


def run_candidates(cfg, segs, vecs, root, pairs, llm, out: Path, embed_fn=None, log=print):
    out = Path(out)
    validate_prompts(cfg, ("select", "gen", "pick"))
    calllog = CallLog(out / "calls.jsonl")
    pipe = Pipeline(cfg, segs, vecs, llm, calllog, embed_fn, log)
    warnings: list[str] = []
    sides = R.pair_sides(pairs, segs, root, warnings)
    top_n = int(cfg["pick"]["top_n"])
    rows = []
    for sd in sides:
        dirs = {}
        for d, q, t in (("a->b", sd["ia"], sd["ib"]), ("b->a", sd["ib"], sd["ia"])):
            dirs[d] = {"q": q, "t": t, "query_pid": qid_of(segs[q]) if q is not None else None,
                       "target_pid": qid_of(segs[t]) if t is not None else None,
                       "failure": "incomplete", "rank": None, "pick_rank": None, "ranked": [], "strong": None}
        rows.append({"id": sd["pair"].get("id", "?"), "pair": sd["pair"], "status": sd["status"], "directions": dirs})
    sel_store, run_store = {}, {}
    complete = False
    try:
        ok_dirs = [(r["status"], dd) for r in rows for dd in r["directions"].values() if r["status"] == "ok"]
        paths = sorted({segs[dd["q"]]["path"] for _, dd in ok_dirs})
        pipe.select_notes(paths, sel_store)
        queries = sorted({dd["q"] for _, dd in ok_dirs
                          if dd["q"] in sel_store[segs[dd["q"]]["path"]]["queries"]}, key=lambda i: qid_of(segs[i]))
        pipe.run_queries(queries, run_store)
        complete = True
    finally:
        for r in rows:
            for dd in r["directions"].values():
                if r["status"] == "ok":
                    ss = sel_store.get(segs[dd["q"]]["path"])
                    selected = ss is not None and not ss["pending"] and dd["q"] in ss["queries"]
                    run = run_store.get(dd["q"])
                    if ss is None or ss["pending"]:
                        dd["failure"] = "incomplete"
                        continue
                    if run and run["order"] is not None:
                        dd["rank"] = R.rank_of(run["order"], dd["t"])
                    dd["failure"] = direction_failure("ok", selected, ss["failed"], run, dd["target_pid"], dd["rank"], top_n)
                    if run and run["failure"] is None:
                        dd["ranked"] = run["ranked"]
                        dd["strong"] = run["strong"]
                        dd["pick_rank"] = run["ranked"].index(dd["target_pid"]) + 1 if dd["target_pid"] in run["ranked"] else None
                else:
                    dd["failure"] = direction_failure(r["status"], False, False, None, None, None, top_n)
        tokens = {"select": sum(v["tokens"] for v in sel_store.values()), "gen": sum(v["tokens"]["gen"] for v in run_store.values()),
                  "pick": sum(v["tokens"]["pick"] for v in run_store.values())}
        tokens["total"] = sum(tokens.values())
        saved = [{"id": r["id"], "status": r["status"], **{k: r["pair"][k] for k in ("lexical_overlap", "same_family", "confidence") if k in r["pair"]},
                  "directions": {d: {k: v for k, v in dd.items() if k not in ("q", "t")} for d, dd in r["directions"].items()}} for r in rows]
        dump(out / "candidates.json", {"config": cfg["name"], "complete": complete, "pairs": saved})
        summ = summarize_candidates(rows, cfg, complete, warnings, tokens)
        dump(out / "summary-candidates.json", summ)
        calllog.save()
    return summ, saved


# ---------------------------------------------------------------- cards

def run_cards(cfg, segs, root, cand: dict, llm, out: Path, traps=None, embed_fn=None, log=print):
    out = Path(out)
    validate_prompts(cfg, ("write",))
    calllog = CallLog(out / "calls.jsonl")
    pipe = Pipeline(cfg, segs, np.zeros((0, 0), dtype=np.float32), llm, calllog, embed_fn, log)
    idx = pipe.index_of
    per_query = int(cfg["write"]["per_query"])
    require_strong = bool(cfg["write"]["require_strong"])
    targets, picked, strongs = defaultdict(set), {}, {}
    for r in cand["pairs"]:
        for dd in r["directions"].values():
            if dd.get("ranked") and dd["query_pid"] in idx:
                picked[dd["query_pid"]] = dd["ranked"]
                strongs[dd["query_pid"]] = dd.get("strong")
                targets[dd["query_pid"]].add(dd["target_pid"])
    items, meta, skipped = [], [], []
    for q in sorted(picked):
        chosen, why = choose_cands(picked[q], strongs[q], per_query, require_strong)
        if why:
            skipped.append({"query_pid": q, "cand_pid": picked[q][0], "pick_rank": 1, "dropped_items": 0, "reason": why})
        for c in chosen:
            if c in idx:
                items.append((idx[q], idx[c]))
                meta.append((q, c, picked[q].index(c) + 1))
    trap_items, trap_ids, trap_unlocated = [], [], 0
    if traps is not None:
        warnings: list[str] = []
        for p in traps["pairs"]:
            _, ia = M.locate(segs, p["a"], root, warnings, f"{p.get('id', '?')}.a")
            _, ib = M.locate(segs, p["b"], root, warnings, f"{p.get('id', '?')}.b")
            if ia is None or ib is None:
                trap_unlocated += 1
            else:
                trap_items.append((ia, ib))
                trap_ids.append(p.get("id", "?"))
    outs, trap_outs = [], []
    try:
        outs = pipe.write_many(items)
        trap_outs = pipe.write_many(trap_items, trap=True) if trap_items else []
    finally:
        calllog.save()
    cards, cards_meta, dropped = [], {}, []
    for (a, b), (q, c, k), o in zip(items, meta, outs):
        base = {"query_pid": q, "cand_pid": c, "pick_rank": k, "dropped_items": o["dropped_items"]}
        if o["card"] is None:
            dropped.append({**base, "reason": o["reason"], **({"error": o["error"]} if o.get("error") else {})})
            continue
        cid = card_id_of(q, c)
        cards.append({"card_id": cid, "a": pipe.para(a), "b": pipe.para(b), "card": o["card"]})
        cards_meta[cid] = {**base, "is_gold_target": c in targets[q]}
    dropped.extend(skipped)
    cards.sort(key=lambda x: x["card_id"])
    dump(out / "cards.json", cards)
    dump(out / "cards-meta.json", cards_meta)
    dump(out / "cards-dropped.json", dropped)
    n_calls = len(items)
    failed = sum(1 for o in outs if o["failed"])
    summ = {"config": cfg["name"], "write_calls": n_calls, "cards": len(cards), "card_rate": frac(len(cards), n_calls - failed),
            "llm_failed": failed, "dropped_reasons": dict(Counter(x["reason"] for x in dropped)),
            "dropped_items_total": sum(o["dropped_items"] for o in outs),
            "cards_gold_target": sum(1 for m in cards_meta.values() if m["is_gold_target"]), "trap": None}
    if require_strong:
        n_q = len(picked)
        wrote = len({m[0] for m in meta})
        summ.update({"not_strong": sum(1 for x in skipped if x["reason"] == "not_strong"),
                     "no_strong_field": sum(1 for x in skipped if x["reason"] == "no_strong_field"),
                     "queries": n_q, "queries_written": wrote, "write_query_rate": frac(wrote, n_q)})
    if traps is not None:
        tc = []
        for (a, b), o, tid in zip(trap_items, trap_outs, trap_ids):
            if o["card"] is not None:
                tc.append({"card_id": card_id_of(pipe.segs[a]["id"], pipe.segs[b]["id"]), "trap_id": tid, "a": pipe.para(a), "b": pipe.para(b), "card": o["card"]})
        tc.sort(key=lambda x: x["card_id"])
        dump(out / "cards-traps.json", tc)
        tf = sum(1 for o in trap_outs if o["failed"])
        valid = len(trap_outs) - tf
        summ["trap"] = {"traps": len(traps["pairs"]), "unlocated": trap_unlocated, "write_calls": len(trap_outs), "llm_failed": tf,
                        "cards": len(tc), "trap_refusal_rate": frac(valid - len(tc), valid),
                        "refusal_reasons": dict(Counter(o["reason"] for o in trap_outs if o["card"] is None))}
    dump(out / "summary-cards.json", summ)
    return summ


# ---------------------------------------------------------------- cost

def pick_notes(segs, n: int) -> list[str]:
    """다른 과목의 임베딩 대상 문단이 있는 노트 중 경로 해시 순으로 n개."""
    subj_of: dict[str, str] = {}
    for s in segs:
        if s["embedded"]:
            subj_of.setdefault(s["path"], s["subject"])
    subjects = set(subj_of.values())
    ok = [p for p, sub in subj_of.items() if len(subjects - {sub}) > 0]
    ok.sort(key=lambda p: sha(p))
    return ok[:n]


def read_note_list(path, segs) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        items = data["notes"] if isinstance(data, dict) else data
        items = [i["path"] if isinstance(i, dict) else i for i in items]
    except (ValueError, KeyError, TypeError):
        items = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    known = {s["path"] for s in segs}
    out = [seg_mod.nfc(i) for i in items]
    bad = [p for p in out if p not in known]
    if bad:
        raise SystemExit(f"문단 목록에 없는 노트: {bad[:3]}")
    return out


def estimate_note(cfg, select_tokens: int, q: int, avg: dict) -> dict:
    n_write = min(int(cfg["write"]["per_note"]), q * int(cfg["write"]["per_query"]))
    parts = {"select": select_tokens, "gen": q * avg["gen"], "pick": q * avg["pick"], "write": n_write * avg["write"]}
    return {"queries": q, "write_calls": n_write, "stages": parts, "total": sum(parts.values())}


def stats(v: list[float]) -> dict:
    return {"mean": statistics.mean(v), "median": statistics.median(v), "max": max(v)} if v else {"mean": None, "median": None, "max": None}


def run_cost(cfg, segs, vecs, llm, out: Path, notes: list[str], full_notes=0, embed_fn=None, log=print):
    out = Path(out)
    validate_prompts(cfg, ("select", "gen", "pick", "write") if full_notes else ("select",))
    done = CallLog(out / "calls.jsonl")                      # candidates·cards 가 남긴 실제 토큰 기록
    avg, counts = {}, {}
    for st in ("gen", "pick", "write"):
        m, n = done.mean_tokens(st)
        if st == "gen" and cfg["rank"]["mode"] == "orig":
            m, n = 0.0, 0
        if m is None:
            raise SystemExit(f"{out / 'calls.jsonl'} 에 {st} 호출 기록이 없다. 먼저 candidates{' 와 cards' if st == 'write' else ''} 를 돌린다")
        avg[st], counts[st] = m, n
    work = CallLog(out / "calls-cost.jsonl")                 # 이 명령이 직접 부른 호출은 따로 둔다(평균을 흔들지 않게)
    pipe = Pipeline(cfg, segs, vecs, llm, work, embed_fn, log)
    sel: dict = {}
    result = {"config": cfg["name"], "select_mode": cfg["select"]["mode"], "n_notes": len(notes), "avg_tokens_per_call": avg, "calls_averaged": counts}
    rows, full = [], []
    try:
        pipe.select_notes(notes, sel)
        for p in notes:
            e = estimate_note(cfg, sel[p]["tokens"], len(sel[p]["queries"]), avg)
            rows.append({"path": p, **e})
        for p in notes[:full_notes]:
            qs = sel[p]["queries"]
            runs: dict = {}
            pipe.run_queries(qs, runs)
            asks = [(q, pipe.index_of[c]) for q in sorted(qs, key=lambda i: qid_of(segs[i]))
                    for c in runs[q]["ranked"][:int(cfg["write"]["per_query"])]]
            asks = asks[:int(cfg["write"]["per_note"])]
            wo = pipe.write_many(asks) if asks else []
            actual = {"select": sel[p]["tokens"], "gen": sum(r["tokens"]["gen"] for r in runs.values()),
                      "pick": sum(r["tokens"]["pick"] for r in runs.values()), "write": sum(o["tokens"] for o in wo)}
            est = next(r for r in rows if r["path"] == p)
            full.append({"path": p, "queries": len(qs), "write_calls": len(wo), "actual_stages": actual, "actual_total": sum(actual.values()),
                         "estimate_total": est["total"], "ratio": frac(sum(actual.values()), est["total"])})
    finally:
        work.save()
        totals = [r["total"] for r in rows]
        result["per_note"] = stats(totals)
        result["stage_mean"] = {st: statistics.mean(r["stages"][st] for r in rows) if rows else None for st in ("select", "gen", "pick", "write")}
        t = sum(v for v in result["stage_mean"].values() if v) if rows else 0
        result["stage_share"] = {st: (v / t if t and v is not None else None) for st, v in result["stage_mean"].items()}
        result["notes"] = rows
        result["queries_per_note"] = stats([r["queries"] for r in rows])
        if full_notes:
            result["full"] = {"notes": full, "actual_total_mean": statistics.mean(f["actual_total"] for f in full) if full else None,
                              "estimate_total_mean": statistics.mean(f["estimate_total"] for f in full) if full else None}
        dump(out / "summary-cost.json", result)
    return result


# ---------------------------------------------------------------- notes

NOTE_WAVE = 10                                   # 한 번에 단계별로 묶어 돌리는 노트 수. 중간에 멈춰도 끝난 묶음의 노트는 남는다


def limit_notes(notes: list[str], limit) -> list[str]:
    """--limit M: 경로 해시 순으로 정렬해 앞 M개(같은 목록이면 늘 같은 노트)."""
    notes = list(dict.fromkeys(notes))
    if limit is None:
        return notes
    return sorted(notes, key=sha)[:int(limit)]


def run_note_wave(pipe: Pipeline, paths: list[str]) -> tuple[list[dict], list[dict]]:
    """노트 묶음 하나를 select -> gen·rank·pick -> write 순으로, 단계마다 묶음 전체를 한꺼번에 호출해 돌린다. 노트당 기록과 카드를 낸다."""
    cfg, segs = pipe.cfg, pipe.segs
    per_query, per_note = int(cfg["write"]["per_query"]), int(cfg["write"]["per_note"])
    require_strong = bool(cfg["write"]["require_strong"])
    sel: dict = {}
    pipe.select_notes(paths, sel)
    queries = [qi for p in paths if not sel[p]["failed"] for qi in sel[p]["queries"]]
    runs: dict = {}
    pipe.run_queries(queries, runs)
    plans, asks = {}, []
    for p in paths:
        skipped, pairs, used_b = [], [], set()
        if sel[p]["failed"]:
            skipped.append("select_failed")
        qs = [] if sel[p]["failed"] else sel[p]["queries"]
        strong_queries = sum(1 for qi in qs if runs[qi]["strong"] and runs[qi]["ranked"][0] in runs[qi]["strong"])
        for qi in qs:                                                          # select 가 돌려준 순서(all 이면 문단 순서)
            if len(pairs) >= per_note:
                break
            run = runs[qi]
            if run["failure"] is not None:
                skipped.append("pick_failed")
                continue
            if not run["ranked"]:
                skipped.append("no_candidates")
                continue
            chosen, why = choose_cands(run["ranked"], run["strong"], per_query, require_strong)
            if why:
                skipped.append(why)
            for c in chosen:
                if len(pairs) >= per_note:
                    break
                b = pipe.index_of[c]
                if b in used_b:
                    skipped.append("dup_b")
                    continue
                if (qi, b) in pairs:
                    skipped.append("dup_pair")
                    continue
                used_b.add(b)
                pairs.append((qi, b))
        plans[p] = {"pairs": pairs, "skipped": skipped, "strong_queries": strong_queries, "start": len(asks)}
        asks.extend(pairs)
    outs = pipe.write_many(asks) if asks else []
    recs, cards = [], []
    for p in paths:
        pl = plans[p]
        wo = outs[pl["start"]:pl["start"] + len(pl["pairs"])]
        qs = [] if sel[p]["failed"] else sel[p]["queries"]
        ids, dropped = [], list(pl["skipped"])
        for (a, b), o in zip(pl["pairs"], wo):
            if o["card"] is None:
                dropped.append(o["reason"])
                continue
            cid = card_id_of(qid_of(segs[a]), qid_of(segs[b]))
            ids.append(cid)
            cards.append({"note": p, "query_pid": qid_of(segs[a]), "cand_pid": qid_of(segs[b]),
                          "card": {"card_id": cid, "a": pipe.para(a), "b": pipe.para(b), "card": o["card"]}})
        toks = {"select": sel[p]["tokens"], "gen": sum(runs[q]["tokens"]["gen"] for q in qs), "pick": sum(runs[q]["tokens"]["pick"] for q in qs),
                "write": sum(o["tokens"] for o in wo)}
        toks["total"] = sum(toks.values())
        idx = pipe.note_paragraphs(p)
        recs.append({"path": p, "subject": segs[idx[0]]["subject"] if idx else None, "paragraphs": len(idx),
                     "queries": [qid_of(segs[q]) for q in qs], "strong_queries": pl["strong_queries"], "write_calls": len(wo),
                     "cards": ids, "dropped": dropped, "tokens": toks,
                     "failed": bool(sel[p]["failed"] or any(runs[q]["failure"] is not None for q in qs) or any(o["failed"] for o in wo)),
                     "_write_failed": sum(1 for o in wo if o["failed"])})
    return recs, cards


def summarize_notes(cfg, recs: list[dict], planned: int, complete: bool) -> dict:
    n = len(recs)
    with_card = sum(1 for r in recs if r["cards"])
    calls = sum(r["write_calls"] for r in recs)
    n_cards = sum(len(r["cards"]) for r in recs)
    wfail = sum(r["_write_failed"] for r in recs)
    dist = Counter("3+" if len(r["cards"]) >= 3 else str(len(r["cards"])) for r in recs)
    tot = [r["tokens"]["total"] for r in recs]
    reasons = Counter(x for r in recs for x in r["dropped"])
    return {"config": cfg["name"], "complete": complete, "n_notes_planned": planned, "n_notes": n,
            "notes_with_card": frac(with_card, n), "notes_with_card_count": with_card,
            "cards_per_note": {k: dist.get(k, 0) for k in ("0", "1", "2", "3+")},
            "tokens_per_note": stats(tot),
            "stage_mean": {st: (statistics.mean(r["tokens"][st] for r in recs) if recs else None) for st in ("select", "gen", "pick", "write")},
            "queries_per_note": stats([len(r["queries"]) for r in recs]),
            "strong_queries_total": sum(r["strong_queries"] for r in recs),
            "write_calls": calls, "cards": n_cards, "card_rate": frac(n_cards, calls - wfail), "llm_failed_writes": wfail,
            "failed_notes": sum(1 for r in recs if r["failed"]), "dropped_reasons": dict(reasons),
            "require_strong": bool(cfg["write"]["require_strong"])}


def run_notes(cfg, segs, vecs, llm, out: Path, notes: list[str], embed_fn=None, log=print):
    """노트마다 select -> (질의마다 gen -> rank -> pick) -> 질의 순서대로 write.per_note 장까지 write -> 규칙 검사. 노트 NOTE_WAVE 개씩 단계별로 묶어 부른다."""
    out = Path(out)
    validate_prompts(cfg, ("select", "gen", "pick", "write"))
    calllog = CallLog(out / "calls-notes.jsonl")
    pipe = Pipeline(cfg, segs, vecs, llm, calllog, embed_fn, log)
    notes = list(dict.fromkeys(notes))
    recs, cards, complete = [], [], False
    try:
        for lo in range(0, len(notes), NOTE_WAVE):
            r, c = run_note_wave(pipe, notes[lo:lo + NOTE_WAVE])
            recs.extend(r)
            cards.extend(c)
            log(f"노트 {len(recs)}/{len(notes)} 끝")
        complete = True
    finally:
        calllog.save()
        cards.sort(key=lambda x: x["card"]["card_id"])
        dump(out / "note-cards.json", [c["card"] for c in cards])
        dump(out / "note-cards-meta.json", {c["card"]["card_id"]: {"note": c["note"], "query_pid": c["query_pid"], "cand_pid": c["cand_pid"]} for c in cards})
        dump(out / "notes.json", [{k: v for k, v in r.items() if not k.startswith("_")} for r in recs])
        summ = summarize_notes(cfg, recs, len(notes), complete)
        dump(out / "summary-notes.json", summ)
    return summ


# ---------------------------------------------------------------- summary

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_summary(out: Path, log=print):
    out = Path(out)
    c, k, t = (load_json(out / n) for n in ("summary-candidates.json", "summary-cards.json", "summary-cost.json"))
    res = {"candidates": None, "cards": None, "cost": None, "card_precision": None}      # 카드 정밀도는 판정 스크립트가 낸다
    if c:
        res["candidates"] = {"primary_hit": c["primary_hit"], "n_directions": c["n_directions"], "fail_reasons": c["fail_reasons"],
                             "rank_hit": c["rank_hit"], "complete": c.get("complete")}
    if k:
        res["cards"] = {"cards": k["cards"], "write_calls": k["write_calls"], "card_rate": k["card_rate"], "cards_gold_target": k["cards_gold_target"],
                        "trap_refusal_rate": (k.get("trap") or {}).get("trap_refusal_rate")}
    if t:
        res["cost"] = {"tokens_per_note_mean": t["per_note"]["mean"], "median": t["per_note"]["median"], "max": t["per_note"]["max"]}
    f = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    log(f"{'기준':<14}{'항목':<28}값")
    if c:
        log(f"{'후보':<14}{'방향별 적중 비율':<28}{f(c['primary_hit'])}  ({c['hits']}/{c['n_directions']})")
        log(f"{'':<14}{'실패 이유':<28}{c['fail_reasons']}")
    if k:
        log(f"{'카드':<14}{'낸 카드 수 / write 호출':<28}{k['cards']} / {k['write_calls']}")
        log(f"{'':<14}{'정답 목표였던 카드':<28}{k['cards_gold_target']}")
        log(f"{'':<14}{'함정 거름 비율':<28}{f((k.get('trap') or {}).get('trap_refusal_rate'))}")
        log(f"{'':<14}{'카드 정밀도':<28}(판정 스크립트가 낸다)")
    if t:
        log(f"{'비용':<14}{'노트당 토큰 평균':<28}{f(t['per_note']['mean'])}  (중앙값 {f(t['per_note']['median'])}, 최댓값 {f(t['per_note']['max'])})")
    dump(out / "summary.json", res)
    return res


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, config=True):
        p.add_argument("--config", type=Path, required=config)
        seg_mod.add_sample_args(p)
        p.add_argument("--run", default=None, help="회차 이름(LLM 캐시·예산 구분). 기본은 설정의 name")
        p.add_argument("--out", type=Path, required=True)

    c = sub.add_parser("candidates")
    c.add_argument("gold", type=Path)
    common(c)
    d = sub.add_parser("cards")
    d.add_argument("gold", type=Path)
    d.add_argument("--traps", type=Path, default=None)
    common(d)
    o = sub.add_parser("cost")
    common(o)
    o.add_argument("--notes", type=int, default=40)
    o.add_argument("--note-list", type=Path, default=None)
    o.add_argument("--full-notes", type=int, default=0)
    nt = sub.add_parser("notes")
    common(nt)
    g = nt.add_mutually_exclusive_group(required=True)
    g.add_argument("--note-list", type=Path, default=None)
    g.add_argument("--notes", type=int, default=None)
    nt.add_argument("--limit", type=int, default=None)
    s = sub.add_parser("summary")
    common(s, config=False)
    return ap


def make_llm(run: str):
    from experiments.analogy.llm import LLM
    return LLM(run=run)


def main(argv=None, llm=None, embedder=None, embed_fn=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "summary":
        run_summary(args.out)
        return 0
    cfg = load_config(args.config)
    run = args.run or cfg["name"]
    mk = lambda: llm if llm is not None else make_llm(run)
    if args.cmd == "candidates":
        validate_prompts(cfg, ("select", "gen", "pick"))
        segs, vecs, root = load_corpus(cfg, args.sample, args.tiers, embedder)
        _, pairs = R.load_gold(args.gold)
        summ, _ = run_candidates(cfg, segs, vecs, root, pairs, mk(), args.out, embed_fn)
        print(f"\n후보 적중(방향별) {summ['primary_hit']:.3f} ({summ['hits']}/{summ['n_directions']}), 실패 이유 {summ['fail_reasons']}")
        print(f"순위 단계 hit {summ['rank_hit']}, pick 안 목표 순위 {summ['pick_rank']}")
        print(f"토큰 {summ['tokens']}\n저장: {args.out}/candidates.json, summary-candidates.json, calls.jsonl")
    elif args.cmd == "cards":
        validate_prompts(cfg, ("write",))
        segs, _, root = load_corpus(cfg, args.sample, args.tiers, embedder)
        cand = load_json(args.out / "candidates.json")
        if cand is None:
            raise SystemExit(f"{args.out}/candidates.json 이 없다. 먼저 candidates 를 돌린다")
        traps = json.loads(args.traps.read_text(encoding="utf-8")) if args.traps else None
        summ = run_cards(cfg, segs, root, cand, mk(), args.out, traps, embed_fn)
        print(f"\nwrite {summ['write_calls']}회, 카드 {summ['cards']}개, 버린 이유 {summ['dropped_reasons']}, 정답 목표였던 카드 {summ['cards_gold_target']}")
        if summ["trap"]:
            print(f"함정 거름 비율 {summ['trap']['trap_refusal_rate']}  ({summ['trap']})")
    elif args.cmd == "notes":
        validate_prompts(cfg, ("select", "gen", "pick", "write"))
        segs, vecs, _ = load_corpus(cfg, args.sample, args.tiers, embedder)
        notes = read_note_list(args.note_list, segs) if args.note_list else pick_notes(segs, args.notes)
        notes = limit_notes(notes, args.limit)
        summ = run_notes(cfg, segs, vecs, mk(), args.out, notes, embed_fn)
        print(f"\n노트 {summ['n_notes']}개, 카드가 나온 노트 {summ['notes_with_card']} ({summ['notes_with_card_count']}개), 노트당 카드 수 {summ['cards_per_note']}")
        print(f"노트당 토큰 {json.dumps(summ['tokens_per_note'])}, 단계별 평균 {json.dumps(summ['stage_mean'], ensure_ascii=False)}")
        print(f"write {summ['write_calls']}회, 카드 {summ['cards']}개 (비율 {summ['card_rate']}), 버린 이유 {summ['dropped_reasons']}")
        print(f"저장: {args.out}/note-cards.json, note-cards-meta.json, notes.json, summary-notes.json, calls-notes.jsonl")
    else:
        validate_prompts(cfg, ("select",))
        segs, vecs, _ = load_corpus(cfg, args.sample, args.tiers, embedder)
        notes = read_note_list(args.note_list, segs) if args.note_list else pick_notes(segs, args.notes)
        res = run_cost(cfg, segs, vecs, mk(), args.out, notes, args.full_notes, embed_fn)
        print(f"\n노트 {res['n_notes']}개, 노트당 토큰 {json.dumps(res['per_note'])}")
        print(f"단계별 평균 {json.dumps(res['stage_mean'], ensure_ascii=False)}, 몫 {json.dumps(res['stage_share'])}")
        if "full" in res:
            print(f"실제 합계 평균 {res['full']['actual_total_mean']} / 추정 {res['full']['estimate_total_mean']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
