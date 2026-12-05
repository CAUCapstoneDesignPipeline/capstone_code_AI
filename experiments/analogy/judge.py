"""사람 대신 두 회사의 모델(google, openai)이 따로 판정하고, 둘 다 통과시킨 것만 인정한다.

  python -m experiments.analogy.judge items <쌍파일.json> [--sample S --tiers T] --prefix P --out items.json
      쌍 파일의 문단을 찾아 [{item_id, a, b}] 로 만든다. 쌍 파일의 다른 정보(idea, mapping, kind ...)는 넣지 않는다.
  python -m experiments.analogy.judge pairs --items a.json [b.json ...] --instructions 지시문.md --out 폴더 [--run 이름]
      문단 쌍 판정. 지시문의 {{ITEM}} 을 {"a", "b"} JSON 으로 바꿔 보낸다 (a·b 순서는 item_id 해시로 결정적으로 뒤바꾼다).
      item_id 가 trap- 으로 시작하는 항목은 함정이다: 모델별로 통과시키지 않은 비율이 0.9 미만이면 trap_check = fail.
  python -m experiments.analogy.judge cards --cards cards.json --instructions 지시문.md --out 폴더 [--run 이름] [--shuffle-traps N]
      카드 판정. {{ITEM}} 을 {"a", "b", "card"} JSON 으로 바꿔 보낸다. --shuffle-traps 는 b 문단을 다른 카드의 것으로 바꿔친 함정 카드를 만든다.

판정 모델에는 지시문과 문단(과 카드)만 간다. item_id, 접두어, 함정 여부, 어떤 방법이 만들었는지는 가지 않는다.
접두어별 집계의 접두어는 item_id 의 첫 마디(첫 '-' 앞)다.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from experiments.analogy.llm import LLM

JUDGES = ("google", "openai")
TRAP_MIN = 0.9
PAIR_KEYS = ("same_structure", "helps_understanding")
CARD_KEYS = ("mapping_grounded", "difference_correct", "analogy_sound")
PLACEHOLDER = "{{ITEM}}"


def _h(s: str) -> bytes:
    return hashlib.sha256(s.encode("utf-8")).digest()


def swapped(item_id: str) -> bool:
    """a·b 순서를 바꿀지. item_id 해시로 결정적이다."""
    return _h(item_id)[0] % 2 == 1


def side_view(side: dict) -> dict:
    return {"subject": side.get("subject"), "heading_path": side.get("heading_path") or [], "text": side.get("text", "")}


def fill(instructions: str, payload: dict) -> str:
    if PLACEHOLDER not in instructions:
        raise ValueError(f"지시문에 {PLACEHOLDER} 자리 표시가 없다")
    head, _, tail = instructions.partition(PLACEHOLDER)
    return head + json.dumps(payload, ensure_ascii=False, indent=1) + tail


# ---------------------------------------------------------------- items

def build_items(pairs: list[dict], segs: list[dict], root: Path, prefix: str, warnings: list[str]) -> list[dict]:
    from experiments.analogy import measure as M
    items = []
    for p in pairs:
        pid = p.get("id", "?")
        found = []
        for name in ("a", "b"):
            _, idx = M.locate(segs, p[name], root, warnings, f"{pid}.{name}")
            found.append(idx)
        if None in found:
            warnings.append(f"{pid}: 문단을 찾지 못해 뺀다")
            continue
        items.append({"item_id": f"{prefix}-{pid}", "a": side_view(segs[found[0]]), "b": side_view(segs[found[1]])})
    return items


def cmd_items(args):
    from experiments.analogy import search as S
    from experiments.analogy import segment as seg_mod
    out = seg_mod.sample_out_dir(args.sample, args.tiers, S.OUT)
    root = seg_mod.load_sample(args.sample, args.tiers)[0] if args.sample else seg_mod.REFERENCES
    segs = S.load_segments(out)
    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))["pairs"]
    warnings: list[str] = []
    items = build_items(pairs, segs, root, args.prefix, warnings)
    ids = [i["item_id"] for i in items]
    if len(ids) != len(set(ids)):
        raise SystemExit("item_id 가 겹친다. 쌍 파일의 id 를 확인한다")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    for w in warnings:
        print("경고:", w, file=sys.stderr)
    print(f"항목 {len(items)}개 (쌍 {len(pairs)}개 중) -> {args.out}")


# ---------------------------------------------------------------- 판정 공통

def read_verdict(result, keys: tuple[str, ...]) -> dict:
    """한 모델의 응답 -> {status: ok|invalid, pass, <keys>, reason}. 읽지 못하면 invalid(통과 아님)."""
    if result is None:
        return {"status": "invalid", "pass": False, "reason": "응답 없음"}
    if result.error:
        return {"status": "invalid", "pass": False, "reason": f"호출 오류: {result.error}"}
    j = result.json
    if not isinstance(j, dict) or any(not isinstance(j.get(k), bool) for k in keys):
        return {"status": "invalid", "pass": False, "reason": "JSON 을 읽지 못함"}
    return {"status": "ok", "pass": all(j[k] for k in keys), **{k: j[k] for k in keys}, "reason": str(j.get("reason", ""))}


def judge_all(llm, prompts: list[str], tag: str, keys) -> dict[str, list[dict]]:
    """모델마다 같은 prompts 를 보낸다. 결과는 {모델: [verdict ...]} (prompts 순서)."""
    jobs = [(m, p, tag) for m in JUDGES for p in prompts]
    results = llm.map(jobs)
    n = len(prompts)
    return {m: [read_verdict(results[k * n + i], keys) for i in range(n)] for k, m in enumerate(JUDGES)}


def merge(ids: list[str], per_model: dict[str, list[dict]], id_key: str, pass_key: str) -> list[dict]:
    rows = []
    for i, x in enumerate(ids):
        row = {id_key: x}
        for m in JUDGES:
            v = per_model[m][i]
            row[m] = {"pass": v["pass"], "status": v["status"], "reason": v["reason"]}
        row[pass_key] = all(row[m]["pass"] for m in JUDGES)
        rows.append(row)
    return rows


def rate(num: int, den: int):
    return None if den == 0 else num / den


def trap_stats(rows: list[dict]) -> dict:
    """rows: 함정 항목의 merged 행. 모델별·합친 판정에서 통과시키지 않은 비율."""
    n = len(rows)
    out = {"n": n}
    for m in JUDGES:
        out[f"filtered_{m}"] = rate(sum(1 for r in rows if not r[m]["pass"]), n)
    out["filtered_combined"] = rate(sum(1 for r in rows if not r.get("pass", r.get("valid"))), n)
    return out


def trap_verdict(stats: dict) -> str:
    if not stats["n"]:
        return "n/a"
    return "fail" if any(stats[f"filtered_{m}"] < TRAP_MIN for m in JUDGES) else "pass"


def write_outputs(out: Path, per_model: dict, merged: list[dict], summary: dict, rows_by_model: dict):
    out.mkdir(parents=True, exist_ok=True)
    for m in JUDGES:
        (out / f"verdicts-{m}.json").write_text(json.dumps(rows_by_model[m], ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "verdicts.json").write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


def model_rows(ids, per_model, id_key, extra=None):
    return {m: [{id_key: x, **per_model[m][i], **(extra[i] if extra else {})} for i, x in enumerate(ids)] for m in JUDGES}


def pct(x):
    return "-" if x is None else f"{x:.0%}"


# ---------------------------------------------------------------- pairs

def run_pairs(items: list[dict], instructions: str, llm) -> tuple[dict, list[dict], dict, dict]:
    ids = [it["item_id"] for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError("item_id 가 겹친다")
    flips = [swapped(i) for i in ids]
    prompts = []
    for it, flip in zip(items, flips):
        a, b = (it["b"], it["a"]) if flip else (it["a"], it["b"])
        prompts.append(fill(instructions, {"a": side_view(a), "b": side_view(b)}))
    per_model = judge_all(llm, prompts, "judge-pair", PAIR_KEYS)
    merged = merge(ids, per_model, "item_id", "pass")
    rows_by_model = model_rows(ids, per_model, "item_id", [{"swapped": f} for f in flips])
    return rows_by_model, merged, summarize_pairs(merged, per_model), per_model


def summarize_pairs(merged: list[dict], per_model: dict) -> dict:
    by_prefix: dict[str, dict] = {}
    for i, r in enumerate(merged):
        g = by_prefix.setdefault(r["item_id"].split("-")[0], {"items": 0, "pass_google": 0, "pass_openai": 0, "pass_both": 0,
                                                              "invalid_google": 0, "invalid_openai": 0})
        g["items"] += 1
        for m in JUDGES:
            g[f"pass_{m}"] += r[m]["pass"]
            g[f"invalid_{m}"] += per_model[m][i]["status"] == "invalid"
        g["pass_both"] += r["pass"]
    n = len(merged)
    agree = sum(1 for r in merged if r["google"]["pass"] == r["openai"]["pass"])
    traps = [r for r in merged if r["item_id"].startswith("trap-")]
    kinds: dict[str, list] = {}
    for r in traps:
        parts = r["item_id"].split("-")
        kinds.setdefault(parts[1] if len(parts) > 1 else "", []).append(r)
    ts = trap_stats(traps)
    ts["by_kind"] = {k: trap_stats(v) for k, v in sorted(kinds.items())}
    return {"items": n, "by_prefix": by_prefix, "agreement": rate(agree, n), "traps": ts, "trap_check": trap_verdict(ts)}


def print_pairs(s: dict):
    print(f"{'접두어':10s} {'항목':>5s} {'google':>7s} {'openai':>7s} {'둘 다':>6s} {'invalid(g/o)':>13s}")
    for p, g in sorted(s["by_prefix"].items()):
        print(f"{p:10s} {g['items']:5d} {g['pass_google']:7d} {g['pass_openai']:7d} {g['pass_both']:6d} {g['invalid_google']:>6d}/{g['invalid_openai']:<6d}")
    print(f"두 모델 일치율 {pct(s['agreement'])}")
    t = s["traps"]
    if t["n"]:
        print(f"함정 {t['n']}개 걸러 냄: google {pct(t['filtered_google'])}  openai {pct(t['filtered_openai'])}  합친 판정 {pct(t['filtered_combined'])}  -> {s['trap_check']}")
        for k, v in t["by_kind"].items():
            print(f"  {k or '(종류 없음)':12s} {v['n']:4d}개  google {pct(v['filtered_google'])}  openai {pct(v['filtered_openai'])}  합친 {pct(v['filtered_combined'])}")


def cmd_pairs(args):
    items = []
    for f in args.items:
        items.extend(json.loads(f.read_text(encoding="utf-8")))
    instructions = args.instructions.read_text(encoding="utf-8")
    llm = LLM(run=args.run)
    rows_by_model, merged, summary, per_model = run_pairs(items, instructions, llm)
    write_outputs(args.out, per_model, merged, summary, rows_by_model)
    print_pairs(summary)
    print(f"저장: {args.out}")


# ---------------------------------------------------------------- cards

def shuffle_traps(cards: list[dict], n: int, warnings: list[str] | None = None) -> list[dict]:
    """실제 카드 n 개를 결정적으로 골라 b 문단을 다른 카드의 b 문단으로 바꿔친다. card 내용은 그대로다."""
    warnings = warnings if warnings is not None else []
    order = sorted(cards, key=lambda c: _h("pick|" + c["card_id"]))
    traps = []
    for c in order:
        if len(traps) >= n:
            break
        others = sorted((o for o in cards if o["card_id"] != c["card_id"] and o["b"].get("text") != c["b"].get("text")),
                        key=lambda o: _h("swap|" + c["card_id"] + "|" + o["card_id"]))
        if not others:
            warnings.append(f"{c['card_id']}: 바꿔칠 다른 b 문단이 없다")
            continue
        traps.append({**c, "card_id": f"trap-shuffle-{c['card_id']}", "b": others[0]["b"]})
    if len(traps) < n:
        warnings.append(f"함정 카드를 {n}개 만들지 못했다 ({len(traps)}개)")
    return traps


def run_cards(cards: list[dict], instructions: str, llm, n_traps: int = 0, warnings: list[str] | None = None):
    real_ids = [c["card_id"] for c in cards]
    if len(real_ids) != len(set(real_ids)):
        raise ValueError("card_id 가 겹친다")
    all_cards = cards + (shuffle_traps(cards, n_traps, warnings) if n_traps else [])
    ids = [c["card_id"] for c in all_cards]
    prompts = [fill(instructions, {"a": side_view(c["a"]), "b": side_view(c["b"]), "card": c["card"]}) for c in all_cards]
    per_model = judge_all(llm, prompts, "judge-card", CARD_KEYS)
    merged = merge(ids, per_model, "card_id", "valid")
    return model_rows(ids, per_model, "card_id"), merged, summarize_cards(merged, per_model), per_model


def summarize_cards(merged: list[dict], per_model: dict) -> dict:
    real = [(i, r) for i, r in enumerate(merged) if not r["card_id"].startswith("trap-")]
    traps = [r for r in merged if r["card_id"].startswith("trap-")]
    n = len(real)
    s = {"cards": n, "invalid_google": sum(per_model["google"][i]["status"] == "invalid" for i, _ in real),
         "invalid_openai": sum(per_model["openai"][i]["status"] == "invalid" for i, _ in real)}
    for m in JUDGES:
        s[f"pass_{m}"] = sum(r[m]["pass"] for _, r in real)
    s["valid"] = sum(r["valid"] for _, r in real)
    s["precision"] = rate(s["valid"], n)
    ts = trap_stats(traps)
    s["traps"] = ts
    s["trap_check"] = trap_verdict(ts)
    return s


def print_cards(s: dict):
    print(f"카드 {s['cards']}개: google 통과 {s['pass_google']}  openai 통과 {s['pass_openai']}  둘 다 {s['valid']}  정밀도 {pct(s['precision'])}"
          f"  invalid(g/o) {s['invalid_google']}/{s['invalid_openai']}")
    t = s["traps"]
    if t["n"]:
        print(f"바꿔치기 함정 {t['n']}개 걸러 냄: google {pct(t['filtered_google'])}  openai {pct(t['filtered_openai'])}  합친 {pct(t['filtered_combined'])}  -> {s['trap_check']}")


def cmd_cards(args):
    cards = json.loads(args.cards.read_text(encoding="utf-8"))
    instructions = args.instructions.read_text(encoding="utf-8")
    warnings: list[str] = []
    llm = LLM(run=args.run)
    rows_by_model, merged, summary, per_model = run_cards(cards, instructions, llm, args.shuffle_traps, warnings)
    write_outputs(args.out, per_model, merged, summary, rows_by_model)
    for w in warnings:
        print("경고:", w, file=sys.stderr)
    print_cards(summary)
    print(f"저장: {args.out}")


# ---------------------------------------------------------------- main

def main(argv=None):
    from experiments.analogy import segment as seg_mod
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("items", help="쌍 파일 -> 판정 항목")
    a.add_argument("pairs", type=Path)
    seg_mod.add_sample_args(a)
    a.add_argument("--prefix", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.set_defaults(fn=cmd_items)
    b = sub.add_parser("pairs", help="문단 쌍 판정")
    b.add_argument("--items", type=Path, nargs="+", required=True)
    b.add_argument("--instructions", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--run", default="judge-pairs")
    b.set_defaults(fn=cmd_pairs)
    c = sub.add_parser("cards", help="카드 판정")
    c.add_argument("--cards", type=Path, required=True)
    c.add_argument("--instructions", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--run", default="judge-cards")
    c.add_argument("--shuffle-traps", type=int, default=0)
    c.set_defaults(fn=cmd_cards)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
