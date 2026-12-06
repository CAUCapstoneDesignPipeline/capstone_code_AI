"""E3 손글씨와 수식: 후보·설정별로 필기 쪽을 변환하고 세 판정 모델로 빠진 것과 지어낸 것을 본다.

  python -m experiments.ocr.run_e3 --inventory inv.json --pdf-root ROOT --work-dir OUT --round N \
      --prompt 변환지시문.md --instruction conversion.md [--set tune|confirm] [--dpi 150] [--half] \
      [--judge-dpi 110] [--candidates ...] [--limit N] [--workers 6] [--judge-workers 4] [--traps 20]

순서: 변환 → 정상 판정(변환에 쓴 모델과 같은 회사의 판정 모델은 뺀다) → 함정 문항 20개 생성·판정 →
      함정을 열에 아홉 이상 잡지 못한 판정 모델 제외 → 후보별 통과율(기준 3분의 2).
      함정의 바탕은 정상 판정에서 통과한 변환 결과만 쓰고, 바탕이 이미 true 였던 함정은 그 판정 모델의 집계에서 뺀다.
      변환 결과 안에 판정 지시문의 구분선이 있는 쪽은 판정하지 않고 따로 센다.
결과: OUT/e3/round-N/results.json (수치), failures.json (실패 이유와 notes, 쪽 id 포함), traps.json.
"""

import argparse
import sys
from pathlib import Path

from experiments import env
from experiments.ocr import common, engines, judge, render, traps, verdict
from experiments.ocr.verdict import JUDGES


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--prompt", required=True, help="변환 지시문 파일")
    ap.add_argument("--schema", help="응답 스키마 파일 (기본: 내장 스키마)")
    ap.add_argument("--label")
    ap.add_argument("--instruction", required=True, help="변환 판정 지시문 (스키마는 같은 이름 .schema.json)")
    ap.add_argument("--set", default="tune", choices=["tune", "confirm"])
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--judge-dpi", type=int, default=110)
    ap.add_argument("--candidates", nargs="+", default=list(engines.PROVIDERS), choices=engines.PROVIDERS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--traps", type=int, default=20)
    ap.add_argument("--token-budget", type=int, default=engines.DEFAULT_BUDGET)
    judge.add_judge_args(ap)
    a = ap.parse_args(argv)
    env.load_env()
    inv = common.load_inventory(a.inventory)
    samples = common.read_json(common.samples_path(a.work_dir))
    if not samples or samples["e3"].get("status") != "fixed":
        raise SystemExit("E3 표본이 확정되지 않았다 (run_presence 먼저)")
    items = samples["e3"][a.set][: a.limit]
    prompt, phash = engines.load_prompt(a.prompt)
    label = a.label or phash
    ins = judge.Instruction(a.instruction)
    SCHEMA = engines.load_schema(a.schema)
    ledger = engines.Ledger(a.work_dir, a.token_budget)
    js = judge.Judges(a.work_dir, a.codex_bin, a.copilot_bin)
    out_dir = Path(a.work_dir) / "e3" / f"round-{a.round}"
    cfg = {"dpi": a.dpi, "half": a.half, "prompt": phash, "label": label, "set": a.set}

    def finish(msg, code=2):
        print(msg)
        print(f"누적 토큰 {ledger.used()} / {a.token_budget}")
        return code

    # 1. 변환
    judge_img, conv = {}, {}                              # 쪽 id → 판정용 이미지 / {후보: 변환 결과}
    for it in items:
        pk = common.page_key(it["pdf"], it["page"])
        judge_img[pk] = render.render_page(common.resolve_pdf(a.pdf_root, inv[it["pdf"]]), it["pdf"], it["page"],
                                           a.judge_dpi, False, a.work_dir)[0]

    def convert(job):
        provider, it = job
        pk = common.page_key(it["pdf"], it["page"])
        imgs = render.render_page(common.resolve_pdf(a.pdf_root, inv[it["pdf"]]), it["pdf"], it["page"],
                                  a.dpi, a.half, a.work_dir)
        return engines.convert_page(provider, imgs, prompt, a.work_dir, ledger, unit=pk, cfg=cfg, schema=SCHEMA)

    jobs = [(p, it) for p in a.candidates for it in items]
    res, budget_msg = engines.run_parallel(convert, jobs, a.workers)
    stats = {p: {"pages": len(items), "converted": 0, "failed": 0} for p in a.candidates}
    for (p, it), r in zip(jobs, res):
        if r is None:
            continue
        pk = common.page_key(it["pdf"], it["page"])
        if r["ok"]:
            conv.setdefault(p, {})[pk] = r
            stats[p]["converted"] += 1
        else:
            stats[p]["failed"] += 1
    if budget_msg:
        return finish(budget_msg)

    page_meta = {common.page_key(it["pdf"], it["page"]): it for it in items}
    sep_skipped = []

    def ask_all(job_list):
        return js.ask_many([(j, ins, img, text) for (j, img, text) in job_list], a.judge_workers)

    try:
        # 2. 정상 판정 (변환에 쓴 모델과 같은 회사의 판정 모델은 뺀다)
        normal, jl, jk = {}, [], []
        for p in a.candidates:
            for pk, r in conv.get(p, {}).items():
                if ins.has_delimiter(r["markdown"]):
                    sep_skipped.append(f"{p}:{pk}")
                    continue
                for j in JUDGES:
                    if j != verdict.OWN_JUDGE[p]:
                        jl.append((j, judge_img[pk], r["markdown"]))
                        jk.append((p, pk, j))
        for (p, pk, j), r in zip(jk, ask_all(jl)):
            normal.setdefault(p, {}).setdefault(pk, {})[j] = r

        # 3. 함정: 바탕은 정상 판정에서 통과한 변환 결과
        pool = []
        for p in a.candidates:
            for pk, r in conv.get(p, {}).items():
                ans = normal.get(p, {}).get(pk, {})
                if verdict.page_passes(ans, sorted(ans)) is True:
                    pool.append({"id": f"{p}/{pk}", "pdf": page_meta[pk]["pdf"], "subject": page_meta[pk]["subject"],
                                 "conversion": r["markdown"], "page_key": pk})
        base_pool = pool if len(pool) >= 6 else []
        if not base_pool:                                      # 통과한 바탕이 모자라면 변환된 것 전부 (바탕 판정으로 거른다)
            base_pool = [{"id": f"{p}/{pk}", "pdf": page_meta[pk]["pdf"], "subject": page_meta[pk]["subject"],
                          "conversion": r["markdown"], "page_key": pk}
                         for p in a.candidates for pk, r in conv.get(p, {}).items() if not ins.has_delimiter(r["markdown"])]
        tl = traps.make_traps(base_pool, samples["seed"], a.round, a.traps)
        by_id = {b["id"]: b for b in base_pool}
        jl, jk = [], []
        for t in tl:
            base = by_id[t["page"]]
            for j in JUDGES:
                jl.append((j, judge_img[base["page_key"]], t["conversion"]))       # 함정
                jk.append((t["id"], j, "trap"))
                jl.append((j, judge_img[base["page_key"]], base["conversion"]))   # 바탕의 정상 판정 (캐시되어 있으면 다시 안 부른다)
                jk.append((t["id"], j, "base"))
        answers = {}
        for (tid, j, which), r in zip(jk, ask_all(jl)):
            answers.setdefault(tid, {}).setdefault(which, {})[j] = r
    except judge.JudgeLimit as e:
        return finish(f"판정 중단: {e}. 같은 명령을 다시 돌리면 받은 응답은 다시 부르지 않는다.")

    # 4. 집계
    rows = {j: [(t["kind"], answers[t["id"]]["trap"][j], answers[t["id"]]["base"][j]) for t in tl] for j in JUDGES}
    rates = verdict.judge_quality(rows)
    valid = verdict.valid_judges(rates)
    round_ok = len(valid) >= 2
    cand_out, failures = {}, {}
    for p in a.candidates:
        ev = verdict.evaluate(p, normal.get(p, {}), valid)
        ev["conversion"] = stats[p]
        ev["unconverted_counted_as_fail"] = stats[p]["pages"] - len(normal.get(p, {}))
        if ev["status"] == "판정됨":                           # 변환 실패와 판정 제외 쪽은 분모에 넣는다
            ev["pass_rate_all"] = ev["passed"] / stats[p]["pages"] if stats[p]["pages"] else 0.0
            ev["meets"] = ev["pass_rate_all"] >= verdict.PASS_RATE
        cand_out[p] = {k: v for k, v in ev.items() if k != "pass_by_page"}
        failures[p] = {"summary": {k: ev.get(k) for k in ("failure_by_page", "failure_by_judge")},
                       "pages": [{"page": pk, "passed": ev.get("pass_by_page", {}).get(pk),
                                  "judges": {j: normal[p][pk].get(j) for j in normal[p][pk]}}
                                 for pk in sorted(normal.get(p, {}))
                                 if ev["status"] == "판정됨" and not ev["pass_by_page"].get(pk)]}
    result = {"round": a.round, "config": cfg, "judge_trap_catch": rates, "valid_judges": valid,
              "round_status": "판정됨" if round_ok else "판정 불성립", "traps": len(tl),
              "separator_skipped": len(sep_skipped), "candidates": cand_out}
    common.write_json(out_dir / "results.json", result)
    common.write_json(out_dir / "failures.json", {"separator_skipped": sep_skipped, "candidates": failures})
    common.write_json(out_dir / "traps.json", [dict(t, answers=answers[t["id"]]) for t in tl])
    print(f"E3 round={a.round} set={a.set} dpi={a.dpi} half={a.half} prompt={label} traps={len(tl)} "
          f"separator_skipped={len(sep_skipped)}")
    print("판정 모델 함정 적중률: " + ", ".join(f"{j}={rates[j]:.2f}" for j in JUDGES) + f" | 유효 {len(valid)}개 -> {result['round_status']}")
    for p, ev in cand_out.items():
        if ev["status"] != "판정됨":
            print(f"  {p}: 판정 불성립 (쓸 수 있는 판정 모델 {len(ev['usable_judges'])}개)")
        else:
            print(f"  {p}: 통과 {ev['passed']}/{ev['conversion']['pages']} ({ev['pass_rate_all']:.2f}) meets={ev['meets']} "
                  f"실패 이유 {ev['failure_by_page']}")
    print(f"누적 토큰 {ledger.used()} / {a.token_budget}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
