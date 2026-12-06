"""E2 스캔과 인쇄물: 글자 층 글(정답)과 후보의 변환 결과를 견줘 틀린 글자의 비율을 센다.

  python -m experiments.ocr.run_e2 --inventory inv.json --pdf-root ROOT --work-dir OUT \
      --prompt 지시문.md [--label 이름] [--set tune|confirm] [--dpi 150] [--half] \
      [--candidates anthropic openai google] [--limit N] [--workers 6] [--token-budget 10000000]

결과: OUT/e2/results.json (설정별 요약), OUT/e2/pages-<설정 키>.json (쪽별 수치).
출력에는 수치와 불투명 id 만 쓴다. 변환 결과 글은 OUT/cache 에만 남는다.
기준: 편집 거리 CER 의 쪽 중앙값과 전체 합산이 모두 0.02 이하.
"""

import argparse
import sys
from pathlib import Path

from experiments import env
from experiments.ocr import cer, common, engines, render


def cfg_key(set_name, provider, model, dpi, half, prompt_hash) -> str:
    return common.sha("e2", set_name, provider, model, dpi, half, prompt_hash, n=10)


def run_config(a, inv, items, provider, prompt, prompt_hash, ledger):
    model = env.model_for(provider)
    SCHEMA = engines.load_schema(a.schema)
    cfg = {"dpi": a.dpi, "half": a.half, "prompt": prompt_hash, "label": a.label}

    def one(it):
        pdf_path = common.resolve_pdf(a.pdf_root, inv[it["pdf"]])
        unit = common.page_key(it["pdf"], it["page"])
        imgs = render.render_page(pdf_path, it["pdf"], it["page"], a.dpi, a.half, a.work_dir)
        ref = common.page_text(pdf_path, it["page"])
        r = engines.convert_page(provider, imgs, prompt, a.work_dir, ledger, unit=unit, cfg=cfg, schema=SCHEMA)
        row = {"page": unit, "ok": r["ok"], "error": r["error"], "tokens_in": r["tokens_in"],
               "tokens_out": r["tokens_out"], "seconds": r["seconds"], "unreadable": len(r["unreadable"])}
        if r["ok"]:
            row.update(cer.compare(ref, r["markdown"]))
            row["_hyp"], row["_ref"] = r["markdown"], ref          # 저장 전에 hyp 파일로 옮기고 지운다
        return row

    rows, budget_msg = engines.run_parallel(one, items, a.workers)
    done = [r for r in rows if r]
    agg = cer.aggregate([r for r in done if r["ok"]])
    summary = {"set": a.set, "provider": provider, "model": model, **cfg, "requested": len(items),
               "done": len(done), "failed": sum(1 for r in done if not r["ok"]), **agg,
               "budget_stopped": bool(budget_msg)}
    return summary, done, budget_msg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap)
    ap.add_argument("--prompt", required=True, help="변환 지시문 파일")
    ap.add_argument("--schema", help="응답 스키마 파일 (기본: 내장 스키마)")
    ap.add_argument("--label", help="지시문 버전 이름 (기본: 지시문 해시)")
    ap.add_argument("--set", default="tune", choices=["tune", "confirm"])
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--candidates", nargs="+", default=list(engines.PROVIDERS), choices=engines.PROVIDERS)
    ap.add_argument("--limit", type=int, help="앞에서부터 이 쪽 수만 (시험용)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--token-budget", type=int, default=engines.DEFAULT_BUDGET)
    a = ap.parse_args(argv)
    env.load_env()
    inv = common.load_inventory(a.inventory)
    samples = common.read_json(common.samples_path(a.work_dir))
    if not samples:
        raise SystemExit("samples.json 이 없다 (sample 먼저)")
    items = samples["e2"][a.set][: a.limit]
    prompt, phash = engines.load_prompt(a.prompt)
    a.label = a.label or phash
    ledger = engines.Ledger(a.work_dir, a.token_budget)
    res_path = Path(a.work_dir) / "e2" / "results.json"
    code = 0
    for provider in a.candidates:
        summary, rows, budget_msg = run_config(a, inv, items, provider, prompt, phash, ledger)
        key = cfg_key(a.set, provider, summary["model"], a.dpi, a.half, phash) + f"-n{len(items)}"
        with common.file_lock(res_path):
            allr = common.read_json(res_path, {})
            allr[key] = summary
            common.write_json(res_path, allr)
        common.write_json(Path(a.work_dir) / "e2" / f"hyp-{key}.json",
                          {r["page"]: {"hyp": r.pop("_hyp"), "ref": r.pop("_ref")} for r in rows if "_hyp" in r})
        common.write_json(Path(a.work_dir) / "e2" / f"pages-{key}.json", rows)
        fmt = lambda x: "-" if x is None else f"{x:.4f}"
        print(f"E2 {provider} set={a.set} dpi={a.dpi} half={a.half} prompt={a.label} pages={summary['done']}/{len(items)} "
              f"failed={summary['failed']} median_cer={fmt(summary.get('median_cer'))} pooled_cer={fmt(summary.get('pooled_cer'))} "
              f"median_bag={fmt(summary.get('median_bag_cer'))} pooled_bag={fmt(summary.get('pooled_bag_cer'))} "
              f"pass={summary.get('pass')}")
        if budget_msg:
            print(budget_msg)
            code = 2
            break
    print(f"누적 토큰 {ledger.used()} / {a.token_budget}")
    return code


if __name__ == "__main__":
    sys.exit(main())
