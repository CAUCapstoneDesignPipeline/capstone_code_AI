"""E2·E3·E4 수치를 합쳐 summary.md (수치만)로 쓴다.

  python -m experiments.ocr.report --work-dir OUT

E4: 후보별 쪽당 입력·출력 토큰과 걸린 시간(중앙값, 최댓값), 120초를 넘는 호출 수.
calls.jsonl 의 쪽 단위 기록에서 (제공자, 모델, 쪽, 설정)마다 마지막 기록만 쓴다.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from experiments.ocr import common

LIMIT = 120


def e4_rows(calls_path) -> list[dict]:
    last = {}
    p = Path(calls_path)
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("page_call"):
                last[(r["provider"], r["model"], r["unit"], json.dumps(r["cfg"], sort_keys=True))] = r
    by = {}
    for (prov, model, _, cfgs), r in last.items():
        by.setdefault((prov, model, cfgs), []).append(r)
    out = []
    for (prov, model, cfgs), rs in sorted(by.items()):
        c = json.loads(cfgs)
        ok = [r for r in rs if r["ok"]]

        def stat(key, rows=ok):
            v = [r[key] for r in rows]
            return (statistics.median(v), max(v)) if v else (None, None)

        ti, to, sec = stat("tokens_in"), stat("tokens_out"), stat("seconds")
        out.append({"provider": prov, "model": model, "cfg": f"{c.get('label')}/{c.get('dpi')}/{'반' if c.get('half') else '전체'}", "pages": len(rs), "failed": len(rs) - len(ok),
                    "in_median": ti[0], "in_max": ti[1], "out_median": to[0], "out_max": to[1],
                    "sec_median": sec[0], "sec_max": sec[1],
                    "over_120s": sum(1 for r in rs if r.get("over_limit") or r["seconds"] > LIMIT)})
    return out


def _f(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def build(work_dir) -> str:
    w = Path(work_dir)
    L = ["# OCR 변환 실험 수치", ""]
    e2 = common.read_json(w / "e2" / "results.json", {})
    L += ["## E2 글자 오류율 (기준 0.02 이하, 중앙값과 합산 모두)", "",
          "| 표본 | 후보 | DPI | 반 나누기 | 지시문 | 쪽 | 실패 | CER 중앙 | CER 합산 | 보조 중앙 | 보조 합산 | 충족 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(e2.values(), key=lambda r: (r["set"], r["provider"], r["dpi"], str(r["label"]))):
        L.append(f"| {r['set']} | {r['provider']} | {r['dpi']} | {r['half']} | {r['label']} | {r['done']}/{r['requested']} | "
                 f"{r['failed']} | {_f(r.get('median_cer'))} | {_f(r.get('pooled_cer'))} | {_f(r.get('median_bag_cer'))} | "
                 f"{_f(r.get('pooled_bag_cer'))} | {r.get('pass')} |")
    L += ["", "## E3 판정 (통과한 쪽 3분의 2 이상)", ""]
    rounds = sorted((w / "e3").glob("round-*/results.json"), key=lambda p: int(p.parent.name.split("-")[1])) if (w / "e3").is_dir() else []
    for rp in rounds:
        r = common.read_json(rp)
        c = r["config"]
        L += [f"### 회차 {r['round']} (표본 {c['set']}, DPI {c['dpi']}, 반 나누기 {c['half']}, 지시문 {c['label']})", "",
              f"- 함정 {r['traps']}개, 구분선 때문에 건너뛴 쪽 {r['separator_skipped']}, 회차 상태 {r['round_status']}",
              "- 판정 모델 함정 적중률: " + ", ".join(f"{j} {v:.2f}" for j, v in r["judge_trap_catch"].items()), "",
              "| 후보 | 상태 | 통과/쪽 | 통과율 | 충족 | 실패 이유(쪽) |", "|---|---|---|---|---|---|"]
        for p, ev in r["candidates"].items():
            if ev["status"] != "판정됨":
                L.append(f"| {p} | 판정 불성립 | - | - | - | - |")
            else:
                L.append(f"| {p} | 판정됨 | {ev['passed']}/{ev['conversion']['pages']} | {_f(ev['pass_rate_all'], 2)} | "
                         f"{ev['meets']} | {json.dumps(ev['failure_by_page'])} |")
        L.append("")
    if not rounds:
        L += ["(없음)", ""]
    pres = (common.read_json(common.samples_path(w), {}) or {}).get("e3", {})
    if pres:
        L += ["E3 표본 상태: " + ", ".join(f"{k}={pres[k]}" for k in ("status", "presence_judged", "handwriting_pages", "handwriting_pdfs") if k in pres), ""]
    L += ["## E4 비용과 시간 (쪽당, 쪽 단위 기록)", "",
          "| 후보 | 모델 | 설정 | 쪽 | 실패 | 입력 토큰 중앙 | 입력 최대 | 출력 토큰 중앙 | 출력 최대 | 초 중앙 | 초 최대 | 120초 초과 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in e4_rows(w / "calls.jsonl"):
        L.append(f"| {r['provider']} | {r['model']} | {r['cfg']} | {r['pages']} | {r['failed']} | {_f(r['in_median'])} | {_f(r['in_max'])} | "
                 f"{_f(r['out_median'])} | {_f(r['out_max'])} | {_f(r['sec_median'], 1)} | {_f(r['sec_max'], 1)} | {r['over_120s']} |")
    u = common.read_json(w / "usage.json", {})
    L += ["", f"변환 호출 누적 토큰 {u.get('total', 0)} (입력 {u.get('input', 0)}, 출력 {u.get('output', 0)}, 호출 {u.get('calls', 0)})", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True)
    a = ap.parse_args(argv)
    text = build(a.work_dir)
    (Path(a.work_dir) / "summary.md").write_text(text, encoding="utf-8")
    print(f"summary.md 를 썼다 ({len(text.splitlines())}줄)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
