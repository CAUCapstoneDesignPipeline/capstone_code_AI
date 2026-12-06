"""쪽을 PNG 로 그린다. 같은 (PDF, 쪽, DPI, 반으로 나누기)는 다시 그리지 않는다.

  python -m experiments.ocr.render --inventory inv.json --pdf-root ROOT --work-dir OUT \
      --set e2_tune [--dpi 150] [--half]

--set: e2_tune | e2_confirm | e3_candidates | e3_tune | e3_confirm
--half: 쪽을 위아래 반으로 나눠 두 장으로 그린다 (가운데 5% 겹침).
"""

import argparse
import sys
from pathlib import Path

from experiments.ocr import common

HALF_OVERLAP = 0.05


def render_dir(work_dir) -> Path:
    return Path(work_dir) / "render"


def render_page(pdf_path, pdf: str, page: int, dpi: int, half: bool, work_dir) -> list[Path]:
    """PNG 경로 목록 (half 이면 위·아래 두 장)."""
    import pymupdf
    base = render_dir(work_dir) / pdf
    names = [f"{page:04d}-{dpi}-{'top' if half else 'full'}.png"]
    if half:
        names.append(f"{page:04d}-{dpi}-bottom.png")
    paths = [base / n for n in names]
    if all(p.is_file() for p in paths):
        return paths
    base.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(str(pdf_path)) as doc:
        pg = doc[page]
        r = pg.rect
        if half:
            h, o = r.height / 2, r.height * HALF_OVERLAP
            clips = [pymupdf.Rect(r.x0, r.y0, r.x1, r.y0 + h + o), pymupdf.Rect(r.x0, r.y0 + h - o, r.x1, r.y1)]
        else:
            clips = [r]
        for p, clip in zip(paths, clips):
            pg.get_pixmap(dpi=dpi, clip=clip, alpha=False).save(str(p))
    return paths


def sample_set(samples: dict, name: str) -> list:
    group, _, which = name.partition("_")
    if group == "e2":
        return samples["e2"][which]
    if group == "e3":
        if which == "candidates":
            return samples["e3"]["candidates"]
        sel = samples["e3"].get(which)
        if sel is None:
            raise SystemExit("E3 표본이 아직 확정되지 않았다 (run_presence 먼저)")
        return sel
    raise SystemExit(f"알 수 없는 표본 {name}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap)
    ap.add_argument("--set", required=True)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    inv = common.load_inventory(a.inventory)
    items = sample_set(common.read_json(common.samples_path(a.work_dir)), a.set)[: a.limit]
    n = 0
    for it in items:
        render_page(common.resolve_pdf(a.pdf_root, inv[it["pdf"]]), it["pdf"], it["page"], a.dpi, a.half, a.work_dir)
        n += 1
    print(f"렌더 {n}쪽 dpi={a.dpi} half={a.half}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
