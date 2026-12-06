"""PDF 목록을 종류별로 센다 (text / scan / handwriting_candidate / mixed / other).

사용법:
    python classify_pdfs.py DIR [DIR ...] --out-dir OUT [--exclude 이름패턴 ...]

모든 처리는 로컬에서만 한다. 결과(inventory.json, inventory.md)는 저장소 밖에 둔다.
"""
import argparse
import fnmatch
import json
import os
import statistics
import sys
from collections import Counter
from multiprocessing import Pool

import pymupdf

# 판정 기준 (inventory.md에도 그대로 적는다)
TEXT_MIN_CHARS = 50          # 쪽에 글자 층이 있다고 보는 최소 글자 수
PAGE_RATIO = 0.8             # 종류 판정에 필요한 쪽 비율
FULL_IMAGE_COVER = 0.6       # 이미지(타일 포함)와 큰 채움 도형이 쪽을 이 비율 이상 덮으면 전면 이미지
BIG_FILL = 0.1               # 쪽 면적 대비 이 비율 이상인 채움 도형은 덮개로 센다
NOTEXT_ITEMS = 100           # 글자 층 없는 쪽에서 경로 요소가 이 수 이상이면 필기 같은 벡터 쪽
VECTOR_MULT = 5              # 쪽당 경로 요소 수가 글자 층 쪽 전체 중앙값의 몇 배면 많다고 볼지
VECTOR_FLOOR = 1000          # 중앙값이 작아도 최소 이 개수는 넘어야 많다고 본다
VECTOR_PAGE_RATIO = 0.5      # 글자 층 쪽 중 경로 많은 쪽이 이 비율 이상이면 근거로 쓴다
MANY_IMAGES = 20             # 쪽당 이미지 수가 이 이상이면 투명 이미지 층 후보
TINY_PDF_PAGES = 2           # 이 쪽 수 이하면 강의 자료가 아닐 수 있다고 표시
NOTE_APPS = ("goodnotes", "notability", "samsung notes", "samsungnotes",
             "flexcil", "noteshelf", "xodo", "penly", "onenote", "lecturenotes",
             "collanote", "zoomnotes", "notes plus", "liquidtext")
DEFAULT_EXCLUDES = [".git", "node_modules", ".venv"]        # 건너뛸 폴더가 더 있으면 --exclude 로 준다


def find_pdfs(roots, excludes):
    found = []
    for root in roots:
        for cur, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs
                       if not any(fnmatch.fnmatch(d, p) for p in excludes)]
            for f in files:
                if f.lower().endswith(".pdf"):
                    found.append(os.path.join(cur, f))
    return sorted(found)


def cover_ratio(boxes, rect, grid=40):
    """상자들이 쪽을 덮는 비율을 격자로 어림한다."""
    hit = set()
    w, h = rect.width / grid, rect.height / grid
    for b in boxes:
        b = b & rect
        if b.is_empty:
            continue
        x0, x1 = int((b.x0 - rect.x0) / w), min(grid - 1, int((b.x1 - rect.x0) / w))
        y0, y1 = int((b.y0 - rect.y0) / h), min(grid - 1, int((b.y1 - rect.y0) / h))
        hit.update((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))
    return len(hit) / (grid * grid)


def scan_page(page):
    """쪽 하나의 수치를 센다."""
    rect = page.rect
    area = max(rect.width * rect.height, 1.0)
    chars = len(page.get_text("text").strip())
    imgs = page.get_image_info()
    draws = page.get_cdrawings()
    boxes = [pymupdf.Rect(im["bbox"]) for im in imgs]
    for d in draws:
        r = pymupdf.Rect(d["rect"])
        if d["type"] in ("f", "fs") and r.width * r.height / area >= BIG_FILL:
            boxes.append(r)
    full_img = cover_ratio(boxes, rect) >= FULL_IMAGE_COVER
    kinds = Counter()
    for a in page.annots() or []:
        kinds[a.type[1]] += 1
    return {
        "chars": chars,
        "full_image": full_img,
        "images": len(imgs),
        "annots": dict(kinds),
        "paths": len(draws),
        "items": sum(len(d["items"]) for d in draws),
    }


def scan_pdf(path):
    info = {"path": path, "size": os.path.getsize(path)}
    try:
        doc = pymupdf.open(path)
    except Exception as e:  # 열리지 않는 파일
        info["error"] = f"open: {type(e).__name__}: {e}"
        return info
    try:
        if doc.needs_pass:
            info["error"] = "encrypted"
            return info
        meta = doc.metadata or {}
        info["producer"] = meta.get("producer") or ""
        info["creator"] = meta.get("creator") or ""
        info["page_count"] = doc.page_count
        pages, bad = [], 0
        for i in range(doc.page_count):
            try:
                pages.append(scan_page(doc[i]))
            except Exception:
                bad += 1
                pages.append(None)
        info["bad_pages"] = bad
        info["pages"] = pages
    except Exception as e:
        info["error"] = f"read: {type(e).__name__}: {e}"
    finally:
        doc.close()
    return info


def classify(info, vec_threshold):
    """수치로 종류와 필기 후보 근거를 정한다."""
    pages = [p for p in info["pages"] if p]
    n = len(pages)
    if n == 0:
        return "other", [], False
    text_pages = [p for p in pages if p["chars"] >= TEXT_MIN_CHARS]
    scan_pages = [p for p in pages
                  if p["full_image"] and p["chars"] < TEXT_MIN_CHARS]
    if len(text_pages) / n >= PAGE_RATIO:
        kind = "text"
    elif len(scan_pages) / n >= PAGE_RATIO:
        kind = "scan"
    elif text_pages or scan_pages:
        kind = "mixed"
    else:
        kind = "other"

    reasons = []
    if any("Ink" in p["annots"] for p in pages):
        reasons.append("ink_annot")
    if text_pages:
        heavy = [p for p in text_pages if p["items"] >= vec_threshold]
        if len(heavy) / len(text_pages) >= VECTOR_PAGE_RATIO:
            reasons.append("vector_heavy")
    vec_only = [p for p in pages if p["chars"] < TEXT_MIN_CHARS
                and not p["full_image"] and p["items"] >= NOTEXT_ITEMS]
    if len(vec_only) / n >= PAGE_RATIO:
        reasons.append("vector_no_text")
    if any(p["images"] >= MANY_IMAGES for p in pages):
        reasons.append("many_images")
    meta = (info.get("producer", "") + " " + info.get("creator", "")).lower()
    if any(a in meta for a in NOTE_APPS):
        reasons.append("app_metadata")
    return kind, reasons, n <= TINY_PDF_PAGES


def count_over(values, limits):
    return {f">{l}": sum(1 for v in values if v > l) for l in limits}


def build_report(infos):
    ok = [i for i in infos if "pages" in i]
    # 글자 층 쪽 전체의 쪽당 경로 수 중앙값 -> 경로 많음 기준
    text_paths = [p["items"] for i in ok for p in i["pages"]
                  if p and p["chars"] >= TEXT_MIN_CHARS]
    median = statistics.median(text_paths) if text_paths else 0
    vec_threshold = max(VECTOR_FLOOR, VECTOR_MULT * median)

    for i in ok:
        kind, reasons, tiny = classify(i, vec_threshold)
        i["kind"] = kind
        i["handwriting_reasons"] = reasons
        i["handwriting_candidate"] = bool(reasons)
        i["tiny_non_lecture_suspect"] = tiny
        pages = [p for p in i["pages"] if p]
        i["summary"] = {
            "text_pages": sum(p["chars"] >= TEXT_MIN_CHARS for p in pages),
            "full_image_pages": sum(p["full_image"] for p in pages),
            "ink_pages": sum("Ink" in p["annots"] for p in pages),
            "annot_total": sum(sum(p["annots"].values()) for p in pages),
            "items_max": max((p["items"] for p in pages), default=0),
            "items_median": statistics.median([p["items"] for p in pages])
            if pages else 0,
        }
    return ok, median, vec_threshold


def write_md(path, infos, ok, median, vec_threshold):
    errors = [i for i in infos if "pages" not in i]
    out = ["# PDF 목록 집계", "",
           f"- 열린 PDF {len(ok)}개, 열리지 않은 PDF {len(errors)}개", ""]

    out += ["## 종류별", "", "| 종류 | PDF 수 | 쪽 수 |", "|---|---|---|"]
    for k in ("text", "scan", "mixed", "other"):
        g = [i for i in ok if i["kind"] == k]
        out.append(f"| {k} | {len(g)} | {sum(i['page_count'] for i in g)} |")
    hw = [i for i in ok if i["handwriting_candidate"]]
    out.append(f"| handwriting_candidate (다른 종류와 겹침) | {len(hw)} | "
               f"{sum(i['page_count'] for i in hw)} |")
    out.append("")
    out += ["## 종류와 필기 후보 교차", "",
            "| 종류 | 필기 후보 | 필기 후보 아님 |", "|---|---|---|"]
    for k in ("text", "scan", "mixed", "other"):
        g = [i for i in ok if i["kind"] == k]
        a = sum(i["handwriting_candidate"] for i in g)
        out.append(f"| {k} | {a} | {len(g) - a} |")
    out.append("")

    pcs = [i["page_count"] for i in ok]
    sizes = [i["size"] / 2**20 for i in ok]
    out += ["## 쪽 수 분포", "",
            f"- 20쪽 초과 {sum(v > 20 for v in pcs)}개, "
            f"60쪽 초과 {sum(v > 60 for v in pcs)}개",
            f"- 최소 {min(pcs, default=0)}쪽, 중앙값 "
            f"{statistics.median(pcs) if pcs else 0}쪽, 최대 {max(pcs, default=0)}쪽",
            f"- 총 {sum(pcs)}쪽", "",
            "## 크기 분포", "",
            f"- 10MiB 초과 {sum(v > 10 for v in sizes)}개, "
            f"30MiB 초과 {sum(v > 30 for v in sizes)}개",
            f"- 최소 {min(sizes, default=0):.2f}MiB, 중앙값 "
            f"{statistics.median(sizes) if sizes else 0:.2f}MiB, "
            f"최대 {max(sizes, default=0):.2f}MiB", ""]

    rc = Counter(r for i in hw for r in i["handwriting_reasons"])
    out += ["## 필기 후보 근거", "", "| 근거 | PDF 수 |", "|---|---|"]
    for r in ("ink_annot", "vector_heavy", "vector_no_text", "many_images",
              "app_metadata"):
        out.append(f"| {r} | {rc.get(r, 0)} |")
    out.append(f"| 근거 둘 이상 | "
               f"{sum(len(i['handwriting_reasons']) > 1 for i in hw)} |")
    out.append("")

    ac = Counter()
    for i in ok:
        for p in i["pages"]:
            if p:
                ac.update(p["annots"])
    out += ["## 주석 종류 (전체 개수)", ""]
    out += [f"- {k}: {v}" for k, v in sorted(ac.items())] or ["- 없음"]
    out.append("")

    tiny = [i for i in ok if i["tiny_non_lecture_suspect"]]
    out += ["## 기타 표시", "",
            f"- {TINY_PDF_PAGES}쪽 이하 (강의 자료 아닐 가능성): {len(tiny)}개",
            f"- 열리지 않음/암호/읽기 오류: {len(errors)}개",
            f"- 일부 쪽 읽기 실패: {sum(i['bad_pages'] > 0 for i in ok)}개", ""]

    out += ["## 판정 기준", "",
            f"- 글자 층 쪽: 글자 {TEXT_MIN_CHARS}자 이상",
            f"- 전면 이미지 쪽: 이미지(타일 포함)와 큰 채움 도형이 쪽 면적의 "
            f"{int(FULL_IMAGE_COVER*100)}% 이상을 덮음",
            f"- text: 글자 층 쪽이 {int(PAGE_RATIO*100)}% 이상",
            f"- scan: 전면 이미지이면서 글자 {TEXT_MIN_CHARS}자 미만인 쪽이 "
            f"{int(PAGE_RATIO*100)}% 이상",
            "- mixed: 위 둘에 못 들지만 글자 층 쪽이나 스캔 쪽이 있음",
            "- other: 글자 층도 전면 이미지도 없음",
            "- ink_annot: Ink 주석이 한 쪽이라도 있음",
            f"- vector_heavy: 글자 층 쪽 전체의 쪽당 벡터 경로 요소 수 중앙값이 {median:g}. "
            f"요소가 max({VECTOR_FLOOR}, 중앙값 x {VECTOR_MULT}) = "
            f"{vec_threshold:g}개 이상인 쪽이 글자 층 쪽의 "
            f"{int(VECTOR_PAGE_RATIO*100)}% 이상",
            f"- vector_no_text: 글자 층이 없고 전면 이미지도 아니면서 경로 요소가 "
            f"{NOTEXT_ITEMS}개 이상인 쪽이 {int(PAGE_RATIO*100)}% 이상 (필기를 벡터로 내보낸 형태)",
            f"- many_images: 한 쪽에 이미지 {MANY_IMAGES}개 이상 (투명 이미지 층 후보)",
            "- app_metadata: Producer/Creator에 " + ", ".join(NOTE_APPS) + " 중 하나",
            "- handwriting_candidate: 위 근거가 하나라도 있음 (text와 겹칠 수 있음)",
            f"- 2쪽 이하 PDF는 잡문서 후보로만 표시하고 종류 판정은 그대로 함", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="+", help="PDF를 찾을 폴더")
    ap.add_argument("--out-dir", required=True, help="결과를 쓸 폴더")
    ap.add_argument("--exclude", nargs="*", default=DEFAULT_EXCLUDES,
                    help="건너뛸 폴더 이름 패턴 (기본: .git node_modules .venv. 주면 이 목록을 대신한다)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    paths = find_pdfs(args.roots, args.exclude)
    print(f"PDF {len(paths)}개", file=sys.stderr)
    with Pool(args.workers) as pool:
        infos = []
        for n, r in enumerate(pool.imap(scan_pdf, paths), 1):
            infos.append(r)
            if n % 20 == 0:
                print(f"{n}/{len(paths)}", file=sys.stderr)
    ok, median, vec_threshold = build_report(infos)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "inventory.json"), "w",
              encoding="utf-8") as f:
        json.dump({"vector_threshold": vec_threshold, "pdfs": infos}, f,
                  ensure_ascii=False, indent=1)
    write_md(os.path.join(args.out_dir, "inventory.md"), infos, ok, median,
             vec_threshold)
    print("완료", file=sys.stderr)


if __name__ == "__main__":
    main()
