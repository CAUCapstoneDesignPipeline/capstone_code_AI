import pytest

pymupdf = pytest.importorskip("pymupdf")

from experiments.ocr import render, common


def make_pdf(path):
    doc = pymupdf.open()
    pg = doc.new_page(width=200, height=300)
    pg.insert_text((20, 50), "Hello 123", fontsize=20)
    doc.save(str(path))


def test_render_full_half_and_cache(tmp_path):
    pdf = tmp_path / "x.pdf"
    make_pdf(pdf)
    full = render.render_page(pdf, "d1", 0, 72, False, tmp_path)
    assert len(full) == 1 and full[0].is_file()
    m = full[0].stat().st_mtime_ns
    assert render.render_page(pdf, "d1", 0, 72, False, tmp_path)[0].stat().st_mtime_ns == m
    halves = render.render_page(pdf, "d1", 0, 72, True, tmp_path)
    assert len(halves) == 2 and all(p.is_file() for p in halves)
    assert "Hello" in common.page_text(pdf, 0)
