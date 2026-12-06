"""OCR 실험 공용 도우미. 경로·파일 이름은 전부 인자로 받고, 출력에는 불투명 id만 쓴다."""

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path


def sha(*parts, n: int = 16) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:n]


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def read_json(path, default=None):
    p = Path(path)
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(path, data):
    """임시 파일에 쓴 뒤 바꿔치기해 중간에 끊겨도 깨지지 않게 한다."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(tmp, p)


@contextlib.contextmanager
def file_lock(path):
    """프로세스 사이 잠금. 누적 파일을 여러 실행이 함께 고칠 때 쓴다."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(str(p) + ".lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def pdf_id(path: str) -> str:
    return "d" + sha("pdf", path, n=8)


def subject_id(path: str) -> str:
    """과목 = 파일이 든 폴더. 이름 대신 해시로만 다룬다."""
    return "s" + sha("subject", os.path.dirname(path), n=6)


def page_key(pdf: str, page: int) -> str:
    return f"{pdf}-{page:04d}"


def load_inventory(path) -> dict:
    """{pdf id: 항목}. 항목에 id, subject 를 더한다."""
    inv = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for e in inv["pdfs"]:
        e = dict(e)
        e["id"] = pdf_id(e["path"])
        e["subject"] = subject_id(e["path"])
        out[e["id"]] = e
    return out


def resolve_pdf(pdf_root, entry) -> Path:
    return Path(pdf_root) / entry["path"]


def page_text(pdf_path, page: int) -> str:
    import pymupdf
    with pymupdf.open(str(pdf_path)) as doc:
        return doc[page].get_text("text")


def add_common_args(ap, *, pdfs: bool = True):
    ap.add_argument("--work-dir", required=True, help="산출물 폴더 (저장소 밖)")
    if pdfs:
        ap.add_argument("--inventory", required=True, help="inventory.json")
        ap.add_argument("--pdf-root", required=True, help="inventory 의 상대 경로를 풀 기준 폴더")


def samples_path(work_dir) -> Path:
    return Path(work_dir) / "samples.json"
