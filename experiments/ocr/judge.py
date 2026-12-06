"""CLI 판정 호출기. 세 판정 모델을 하위 프로세스로 부른다 (API 키를 쓰지 않는다).

  gpt-6.2-sol      codex exec (쪽 이미지는 -i, 스키마는 --output-schema, 답은 -o 파일)
  claude-opus-5.5  copilot -p ... --attachment 이미지
  gemini-4-neon    copilot (모델만 다름)

- 매 호출마다 새 빈 임시 폴더에서 stdin 은 /dev/null 로 부른다. 이미지는 그 폴더로 복사해 넘긴다.
- Copilot 의 답은 JSON 으로 읽고, 못 읽으면 두 번까지 다시 부른다.
- 응답은 (판정 모델, 지시문 해시, 문항 해시)로 캐시한다.
- 사용 한도 오류가 보이면 JudgeLimit 을 올려 멈춘다.
- 지시문 파일은 인자로 받는다. 스키마는 같은 이름의 .schema.json (지시문.md → 지시문.schema.json).
  지시문 안의 {{CONVERSION}} 자리에 변환 결과 글을 넣는다.

  python -m experiments.ocr.judge --work-dir OUT --check [--codex-bin 경로] [--copilot-bin 경로]
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.ocr import common
from experiments.ocr.verdict import JUDGES

DEFAULT_CODEX = "/Applications/Codex.app/Contents/Resources/codex-cli/bin/codex"
DEFAULT_COPILOT = "copilot"
CALL_TIMEOUT = 600
PARSE_RETRIES = 2
LIMIT_PATTERNS = re.compile(
    r"usage limit|rate limit|quota|too many requests|\b429\b|limit (?:reached|exceeded)|try again (?:at|in|later)|"
    r"premium request|out of credits", re.I)
CONVERSION_SLOT = "{{CONVERSION}}"


class JudgeLimit(Exception):
    """CLI 의 사용 한도에 걸렸다."""


class Instruction:
    def __init__(self, md_path, schema_path=None):
        self.md_path = Path(md_path)
        self.schema_path = Path(schema_path) if schema_path else self.md_path.with_suffix(".schema.json")
        self.text = self.md_path.read_text(encoding="utf-8")
        self.schema_text = self.schema_path.read_text(encoding="utf-8")
        self.schema = json.loads(self.schema_text)
        self.hash = common.sha(self.text, self.schema_text, n=12)
        # 변환 결과 자리 앞뒤 줄이 구분선이다. 변환 결과 안에 같은 줄이 있으면 판정하지 않는다
        lines = self.text.splitlines()
        self.delimiters = []
        for i, ln in enumerate(lines):
            if CONVERSION_SLOT in ln:
                self.delimiters = [x.strip() for x in (lines[i - 1:i] + lines[i + 1:i + 2]) if x.strip()]

    def has_delimiter(self, conversion: str | None) -> bool:
        if not conversion:
            return False
        body = {ln.strip() for ln in conversion.splitlines()}
        return any(d in body or d in conversion for d in self.delimiters)

    def render(self, conversion: str | None = None) -> str:
        t = self.text
        if CONVERSION_SLOT in t:
            t = t.replace(CONVERSION_SLOT, conversion or "")
        return t


def extract_json(text: str):
    """답에서 JSON 객체 하나를 꺼낸다 (코드 울타리나 앞뒤 설명이 붙어도 읽는다). 못 읽으면 None."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        d = json.loads(t)
        return d if isinstance(d, dict) else None
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", t):
        try:
            d, _ = dec.raw_decode(t[m.start():])
            if isinstance(d, dict):
                return d
        except json.JSONDecodeError:
            continue
    return None


def conforms(data, schema: dict) -> bool:
    """스키마의 required, 타입, enum 만 본다."""
    if not isinstance(data, dict):
        return False
    types = {"boolean": bool, "string": str, "integer": int, "number": (int, float), "array": list, "object": dict}
    for k in schema.get("required", []):
        if k not in data:
            return False
    for k, spec in schema.get("properties", {}).items():
        if k in data:
            t = types.get(spec.get("type"))
            if t and not isinstance(data[k], t):
                return False
            if "enum" in spec and data[k] not in spec["enum"]:
                return False
    return True


def _run(cmd, cwd, timeout):
    return subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)


def _limit_hit(*texts) -> bool:
    return any(LIMIT_PATTERNS.search(t or "") for t in texts)


class Judges:
    def __init__(self, work_dir, codex_bin=DEFAULT_CODEX, copilot_bin=DEFAULT_COPILOT, effort="medium",
                 timeout=CALL_TIMEOUT):
        self.work_dir = Path(work_dir)
        self.codex, self.copilot, self.effort, self.timeout = codex_bin, copilot_bin, effort, timeout
        self.stop = threading.Event()
        self.limit_message = None

    def _cache_path(self, judge, ins: Instruction, item_hash):
        return self.work_dir / "cache" / "judge" / f"{common.sha('judge', judge, ins.hash, item_hash)}.json"

    def _once(self, judge, prompt, image_path, ins: Instruction) -> str:
        """CLI 한 번. 새 빈 임시 폴더, stdin 없음. 모델의 글(문자열)을 돌려준다."""
        tmp = Path(tempfile.mkdtemp(prefix="judge-"))
        try:
            img = tmp / "page.png"
            shutil.copyfile(image_path, img)
            if judge == "gpt-6.2-sol":
                schema, out = tmp / "schema.json", tmp / "result.txt"
                schema.write_text(ins.schema_text, encoding="utf-8")
                cmd = [self.codex, "exec", "-m", judge, "-c", f"model_reasoning_effort={self.effort}", "-s", "read-only",
                       "--ephemeral", "--skip-git-repo-check", "-i", str(img), "--output-schema", str(schema),
                       "-o", str(out), "--", prompt]
                p = _run(cmd, tmp, self.timeout)
                body = out.read_text(encoding="utf-8") if out.is_file() else ""
            else:
                cmd = [self.copilot, "-p", prompt, "--attachment", str(img), "-s", "--no-ask-user",
                       "--model", judge, "--reasoning-effort", self.effort]
                p = _run(cmd, tmp, self.timeout)
                body = p.stdout
            if p.returncode != 0 and not extract_json(body) and _limit_hit(p.stdout, p.stderr):
                raise JudgeLimit(f"{judge}: 사용 한도 오류로 보인다")
            return body
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def ask(self, judge, ins: Instruction, image_path, conversion: str | None = None, use_cache=True) -> dict:
        """판정 하나. 읽지 못하면 {"error": ...}. 한도에 걸리면 JudgeLimit."""
        if self.stop.is_set():
            raise JudgeLimit(self.limit_message or "판정 중단")
        if ins.has_delimiter(conversion):
            return {"error": "separator"}          # 판정하지 않고 호출한 쪽이 따로 센다
        item_hash = common.sha(common.file_sha(image_path), common.sha(conversion or "", n=16))
        cpath = self._cache_path(judge, ins, item_hash)
        if use_cache:
            hit = common.read_json(cpath)
            if hit:
                return hit
        prompt = ins.render(conversion)
        if judge != "gpt-6.2-sol":
            prompt += "\n\n답은 아래 스키마를 따르는 JSON 객체 하나만 쓴다. 다른 글은 쓰지 않는다.\n" + ins.schema_text
        err = "unparsable"
        for _ in range(PARSE_RETRIES + 1):
            try:
                body = self._once(judge, prompt, image_path, ins)
            except subprocess.TimeoutExpired:
                err = "timeout"
                continue
            except JudgeLimit as e:
                self.limit_message = str(e)
                self.stop.set()
                raise
            d = extract_json(body)
            if d is not None and conforms(d, ins.schema):
                common.write_json(cpath, d)
                return d
            err = "unparsable"
        return {"error": err}

    def ask_many(self, jobs, workers=4):
        """jobs: [(judge, ins, image, conversion)] → 같은 순서의 응답들. 한도에 걸리면 남은 일을 멈추고 알린다."""
        results = [None] * len(jobs)

        def work(i):
            if self.stop.is_set():
                return
            try:
                results[i] = self.ask(*jobs[i])
            except JudgeLimit:
                pass

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            list(ex.map(work, range(len(jobs))))
        if self.stop.is_set():
            raise JudgeLimit(self.limit_message or "판정 중단")
        return results


def add_judge_args(ap):
    ap.add_argument("--codex-bin", default=DEFAULT_CODEX)
    ap.add_argument("--copilot-bin", default=DEFAULT_COPILOT)
    ap.add_argument("--judge-workers", type=int, default=4)


# ---- --check ---------------------------------------------------------------------

def _check(a) -> int:
    from experiments.ocr import engines
    img = engines._check_image(a.work_dir)
    d = Path(a.work_dir) / "check"
    md = d / "judge-check.md"
    md.write_text("이미지에 글자가 있는가? 답: {\"present\": true|false}\n", encoding="utf-8")
    md.with_suffix(".schema.json").write_text(json.dumps({
        "type": "object", "properties": {"present": {"type": "boolean"}}, "required": ["present"],
        "additionalProperties": False}), encoding="utf-8")
    ins = Instruction(md)
    j = Judges(a.work_dir, a.codex_bin, a.copilot_bin)
    bad = 0
    for name in JUDGES:
        try:
            r = j.ask(name, ins, img, use_cache=False)
        except JudgeLimit as e:
            r = {"error": f"limit {e}"}
        bad += "error" in r
        print(f"{name} {'FAIL ' + r['error'] if 'error' in r else 'ok ' + json.dumps(r)}")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--check", action="store_true")
    add_judge_args(ap)
    a = ap.parse_args(argv)
    if a.check:
        return _check(a)
    ap.error("--check 만 지원한다. 판정은 run_presence / run_e3 가 부른다")


if __name__ == "__main__":
    sys.exit(main())
