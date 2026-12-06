"""지어낸 노트 폴더로 prepare -> criteria -> items -> judge 가 끝까지 도는지 본다. 개인 노트도 API 호출도 없다 (LLM 은 가짜)."""

import json
from pathlib import Path

from experiments.analogy.llm import Result
from experiments.reminder import criteria as C
from experiments.reminder import items as I
from experiments.reminder import judge as J
from experiments.reminder import prepare as P

NOTES = Path(__file__).parent / "fixtures" / "reminder" / "notes"
R0 = Path(__file__).parents[2] / "experiments" / "reminder" / "configs" / "r0.json"


class AllHide:
    """모든 문항에 hide(fragment)로 답하는 가짜 LLM."""
    def map(self, jobs):
        v = {"verdict": "hide", "reason": "fragment"}
        return [Result(text=json.dumps(v), json=v) for _ in jobs]

    def usage(self, run=None, tag=None, provider=None):
        return {"calls": 0, "input_tokens": 0, "output_tokens": 0}


def test_pipeline_runs_end_to_end(tmp_path, capsys):
    P.main(["--notes", str(NOTES), "--out", str(tmp_path)])
    for split, run in (("tune", "r0"), ("confirm", "r0-confirm")):
        C.main(["--out", str(tmp_path), "--config", str(R0), "--split", split, "--run", run])
    out = capsys.readouterr().out
    assert "회차 r0 / tune" in out and "회차 r0-confirm / confirm" in out
    marks = {run: json.loads((tmp_path / "rounds" / run / "marks.json").read_text(encoding="utf-8")) for run in ("r0", "r0-confirm")}
    assert sum(m["stats"]["marks"] for m in marks.values()) >= 1
    run = max(marks, key=lambda r: marks[r]["stats"]["marks"])
    split = marks[run]["split"]

    I.main(["--out", str(tmp_path), "--run", run, "--split", split, "--sample", "3"])
    items = json.loads((tmp_path / "rounds" / run / "items.json").read_text(encoding="utf-8"))
    assert 1 <= sum(not i["trap"] for i in items) <= 3 and all(i["text"].startswith("- 키워드: ") for i in items)

    s = J.run_judge(tmp_path, run, "지시문", AllHide())
    assert s["judgment"] == "invalid" or s["precision"] == 0.0                # 모두 hide 로 답하면 함정은 거르지만 표시는 하나도 통과하지 못한다
    assert (tmp_path / "rounds" / run / "fixer-input.json").exists()
    J.main(["--out", str(tmp_path), "--run", run, "--dry-run"])
    assert "예상 호출" in capsys.readouterr().out
