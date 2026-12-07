"""비슷한 개념 추천의 profile 다섯 개: 등록, 준비 조건, BE 의 자동 배포 도구가 읽는 표 모양(상수만), 기존 profile 은 그대로."""

import ast
import dataclasses
from pathlib import Path

import pytest

from app.core.config import EMBEDDING_PROFILES, EXTRACT_PROFILES
from app.services.reasoning import REASONING_PROFILES, ReasoningProfile

APP = Path(__file__).resolve().parents[2] / "app"
IDS = ["analogy-segment-1", "analogy-hypotheses-llm-1", "analogy-rank-llm-1", "analogy-map-llm-1", "analogy-verify-llm-1"]
EXISTING = ["merge-det-1", "merge-hybrid-1", "bridges-det-1", "edges-det-1", "edges-llm-1", "edges-llm-2", "explain-llm-8", "explanation-det-2",
            "explanation-det-3", "explanation-hybrid-2", "links-det-1", "facts-llm-3", "derive-rules-1", "derive-sound-1", "external-knowledge-llm-1", "links-hybrid-1"]


def parse_table(path: Path, variable: str, constructor: str) -> dict:
    """BE 의 deploy/gcp/ai_attestation.py table() 과 같은 규칙으로 표를 읽는다: 인자는 문자열·숫자·불·None 상수, 튜플, 같은 파일의 `_` 로 시작하는 모듈 수준 튜플 이름만."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names, fields, calls = {}, None, None

    def literal(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return names[node.id]
        if isinstance(node, ast.Tuple):
            out = []
            for item in node.elts:
                if isinstance(item, ast.Starred):
                    out.extend(literal(item.value))
                else:
                    out.append(literal(item))
            return tuple(out)
        raise AssertionError(f"상수가 아닌 표현식: {ast.dump(node)[:80]}")

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if isinstance(node.value, ast.Tuple) and name.startswith("_"):
                names[name] = literal(node.value)
            if name == variable:
                assert isinstance(node.value, ast.DictComp)
                calls = node.value.generators[0].iter.elts
        if isinstance(node, ast.ClassDef) and node.name == constructor:
            fields = [n.target.id for n in node.body if isinstance(n, ast.AnnAssign)]
    assert calls and fields
    out = {}
    for call in calls:
        assert isinstance(call, ast.Call) and getattr(call.func, "id", None) == constructor
        value = dict(zip(fields, (literal(a) for a in call.args)))
        value.update({k.arg: literal(k.value) for k in call.keywords})
        out[value["id"]] = value
    return out


def test_the_five_profiles_are_registered_with_their_operation_and_stage_requirement():
    want = {"analogy-segment-1": ("analogy-segment", "analogy_segment"), "analogy-hypotheses-llm-1": ("analogy-hypotheses", "analogy_hypotheses"),
            "analogy-rank-llm-1": ("analogy-rank", "analogy_rank"), "analogy-map-llm-1": ("analogy-map", "analogy_map"),
            "analogy-verify-llm-1": ("analogy-verify", "analogy_verify")}
    for pid, (operation, state) in want.items():
        p = REASONING_PROFILES[pid]
        assert (p.id, p.operation, p.requires, p.prompt) == (pid, operation, (state,), p.prompt)
    assert REASONING_PROFILES["analogy-segment-1"].model == "analogy-segment-rules" and REASONING_PROFILES["analogy-segment-1"].prompt == "analogy-segment-rules-1"
    assert all(REASONING_PROFILES[i].model == "llm" and REASONING_PROFILES[i].prompt == i for i in IDS[1:])


def test_a_profile_is_ready_only_when_its_state_exists():
    class State:
        analogy_segment = True
        analogy_rank = object()
    ready = [i for i in IDS if REASONING_PROFILES[i].ready(State())]
    assert ready == ["analogy-segment-1", "analogy-rank-llm-1"]
    assert not [i for i in IDS if REASONING_PROFILES[i].ready(type("Off", (), {})())]


def test_the_profile_table_stays_in_the_shape_the_deploy_tool_reads():
    """BE 의 자동 배포가 이 파일을 구문 트리로 읽는다. 읽지 못하면 AI 배포가 멈춘다."""
    table = parse_table(APP / "services/reasoning/__init__.py", "REASONING_PROFILES", "ReasoningProfile")
    assert set(IDS) <= set(table) and set(EXISTING) <= set(table) and set(table) == set(REASONING_PROFILES)
    assert [f.name for f in dataclasses.fields(ReasoningProfile)] == ["id", "operation", "model", "prompt", "files", "requires", "context_evidence", "rule_optional"]
    for pid, row in table.items():
        p = REASONING_PROFILES[pid]
        assert (row["operation"], row["model"], row["prompt"], tuple(row["files"]), tuple(row.get("requires", ()))) == (p.operation, p.model, p.prompt, p.files, p.requires)
    # config.py 의 두 표도 읽힌다 (비슷한 개념 추천은 이 표를 건드리지 않는다)
    assert set(parse_table(APP / "core/config.py", "EXTRACT_PROFILES", "ExtractProfile")) == set(EXTRACT_PROFILES)
    assert set(parse_table(APP / "core/config.py", "EMBEDDING_PROFILES", "EmbeddingProfile")) == set(EMBEDDING_PROFILES)


def test_no_module_level_underscore_tuple_holds_a_non_constant_in_the_two_table_files():
    for path in (APP / "services/reasoning/__init__.py", APP / "core/config.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                    and node.targets[0].id.startswith("_") and isinstance(node.value, ast.Tuple):
                assert all(isinstance(e, (ast.Constant, ast.Starred, ast.Name)) for e in node.value.elts), (path.name, node.targets[0].id)


def test_the_extract_profiles_are_the_eleven_that_were_there():
    assert sorted(EXTRACT_PROFILES) == sorted(["extract-concepts-det-1", "extract-det-2", "extract-hybrid-1", "extract-det-3", "extract-hybrid-2", "extract-hybrid-3",
                                               "extract-student-1", "extract-llm-1", "extract-student-decisions-1", "extract-student-pairs-1",
                                               "extract-student-decisions-pairs-1"])


@pytest.mark.parametrize("pid", IDS)
def test_the_files_a_profile_hashes_exist_and_the_hash_follows_their_content(pid):
    p = REASONING_PROFILES[pid]
    assert all((APP / "services" / f).is_file() for f in p.files) and len(set(p.files)) == len(p.files)
    assert len(p.revision) == 12 and p.revision == REASONING_PROFILES[pid].revision


def analogy_imports(name: str, seen=None) -> set[str]:
    """app/services/analogy/<name>.py 가 직접·간접으로 가져다 쓰는 같은 패키지의 모듈 (제공자 호출 client 는 방법이 아니라 뺀다)."""
    seen = set() if seen is None else seen
    for node in ast.walk(ast.parse((APP / "services/analogy" / f"{name}.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            mods = [node.module] if node.module else [a.name for a in node.names]
            for m in mods:
                if m != "client" and m not in seen:
                    seen.add(m)
                    analogy_imports(m, seen)
    return seen


@pytest.mark.parametrize("pid, entry", [("analogy-segment-1", "segment"), ("analogy-hypotheses-llm-1", "hypotheses"), ("analogy-rank-llm-1", "rank"),
                                        ("analogy-map-llm-1", "mapping"), ("analogy-verify-llm-1", "verify")])
def test_a_profile_hashes_every_analogy_module_its_step_uses(pid, entry):
    """단계가 가져다 쓰는 모듈을 고쳤는데 modelRevision 이 그대로면 BE 가 다른 결과임을 알 수 없다."""
    files = REASONING_PROFILES[pid].files
    used = {entry} | analogy_imports(entry)
    assert {f"analogy/{m}.py" for m in used} <= set(files), (pid, sorted(used))
    if "segment" in used:                                    # 문단 분할은 코드 블록 찾기를 concepts/markdown.py 에서 가져다 쓴다
        assert "concepts/markdown.py" in files


def test_the_existing_profiles_hash_none_of_the_new_files():
    new = {f for i in IDS for f in REASONING_PROFILES[i].files}
    for pid in EXISTING:
        assert not {f for f in REASONING_PROFILES[pid].files if f.startswith("analogy/")}
    assert "concepts/markdown.py" in REASONING_PROFILES["analogy-segment-1"].files and new                 # 새 profile 이 가져다 쓰기만 한다
