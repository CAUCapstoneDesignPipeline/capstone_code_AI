"""연결형 카드의 개념 문장 뽑기(extractLinkSentences)와 쌍 선별(screenLinkPairs): 계약 예시, 스위치·readiness, 오류, /dev 와 같은 서비스 함수.

계약은 tests/contracts/ai-link-sentences.json 사본으로 본다 (docs 저장소 api/ai-openapi.yaml 의 두 경로, 예시는 api/examples/link-cards/ 와 같다).
선별 LLM 은 가짜(FakeScreenLLM)다. 개념 문장 뽑기는 모델을 부르지 않으므로 진짜 학생 모델과 빈 IDF 추출기로 돈다.
"""

import copy
import hashlib
import json
import re
import threading
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.v1.health import ready_profiles
from app.core.config import Settings
from app.main import create_app
from app.services.concepts import ConceptExtractor, ExtractConfig, Idf
from app.services.links import pairing
from app.services.links.pair_screen import PROMPT_VERSION, PairScreen
from app.services.llm import LLMError, LLMResult
from app.services.reasoning import REASONING_PROFILES, code_revision
from contract_util import conforms as _conforms, load, ref as _ref

SPEC = load("ai-link-sentences.json")
SENTENCES, SCREEN = "/link-cards/sentences", "/link-cards/pair-screenings"
OPS = {SENTENCES: SPEC["paths"][SENTENCES]["post"], SCREEN: SPEC["paths"][SCREEN]["post"]}
LINK_IDS = {"link-sentences-student-1", "link-screen-llm-1"}
TOKEN = "t"
TERMS = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}|[가-힣]{3,}")


def conforms(schema, value, where="$"):
    return _conforms(schema, value, where, SPEC)


def example(path, kind="request"):
    op = OPS[path]
    if kind == "request":
        return copy.deepcopy(op["requestBody"]["content"]["application/json"]["examples"]["normal"]["value"])
    return copy.deepcopy(op["responses"]["200"]["content"]["application/json"]["examples"]["normal"]["value"])


def response_schema(path):
    return OPS[path]["responses"]["200"]["content"]["application/json"]["schema"]


class FakeScreenLLM:
    """complete_json 만 있는 선별 LLM. labels: pairId → (label, conclusion). 표에 없는 쌍은 답하지 않는다.
    fail: 앞에서부터 이 순서로 LLMError 를 낸다 (None 이면 그 호출은 정상). usage 를 주면 호출마다 그 토큰 수를 알린다."""

    provider = "anthropic"

    def __init__(self, labels=None, fail=(), usage=None, model="claude-haiku-5-5"):
        self.labels, self.fail, self.usage, self.model = dict(labels or {}), list(fail), usage, model
        self.calls, self._lock = [], threading.Lock()

    def complete_json(self, system, user, schema, name):
        ids = re.findall(r"^id: (\S+)$", user, re.M)
        with self._lock:
            self.calls.append(ids)
            err = self.fail.pop(0) if self.fail else None
        if err is not None:
            raise LLMError(err)
        results = [{"id": i, "label": self.labels[i][0], "conclusion": self.labels[i][1]} for i in ids if i in self.labels]
        return LLMResult({"results": results}, self.provider, self.model, self.usage)


def make(on=True, screen=None, **kw):
    extractor = ConceptExtractor(ExtractConfig(), Idf({}, 10, "t"))
    return create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), link_cards_llm=on), extractor=extractor,
                      link_screen_llm=screen, **kw)


def post(c, path, payload, **headers):
    raw = json.dumps(payload, ensure_ascii=False).encode()
    stage = payload["context"]["stageExecutionId"] if isinstance(payload, dict) and "context" in payload else str(uuid.uuid4())
    h = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4()),
         "X-Attempt-Id": str(uuid.uuid4()), "Idempotency-Key": stage, "X-Input-SHA256": hashlib.sha256(raw).hexdigest()}
    h.update(headers)
    return c.post("/internal/v1" + path, content=raw, headers=h)


def err(r):
    return r.json()["error"]["code"]


def example_labels():
    return {r["pairId"]: (r["label"], r["conclusion"]) for r in example(SCREEN, "response")["results"] if r["label"] != "unsure"}


def sentences_req(body, title="노트"):
    req = example(SENTENCES)
    req["note"].update(body=body, title=title, bodySha256=hashlib.sha256(body.encode()).hexdigest())
    return req


# ======================================================================== 계약

def test_operation_ids_and_paths_match_the_contract():
    paths = make().openapi()["paths"]
    assert paths["/internal/v1" + SENTENCES]["post"]["operationId"] == OPS[SENTENCES]["operationId"] == "extractLinkSentences"
    assert paths["/internal/v1" + SCREEN]["post"]["operationId"] == OPS[SCREEN]["operationId"] == "screenLinkPairs"
    for op in OPS.values():
        assert "AI_LINK_CARDS_LLM" in op["description"] and "SERVICE_UNAVAILABLE" in op["description"]


def test_the_contracts_own_examples_conform_to_their_schemas():
    for path in OPS:
        conforms(OPS[path]["requestBody"]["content"]["application/json"]["schema"], example(path))
        conforms(response_schema(path), example(path, "response"))


def test_the_profiles_and_prompt_versions_are_the_contracts():
    assert example(SENTENCES)["profileVersion"] == "link-sentences-student-1" and example(SCREEN)["profileVersion"] == "link-screen-llm-1"
    s, k = REASONING_PROFILES["link-sentences-student-1"], REASONING_PROFILES["link-screen-llm-1"]
    assert (s.model, s.prompt) == (example(SENTENCES, "response")["meta"]["model"], example(SENTENCES, "response")["meta"]["promptVersion"])
    assert k.model == "llm" and k.prompt == PROMPT_VERSION == example(SCREEN, "response")["meta"]["promptVersion"]


# ======================================================================== 스위치·readiness

@pytest.mark.parametrize("path", [SENTENCES, SCREEN])
def test_both_operations_are_503_when_the_switch_is_off(path):
    llm = FakeScreenLLM(example_labels())
    with TestClient(make(on=False, screen=llm)) as c:                 # 주입한 것도 스위치가 꺼져 있으면 쓰지 않는다
        r = post(c, path, example(path))
        assert r.status_code == 503 and err(r) == "SERVICE_UNAVAILABLE" and r.headers["Retry-After"] == "30"
        assert post(c, path, {"not": "valid"}).status_code == 503                 # 꺼져 있으면 본문을 보지 않는다
        assert post(c, path, example(path), Authorization="Bearer wrong").status_code == 401     # 인증은 그 앞
        assert not LINK_IDS & set(ready_profiles(c.app.state))
    assert not llm.calls and c.app.state.link_screen is None and c.app.state.link_sentences is None


def test_off_is_the_default_and_the_switch_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv("AI_LINK_CARDS_LLM", raising=False)
    assert Settings.from_env().link_cards_llm is False
    monkeypatch.setenv("AI_LINK_CARDS_LLM", "1")
    assert Settings.from_env().link_cards_llm is True


def test_readiness_lists_sentences_without_a_model_and_screening_only_with_its_llm():
    with TestClient(make()) as c:
        assert set(ready_profiles(c.app.state)) & LINK_IDS == {"link-sentences-student-1"}
        assert post(c, SCREEN, example(SCREEN)).status_code == 503
        assert post(c, SENTENCES, example(SENTENCES)).status_code == 200
    with TestClient(make(screen=FakeScreenLLM())) as c:
        assert set(ready_profiles(c.app.state)) & LINK_IDS == LINK_IDS
        r = c.get("/internal/v1/health/ready", headers={"Authorization": f"Bearer {TOKEN}", "X-Request-Id": str(uuid.uuid4())})
        assert LINK_IDS <= set(r.json()["profileVersions"])


def test_the_environment_builds_the_screen_llm_with_its_own_role_settings(monkeypatch):
    for k in ("AI_LLM_PROVIDER", "AI_LLM_MODEL", "AI_LINK_SCREEN_LLM_EFFORT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AI_LINK_CARDS_LLM", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("AI_LINK_SCREEN_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("AI_LINK_SCREEN_LLM_MODEL", "screen-1")
    with TestClient(create_app(Settings.from_env(), extractor=ConceptExtractor(ExtractConfig(), Idf({}, 10, "t")))) as c:
        screen = c.app.state.link_screen
        assert (screen.llm.provider, screen.model, screen.llm.effort) == ("anthropic", "screen-1", "low")
        assert screen.cache_dir is None and screen.retry_bad_output and screen.max_conclusion == 500
        assert set(ready_profiles(c.app.state)) & LINK_IDS == LINK_IDS
    monkeypatch.setenv("AI_LINK_SCREEN_LLM_EFFORT", "medium")
    monkeypatch.setenv("AI_LINK_SCREEN_LLM_PROVIDER", "mistral")                # 틀린 설정: 선별만 준비되지 않는다
    with TestClient(create_app(Settings.from_env(), extractor=ConceptExtractor(ExtractConfig(), Idf({}, 10, "t")))) as c:
        assert c.app.state.link_screen is None and set(ready_profiles(c.app.state)) & LINK_IDS == {"link-sentences-student-1"}


@pytest.mark.parametrize("path, wrong", [(SENTENCES, "link-screen-llm-1"), (SCREEN, "link-sentences-student-1"), (SENTENCES, "extract-student-1")])
def test_a_profile_of_another_operation_is_422_unsupported_profile(path, wrong):
    req = example(path)
    req["profileVersion"] = wrong
    with TestClient(make(screen=FakeScreenLLM())) as c:
        r = post(c, path, req)
    assert r.status_code == 422 and err(r) == "UNSUPPORTED_PROFILE"


# ======================================================================== 개념 문장 뽑기

def test_the_example_note_gives_the_example_responses_shape_and_sentences():
    want = example(SENTENCES, "response")
    with TestClient(make()) as c:
        r = post(c, SENTENCES, example(SENTENCES))
    assert r.status_code == 200, r.text
    d = r.json()
    conforms(response_schema(SENTENCES), d)
    assert set(d) == set(want) and set(d["meta"]) == set(want["meta"]) and d["context"] == want["context"]
    keep = ("profileVersion", "provider", "model", "promptVersion", "schemaVersion", "preprocessingVersion")    # modelRevision·durationMs 는 예시가 가짜 값이다
    assert {k: d["meta"][k] for k in keep} == {k: want["meta"][k] for k in keep}
    # 예시의 두 문장이 같은 구간·글·낱말로 나온다 (키워드 이름과 신뢰도는 학생 모델이 정한다)
    shape = lambda s: (s["ordinal"], s["text"], s["startOffset"], s["endOffset"], s["quote"], s["terms"])
    assert [shape(s) for s in d["sentences"]] == [shape(s) for s in want["sentences"]]
    assert d["sentences"][0]["keyword"] == "타임아웃"


def test_the_stamp_is_the_registry_profile_so_the_deploy_tool_can_compute_it_offline():
    with TestClient(make()) as c:
        d = post(c, SENTENCES, example(SENTENCES)).json()
    p = REASONING_PROFILES["link-sentences-student-1"]
    assert d["meta"]["modelRevision"] == p.revision == code_revision(*p.files)
    assert all((Path(pairing.__file__).parents[1] / f).exists() for f in p.files)


def test_each_sentence_follows_the_contract_rules():
    body = ("# 분산 시스템\n\n## 합의\n\n**Raft**는 리더 하나가 로그 복제를 맡아 여러 서버가 같은 로그 순서에 합의하게 하는 알고리즘이다.\n\n"
            "`Paxos`는 제안자와 수락자가 두 단계로 값을 정해 과반수가 같은 값을 받아들이게 하는 합의 알고리즘이다.\n\n"
            "## 시계\n\n램포트 시계는 사건마다 카운터를 올려 분산 시스템에서 사건의 앞뒤 관계를 정하는 논리 시계다.\n\n"
            "벡터 시계는 노드마다 카운터를 따로 두어 두 사건이 동시에 일어났는지까지 가려내는 논리 시계다.\n")
    with TestClient(make()) as c:
        d = post(c, SENTENCES, sentences_req(body)).json()
    conforms(response_schema(SENTENCES), d)
    assert d["sentences"] and [s["ordinal"] for s in d["sentences"]] == list(range(len(d["sentences"])))
    u16 = body.encode("utf-16-le")
    starts = []
    for s in d["sentences"]:
        assert u16[2 * s["startOffset"]:2 * s["endOffset"]].decode("utf-16-le") == s["quote"]
        assert s["text"] == re.sub(r"\*\*|__|`", "", s["quote"]).strip() and 20 <= len(s["text"]) <= 300
        assert s["terms"] == list(dict.fromkeys(TERMS.findall(s["text"].lower())))
        starts.append(s["startOffset"])
    assert starts == sorted(starts)                                               # 문서 순서
    assert len({s["keyword"] for s in d["sentences"]}) == len(d["sentences"])     # 키워드마다 많아야 하나


def test_sentences_that_cannot_be_read_alone_are_left_out_and_counted():
    body = ("# 캐시\n\n**캐시**는 자주 쓰는 데이터를 빠른 저장소에 복사해 두는 기법이다.\n\n"
            "| 버퍼 | 쓰기 지연 | 디스크에 나중에 반영한다 |\n| --- | --- | --- |\n\n"
            "프리페치는 https://example.com/prefetch 문서처럼 다음에 읽을 블록을 미리 가져오는 방법이다.\n")
    found, unreadable = pairing.note_sentences(body, _student_select(body))
    assert unreadable >= 1 and all(pairing.gate(s.text) for s in found)
    with TestClient(make()) as c:
        d = post(c, SENTENCES, sentences_req(body)).json()
    assert d["excluded"]["unreadable"] == unreadable and len(d["sentences"]) == len(found)
    assert all("|" not in s["text"] and "://" not in s["text"] for s in d["sentences"])


def _student_select(body):
    from app.services.concepts.student import Student
    return Student.load().select(ConceptExtractor(ExtractConfig(), Idf({}, 10, "t")), "n", 1, body)


def test_an_empty_note_gives_no_sentences():
    with TestClient(make()) as c:
        d = post(c, SENTENCES, sentences_req("")).json()
    conforms(response_schema(SENTENCES), d)
    assert d["sentences"] == [] and d["excluded"] == {"unreadable": 0}


def test_sentences_never_call_openai_or_any_llm(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    class Boom:
        def __getattr__(self, name):
            raise AssertionError("OpenAI 판정을 불렀다")

    llm = FakeScreenLLM()
    with TestClient(make(screen=llm, student_judge=Boom(), concept_llm=Boom())) as c:
        assert post(c, SENTENCES, example(SENTENCES)).status_code == 200
    assert not llm.calls


def test_the_same_note_gives_the_same_answer():
    with TestClient(make()) as c:
        a, b = (post(c, SENTENCES, example(SENTENCES)).json() for _ in range(2))
    assert a["sentences"] == b["sentences"] and a["excluded"] == b["excluded"]


def test_over_400_sentences_is_a_502_not_a_cut(monkeypatch):
    one = pairing.NoteSentence("타임아웃", (), "타임아웃은 정해진 시간 안에 응답이 오지 않으면 실패로 본다.", 0, 30, "q", 0.5, ("타임아웃은",))
    monkeypatch.setattr("app.api.v1.link_sentences.note_sentences", lambda body, selected: ([one] * 401, 0))
    with TestClient(make()) as c:
        r = post(c, SENTENCES, example(SENTENCES))
    assert r.status_code == 502 and err(r) == "OUTPUT_LIMIT_EXCEEDED"


@pytest.mark.parametrize("edit, status, code", [
    (lambda r: r["note"].update(bodySha256="0" * 64), 422, "INVALID_REFERENCE"),
    (lambda r: r["context"].update(noteVersion=9), 422, "INVALID_REFERENCE"),
    (lambda r: r["context"].update(noteId=str(uuid.uuid4())), 422, "INVALID_REFERENCE"),
    (lambda r: r.pop("note"), 400, "VALIDATION_FAILED"),
    (lambda r: r.update(extra=1), 400, "VALIDATION_FAILED"),
])
def test_sentences_reject_bad_requests(edit, status, code):
    req = example(SENTENCES)
    edit(req)
    with TestClient(make()) as c:
        r = post(c, SENTENCES, req)
    assert (r.status_code, err(r)) == (status, code)


def test_the_dev_flow_and_the_operation_share_the_same_element_rules():
    """/dev 제안 흐름이 쓰는 gate·clean·TOKEN 이 그대로다 (operation 이 같은 함수를 부른다)."""
    assert pairing.gate("타임아웃은 정해진 시간 안에 응답이 오지 않으면 실패로 본다.")
    assert not pairing.gate("그래서 타임아웃이 지나면 같은 요청을 다시 보낸다고 정한다.")
    assert pairing.clean(" **타임아웃**은 `규칙` ") == "타임아웃은 규칙"
    assert pairing.terms_of("Raft 와 raft, 리더를 선출한다") == ("raft", "리더를", "선출한다")


# ======================================================================== 쌍 선별

def test_the_example_pairs_give_the_example_responses_results():
    want = example(SCREEN, "response")
    llm = FakeScreenLLM(example_labels(), fail=[None, "invalid_output"])        # 넷째 쌍은 모델이 답하지 않는다 → 다시 묻고 unsure
    with TestClient(make(screen=llm)) as c:
        r = post(c, SCREEN, example(SCREEN))
    assert r.status_code == 200, r.text
    d = r.json()
    conforms(response_schema(SCREEN), d)
    assert set(d) == set(want) - {"usage"} and set(d["meta"]) == set(want["meta"]) and d["context"] == want["context"]
    assert d["results"] == want["results"]
    keep = ("profileVersion", "provider", "model", "promptVersion", "schemaVersion", "preprocessingVersion")
    assert {k: d["meta"][k] for k in keep} == {k: want["meta"][k] for k in keep}
    assert d["meta"]["modelRevision"] == f"claude-haiku-5-5@{REASONING_PROFILES['link-screen-llm-1'].revision}"
    assert llm.calls[0] == [p["pairId"] for p in example(SCREEN)["pairs"]]     # 한 묶음(10쌍)에 함께 묻는다


def test_usage_is_the_sum_over_calls_when_every_call_reports_it_and_absent_otherwise():
    llm = FakeScreenLLM(example_labels(), usage={"input_tokens": 400, "output_tokens": 70})
    with TestClient(make(screen=llm)) as c:
        d = post(c, SCREEN, example(SCREEN)).json()
    conforms(response_schema(SCREEN), d)
    assert len(llm.calls) == 2 and d["usage"] == {"inputTokens": 800, "outputTokens": 140}     # 빠뜨린 쌍을 한 번 더 물었다
    with TestClient(make(screen=FakeScreenLLM(example_labels()))) as c:
        assert "usage" not in post(c, SCREEN, example(SCREEN)).json()


def test_results_keep_the_request_order_and_one_per_pair_across_batches():
    pairs = [{"pairId": str(uuid.uuid4()), "a": {"keyword": f"키워드{i}", "text": f"문장 {i} 은 첫째 노트의 설명이다."},
              "b": {"keyword": f"다른{i}", "text": f"문장 {i} 은 둘째 노트의 설명이다."}} for i in range(90)]
    labels = {p["pairId"]: ("useful" if i % 3 == 0 else "vague", f"결론 {i}") for i, p in enumerate(pairs)}
    req = example(SCREEN)
    req["pairs"] = pairs
    llm = FakeScreenLLM(labels)
    with TestClient(make(screen=llm)) as c:
        d = post(c, SCREEN, req).json()
    conforms(response_schema(SCREEN), d)
    assert [r["pairId"] for r in d["results"]] == [p["pairId"] for p in pairs]
    assert [r["conclusion"] for r in d["results"][:3]] == ["결론 0", "", ""]          # useful 이 아니면 결론은 빈 글
    assert len(llm.calls) == 9 and all(len(ids) == 10 for ids in llm.calls)


def test_a_useful_answer_without_a_usable_conclusion_is_asked_again_and_ends_unsure():
    req = example(SCREEN)
    ids = [p["pairId"] for p in req["pairs"]]
    labels = {ids[0]: ("useful", "가" * 501), ids[1]: ("useful", ""), ids[2]: ("vague", "아무 말"), ids[3]: ("useful", "짧은 결론이다.")}
    llm = FakeScreenLLM(labels)
    with TestClient(make(screen=llm)) as c:
        d = post(c, SCREEN, req).json()
    conforms(response_schema(SCREEN), d)
    assert [(r["label"], r["conclusion"]) for r in d["results"]] == [("unsure", ""), ("unsure", ""), ("vague", ""), ("useful", "짧은 결론이다.")]
    assert llm.calls[1] == ids[:2]                                                 # 받지 못한 두 쌍만 작은 묶음으로 다시


@pytest.mark.parametrize("kind", ["invalid_output", "refusal"])
def test_a_broken_or_refused_batch_is_asked_again_and_ends_unsure_not_an_error(kind):
    llm = FakeScreenLLM(example_labels(), fail=[kind] * 10)
    with TestClient(make(screen=llm)) as c:
        d = post(c, SCREEN, example(SCREEN)).json()
    conforms(response_schema(SCREEN), d)
    assert [r["label"] for r in d["results"]] == ["unsure"] * 4 and "usage" not in d


@pytest.mark.parametrize("kind, status, code", [("provider", 502, "MODEL_PROVIDER_ERROR"), ("timeout", 504, "MODEL_TIMEOUT"),
                                                ("rate_limit", 429, "AI_BUSY")])
def test_a_provider_error_or_timeout_is_an_error_for_the_whole_request(kind, status, code):
    with TestClient(make(screen=FakeScreenLLM(example_labels(), fail=[kind]))) as c:
        r = post(c, SCREEN, example(SCREEN))
    assert (r.status_code, err(r)) == (status, code) and set(r.json()) == {"error"}


@pytest.mark.parametrize("edit, status, code", [
    (lambda r: r["pairs"][1].update(pairId=r["pairs"][0]["pairId"]), 422, "INVALID_REFERENCE"),
    (lambda r: r["pairs"][1].update(pairId=r["pairs"][0]["pairId"].upper()), 422, "INVALID_REFERENCE"),
    (lambda r: r.update(pairs=[]), 400, "VALIDATION_FAILED"),
    (lambda r: r.update(pairs=r["pairs"] * 23), 413, "INPUT_TOO_LARGE"),            # 개수·길이 상한을 넘으면 413 (공통 규칙)
    (lambda r: r["pairs"][0]["a"].update(text="가" * 601), 413, "INPUT_TOO_LARGE"),
    (lambda r: r["pairs"][0]["b"].update(keyword=""), 400, "VALIDATION_FAILED"),
])
def test_screen_rejects_bad_requests(edit, status, code):
    req = example(SCREEN)
    edit(req)
    llm = FakeScreenLLM(example_labels())
    with TestClient(make(screen=llm)) as c:
        r = post(c, SCREEN, req)
    assert (r.status_code, err(r)) == (status, code) and not llm.calls


def test_the_dev_screen_keeps_raising_output_errors_and_using_its_cache(tmp_path):
    """/dev 의 PairScreen(기본값)은 그대로다: 출력 오류를 올리고, 결과를 캐시에 두며, 결론을 비우지 않는다."""
    pair = {"id": "p1", "a": {"keyword": "A", "text": "가"}, "b": {"keyword": "B", "text": "나"}}
    with pytest.raises(LLMError):
        PairScreen(FakeScreenLLM({"p1": ("vague", "x")}, fail=["invalid_output"]), tmp_path).screen([pair])
    llm = FakeScreenLLM({"p1": ("vague", "메모")})
    assert PairScreen(llm, tmp_path).screen([pair]) == {"p1": {"label": "vague", "conclusion": "메모", "cached": False}}
    assert PairScreen(FakeScreenLLM(), tmp_path).screen([pair])["p1"]["cached"] is True


# ======================================================================== 사본

def test_the_contract_copy_is_the_docs_yaml_for_these_operations():
    """사본(tests/contracts/ai-link-sentences.json)이 docs 저장소의 yaml 과 같다. yaml 이나 docs 가 없으면 건너뛴다. 다르면 extract_link_sentences_contract.py 로 다시 뽑는다."""
    yaml = pytest.importorskip("yaml")
    import os
    import sys
    root = Path(__file__).resolve().parents[2]
    found = [Path(c) for c in (os.environ.get("AI_CONTRACT_YAML"), root.parent / "docs/api/ai-openapi.yaml", root.parent / "capstone_docs/api/ai-openapi.yaml") if c and Path(c).exists()]
    if not found:
        pytest.skip("계약 파일(api/ai-openapi.yaml)이 없다")
    spec = yaml.safe_load(found[0].read_text(encoding="utf-8"))
    if SENTENCES not in spec["paths"]:
        pytest.skip(f"계약 파일에 {SENTENCES} 가 없다")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contracts"))
    from extract_link_sentences_contract import extract
    assert extract(spec) == SPEC
