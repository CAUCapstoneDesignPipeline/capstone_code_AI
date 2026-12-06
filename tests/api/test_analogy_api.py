"""비슷한 개념 추천 다섯 operation: 꺼져 있을 때(계약대로 503, readiness 그대로), 켜졌을 때의 성공·동시 호출·부분 실패·오류 종류, 요청 제한, profile 불일치.

LLM 은 가짜(FakeLLM)로 바꾼다. 대응 작성·검사의 속(app.services.analogy.mapping · verify)은 따로 시험하므로(tests/services) 여기서는
write_card · verify_card 를 가짜로 바꿔 엔드포인트가 그 결과를 응답으로 옮기는 것만 본다. 진짜 서비스로 이어 보는 시험은 test_analogy_flow.py 에 있다.
"""

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.v1.health import ready_profiles
from app.core.config import Settings
from app.main import create_app
from app.services.analogy.client import Completion
from app.services.analogy.segment import segment_note
from app.services.llm import LLMError

TOKEN = "t"
SEGMENT, HYPOTHESES, RANK, MAP, VERIFY = ("analogy-segment-1", "analogy-hypotheses-llm-1", "analogy-rank-llm-1", "analogy-map-llm-1", "analogy-verify-llm-1")
PATHS = {SEGMENT: "/internal/v1/analogy/paragraphs", HYPOTHESES: "/internal/v1/analogy/hypotheses", RANK: "/internal/v1/analogy/rankings",
         MAP: "/internal/v1/analogy/mappings", VERIFY: "/internal/v1/verifications/analogies"}
ANALOGY_IDS = set(PATHS)

NOTE_A, NOTE_B = "543e9018-3291-5bf1-bf67-b0e8757f8b4f", "4f73a57d-08ef-57d4-bcea-0c490c096add"
TOPIC_A, TOPIC_B = "bbd9fab8-6983-547d-a40f-5ef95c69076f", "f47af5dd-fe9c-5b47-b8d9-44c145a91ccd"
CONTEXT = {"analysisJobId": "c2edd326-c87e-54b2-ac67-f153a076ca6f", "stageExecutionId": "dc758a3c-fe39-5c4f-8bea-e629885f442d",
           "userId": "08f40cd5-00bb-51a7-aaf9-26fef7db4e8b", "noteId": NOTE_A, "noteVersion": 3, "inputRevision": 4, "graphRevision": 7,
           "pipelineVersion": "pipeline-fixture-1"}
BODY_A = ("# 이더넷 🧵\n\n## 프레임 길이 상한\n\n"
          "여러 노드가 버스 하나를 함께 쓴다 😀. 먼저 전송을 시작한 노드가 계속 보내면 다른 노드는 버스를 쓰지 못한다.\n"
          "그래서 프레임 길이를 1500바이트로 제한하고, 프레임 하나를 보낸 뒤에는 모든 노드가 다시 경쟁한다.\n")
BODY_B = ("# CPU 스케줄링\n\n## Round Robin\n\n"
          "FCFS에서는 먼저 온 프로세스가 끝날 때까지 CPU를 쓴다. 실행이 긴 프로세스가 앞에 있으면 뒤의 프로세스가 오래 기다린다.\n"
          "Round Robin은 time quantum이 끝나면 실행 중인 프로세스를 선점하고 ready queue의 다음 프로세스에 CPU를 준다.\n")
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()


def note(note_id, body, title, topic_id, topic, version=3, revision=4):
    return {"noteId": note_id, "noteVersion": version, "inputRevision": revision, "title": title, "body": body, "bodySha256": sha(body),
            "topic": {"id": topic_id, "name": topic}}


def paragraph_of(note_id, body, version=3):
    p = segment_note(body).paragraphs[0]
    return {"noteId": note_id, "noteVersion": version, "bodySha256": sha(body), "headingPath": list(p.heading_path),
            "startOffset": p.start_offset, "endOffset": p.end_offset, "quote": p.quote}


DOC_A = note(NOTE_A, BODY_A, "이더넷", TOPIC_A, "네트워크")
DOC_B = note(NOTE_B, BODY_B, "CPU 스케줄링", TOPIC_B, "운영체제", version=5, revision=6)
PARA_A, PARA_B = paragraph_of(NOTE_A, BODY_A), paragraph_of(NOTE_B, BODY_B, version=5)
PAIR = {"documents": [DOC_A, DOC_B], "a": PARA_A, "b": PARA_B}


def u16_find(quote: str, text: str) -> tuple[int, int]:
    """quote 안에서 text 가 처음 나오는 UTF-16 [시작, 끝)."""
    i = quote.index(text)
    return len(quote[:i].encode("utf-16-le")) // 2, len(quote[:i + len(text)].encode("utf-16-le")) // 2


# 문단 a·b 에서 뽑은 근거 문장 세 쌍
A_TEXTS = ["여러 노드가 버스 하나를 함께 쓴다 😀.", "먼저 전송을 시작한 노드가 계속 보내면 다른 노드는 버스를 쓰지 못한다.", "프레임 길이를 1500바이트로 제한하고"]
B_TEXTS = ["FCFS에서는 먼저 온 프로세스가 끝날 때까지 CPU를 쓴다.", "실행이 긴 프로세스가 앞에 있으면 뒤의 프로세스가 오래 기다린다.", "time quantum이 끝나면 실행 중인 프로세스를 선점하고"]
IDEA = "먼저 자원을 잡은 쪽이 계속 쓰지 못하도록 한 번에 쓸 수 있는 양에 상한을 두고, 상한에 닿으면 다른 쪽에 기회를 준다."
DIFF = "Round Robin은 ready queue의 다음 프로세스에 CPU를 주지만, 이더넷은 프레임 하나를 보낸 뒤 모든 노드가 다시 경쟁한다."


class FakeLLM:
    """app.state.analogy_<단계> 에 넣는 가짜: complete(prompt) → Completion. reply 는 글, 예외, 또는 prompt 를 받는 함수다."""

    def __init__(self, reply="{}", provider="anthropic", model="fake-model", tokens=(100, 20), barrier=None):
        self.reply, self.provider, self.model, self.tokens, self.barrier = reply, provider, model, tokens, barrier
        self.prompts, self.lock = [], threading.Lock()

    def complete(self, prompt):
        with self.lock:
            self.prompts.append(prompt)
        if self.barrier is not None:
            self.barrier.wait(timeout=10)                       # 여럿이 동시에 와야 지나간다 (동시 호출을 증명한다)
        r = self.reply(prompt) if callable(self.reply) else self.reply
        if isinstance(r, Exception):
            raise r
        return Completion(r, *self.tokens, self.model)


def make(analogy=True, slots=8, **llms):
    return create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), analogy_llm=analogy, max_inflight=4, analogy_llm_max_concurrency=slots),
                      analogy_llms=llms)


def body_of(profile, **over):
    base = {"context": dict(CONTEXT), "profileVersion": profile}
    return {**base, **over}


def post(c, path, payload, raw=None, **hdr):
    raw = raw if raw is not None else json.dumps(payload, ensure_ascii=False).encode()
    stage = payload["context"]["stageExecutionId"] if isinstance(payload, dict) and "context" in payload else str(uuid.uuid4())
    h = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4()), "X-Attempt-Id": str(uuid.uuid4()),
         "Idempotency-Key": stage, "X-Input-SHA256": hashlib.sha256(raw).hexdigest(), **hdr}
    return c.post(path, content=raw, headers={k: v for k, v in h.items() if v is not None})


def err(r):
    return r.json()["error"]["code"]


# ---- 요청 만들기 ----

def segment_req(**over):
    return {**body_of(SEGMENT), "note": DOC_A, **over}


def hypotheses_req(n=1, **over):
    paras = [{"paragraphId": f"11111111-0000-4000-8000-{i:012d}", "headingPath": ["이더넷"], "text": f"문단 {i} " + "가" * 90} for i in range(n)]
    return {**body_of(HYPOTHESES), "topicName": "네트워크", "otherTopics": ["운영체제", "데이터베이스"], "paragraphs": paras, **over}


def cand(i, **over):
    return {"candidateId": f"22222222-0000-4000-8000-{i:012d}", "topicName": "운영체제", "headingPath": ["CPU"], "text": f"후보 {i}", **over}


def rank_req(n=1, k=12, **over):
    qs = [{"paragraphId": f"33333333-0000-4000-8000-{i:012d}", "headingPath": [], "text": f"질의 {i}", "candidates": [cand(j) for j in range(k)]} for i in range(n)]
    return {**body_of(RANK), "topicName": "네트워크", "queries": qs, **over}


def map_req(**over):
    return {**body_of(MAP), **PAIR, **over}


def abs_evidence(p, text):
    """문단 p 안의 text 의 노트 기준 근거."""
    start, end = u16_find(p["quote"], text)
    return {"noteId": p["noteId"], "noteVersion": p["noteVersion"], "bodySha256": p["bodySha256"], "startOffset": p["startOffset"] + start,
            "endOffset": p["startOffset"] + end, "quote": text}


def sample_card(n=3):
    return {"idea": IDEA, "items": [{"itemRef": f"m-{i + 1}", "aItem": f"A 항목 {i}", "bItem": f"B 항목 {i}",
                                     "aEvidence": abs_evidence(PARA_A, A_TEXTS[i]), "bEvidence": abs_evidence(PARA_B, B_TEXTS[i])} for i in range(n)],
            "difference": DIFF}


STAMP = {"profileVersion": "analogy-map-llm-1", "provider": "anthropic", "model": "writer-model", "modelRevision": "writer-model@abc",
         "promptVersion": "analogy-map-llm-1", "schemaVersion": "1.0", "preprocessingVersion": "markdown-source-map-1"}


def verify_req(**over):
    return {**body_of(VERIFY), **PAIR, "card": sample_card(), "generationProvenance": [dict(STAMP)], **over}


# ---- 대응 작성·검사 서비스의 함수를 가짜로 바꾸기 ----

class Patched:
    """모듈을 그대로 읽게 하되, 속성을 바꾸면 monkeypatch 로 바꿔 시험이 끝나면 되돌린다 (다른 시험에 새지 않게)."""

    def __init__(self, module, monkeypatch):
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "_mp", monkeypatch)

    def __getattr__(self, name):
        return getattr(self._module, name)

    def __setattr__(self, name, value):
        self._mp.setattr(self._module, name, value, raising=False)


@pytest.fixture
def analogy_modules(monkeypatch):
    """app.services.analogy.mapping · verify. 속성을 바꾸면 시험이 끝날 때 되돌아간다. 응답 stamp 의 코드 hash 는 고정한다."""
    import app.services.analogy.mapping as mapping
    import app.services.analogy.verify as verify
    monkeypatch.setattr("app.services.reasoning.code_revision", lambda *files: "0123456789ab")
    return Patched(mapping, monkeypatch), Patched(verify, monkeypatch)


def outcome_card(mapping, n=3, dropped=0):
    """문단 a·b 의 quote 안 위치로 만든 대응 작성 결과."""
    ev = lambda p, text: mapping.Evidence(*u16_find(p["quote"], text), text)
    items = tuple(mapping.MappingItem(f"A 항목 {i}", f"B 항목 {i}", ev(PARA_A, A_TEXTS[i]), ev(PARA_B, B_TEXTS[i])) for i in range(n))
    return mapping.MappingOutcome(mapping.Card(IDEA, items, DIFF), None, dropped)


# ======================================================================== 꺼져 있을 때

@pytest.mark.parametrize("profile, payload", [(SEGMENT, segment_req()), (HYPOTHESES, hypotheses_req()), (RANK, rank_req()),
                                              (MAP, map_req()), (VERIFY, verify_req())])
def test_every_operation_is_503_when_the_switch_is_off(profile, payload):
    llm = FakeLLM()
    with TestClient(make(analogy=False, hypotheses=llm, rank=llm, map=llm, verify=llm)) as c:        # 주입한 것도 스위치가 꺼져 있으면 쓰지 않는다
        r = post(c, PATHS[profile], payload)
    assert r.status_code == 503 and err(r) == "SERVICE_UNAVAILABLE"
    e = r.json()["error"]
    assert e["retryable"] is True and e["message"] == "AI 서비스를 일시적으로 사용할 수 없습니다." and e["requestId"] == r.headers["X-Request-Id"]
    assert r.headers["Retry-After"] == "30" and not llm.prompts


def test_off_is_the_default_and_the_switch_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv("AI_ANALOGY_LLM", raising=False)
    assert Settings.from_env().analogy_llm is False
    monkeypatch.setenv("AI_ANALOGY_LLM", "0")
    assert Settings.from_env().analogy_llm is False
    monkeypatch.setenv("AI_ANALOGY_LLM", "1")
    assert Settings.from_env().analogy_llm is True


def test_the_llm_concurrency_limit_is_sixteen_unless_the_environment_says_otherwise(monkeypatch):
    monkeypatch.delenv("AI_ANALOGY_LLM_MAX_CONCURRENCY", raising=False)
    assert Settings(service_token=TOKEN, concept_idf=Path("none.json")).analogy_llm_max_concurrency == 16 and Settings.from_env().analogy_llm_max_concurrency == 16
    monkeypatch.setenv("AI_ANALOGY_LLM_MAX_CONCURRENCY", "3")
    assert Settings.from_env().analogy_llm_max_concurrency == 3
    monkeypatch.setenv("AI_ANALOGY_LLM_MAX_CONCURRENCY", "0")              # 0 이하는 한 번에 하나다 (아무것도 못 부르게 되지 않는다)
    assert Settings.from_env().analogy_llm_max_concurrency == 1


def test_off_state_other_checks_still_come_first_for_auth_and_not_for_the_rest():
    with TestClient(make(analogy=False)) as c:
        assert post(c, PATHS[SEGMENT], segment_req(), Authorization="Bearer wrong").status_code == 401
        assert post(c, PATHS[SEGMENT], segment_req(), **{"X-Request-Id": "nope"}).status_code == 400
        assert post(c, PATHS[SEGMENT], {"not": "valid"}).status_code == 503                  # 꺼져 있으면 본문을 보지 않고 503


def test_off_leaves_readiness_and_the_other_endpoints_as_they_were():
    from app.services.concepts import ConceptExtractor, ExtractConfig
    app = create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json")), extractor=ConceptExtractor(ExtractConfig()),
                     analogy_llms={"hypotheses": FakeLLM(), "rank": FakeLLM(), "map": FakeLLM(), "verify": FakeLLM()})
    with TestClient(app) as c:
        r = c.get("/internal/v1/health/ready", headers={"Authorization": f"Bearer {TOKEN}", "X-Request-Id": str(uuid.uuid4())})
        assert r.status_code == 200
        listed = r.json()["profileVersions"]
        assert not ANALOGY_IDS & set(listed) and not [p for p in listed if p.startswith("analogy-")]
        assert listed == sorted(listed) and listed == ready_profiles(c.app.state)
        # 기존 profile 만으로 만든 목록과 같다 (비슷한 개념 추천의 profile 만 빠졌다)
        from app.core.config import EXTRACT_PROFILES
        from app.services.reasoning import REASONING_PROFILES
        from app.api.v1.pipeline import profile_ready
        expected = sorted([p.id for p in EXTRACT_PROFILES.values() if profile_ready(c.app.state, p)]
                          + [p.id for p in REASONING_PROFILES.values() if not p.id.startswith("analogy-") and p.ready(c.app.state)])
        assert listed == expected
        assert c.get("/internal/v1/health/live", headers={"Authorization": f"Bearer {TOKEN}", "X-Request-Id": str(uuid.uuid4())}).json() == {"status": "alive", "schemaVersion": "1.0"}
    assert [getattr(app.state, f"analogy_{s}") for s in ("segment", "hypotheses", "rank", "map", "verify")] == [None] * 5


# ======================================================================== 준비 상태

def test_readiness_lists_a_profile_only_when_its_stage_is_ready():
    with TestClient(make()) as c:
        assert set(ready_profiles(c.app.state)) & ANALOGY_IDS == {SEGMENT}                       # 문단 분할은 모델이 없다
    with TestClient(make(hypotheses=FakeLLM(), rank=FakeLLM())) as c:
        assert set(ready_profiles(c.app.state)) & ANALOGY_IDS == {SEGMENT, HYPOTHESES, RANK}
    with TestClient(make(hypotheses=FakeLLM(), rank=FakeLLM(), map=FakeLLM(), verify=FakeLLM())) as c:
        assert set(ready_profiles(c.app.state)) & ANALOGY_IDS == ANALOGY_IDS


def test_a_stage_without_its_llm_is_503_but_others_work():
    with TestClient(make(hypotheses=FakeLLM())) as c:
        assert post(c, PATHS[RANK], rank_req()).status_code == 503
        assert post(c, PATHS[MAP], map_req()).status_code == 503
        assert post(c, PATHS[VERIFY], verify_req()).status_code == 503
        assert post(c, PATHS[SEGMENT], segment_req()).status_code == 200


def test_the_environment_builds_the_stage_clients_and_a_bad_stage_config_leaves_only_that_stage_unready(monkeypatch):
    for k in ("AI_LLM_PROVIDER", "AI_LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AI_ANALOGY_LLM", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    for role, model in (("MAP", "writer-1"), ("VERIFY", "checker-1")):                       # manifest 가 단계마다 제공자·모델·추론량을 고정한다
        monkeypatch.setenv(f"AI_ANALOGY_{role}_LLM_PROVIDER", "anthropic")
        monkeypatch.setenv(f"AI_ANALOGY_{role}_LLM_MODEL", model)
    monkeypatch.setenv("AI_ANALOGY_VERIFY_LLM_EFFORT", "high")
    monkeypatch.setenv("AI_ANALOGY_RANK_LLM_PROVIDER", "mistral")                         # 틀린 설정: 고르기만 준비되지 않는다
    with TestClient(create_app(Settings.from_env())) as c:
        st = c.app.state
        assert (st.analogy_map.model, st.analogy_verify.model, st.analogy_verify.effort) == ("writer-1", "checker-1", "high")
        assert st.analogy_hypotheses.provider == "anthropic" and st.analogy_hypotheses.effort == "medium" and st.analogy_rank is None
        assert set(ready_profiles(st)) & ANALOGY_IDS == ANALOGY_IDS - {RANK}


def test_without_a_provider_the_llm_stages_stay_unready(monkeypatch):
    for k in ("AI_LLM_PROVIDER", "AI_LLM_MODEL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AI_ANALOGY_LLM", "1")
    with TestClient(create_app(Settings.from_env())) as c:
        assert set(ready_profiles(c.app.state)) & ANALOGY_IDS == {SEGMENT}


# ======================================================================== 문단 분할

def test_segment_returns_the_paragraphs_of_the_note():
    with TestClient(make()) as c:
        r = post(c, PATHS[SEGMENT], segment_req())
    assert r.status_code == 200, r.text
    d = r.json()
    p, = d["paragraphs"]
    assert d["context"] == CONTEXT and d["excluded"] == {"short": 0, "empty": 1}
    assert d["meta"]["profileVersion"] == SEGMENT and d["meta"]["provider"] == "local" and d["meta"]["model"] == "analogy-segment-rules"
    assert d["meta"]["promptVersion"] == "analogy-segment-rules-1" and d["meta"]["schemaVersion"] == "1.0" and d["meta"]["preprocessingVersion"] == "markdown-source-map-1"
    assert len(d["meta"]["modelRevision"]) == 12 and "usage" not in d
    assert p["ordinal"] == 0 and p["headingPath"] == ["이더넷 🧵", "프레임 길이 상한"] and (p["headingOccurrence"], p["part"], p["parts"]) == (0, 0, 1)
    assert BODY_A.encode("utf-16-le")[2 * p["startOffset"]:2 * p["endOffset"]].decode("utf-16-le") == p["quote"] == PARA_A["quote"]
    assert (p["startLine"], p["endLine"]) == (3, 6) and p["embeddingText"] == "이더넷 🧵 > 프레임 길이 상한\n" + p["text"] and p["charCount"] >= 80


def test_segment_an_empty_note_gives_no_paragraphs():
    with TestClient(make()) as c:
        r = post(c, PATHS[SEGMENT], segment_req(note=note(NOTE_A, "", "빈 노트", None, "미분류")))
    assert r.status_code == 200 and r.json()["paragraphs"] == [] and r.json()["excluded"] == {"short": 0, "empty": 0}


def test_segment_ordinals_run_without_gaps_across_a_big_note():
    big = "".join(f"## 구역 {i}\n\n" + "가" * 100 + "\n\n" for i in range(50))
    with TestClient(make()) as c:
        r = post(c, PATHS[SEGMENT], segment_req(note=note(NOTE_A, big, "큰 노트", None, "미분류")))
    assert r.status_code == 200 and [p["ordinal"] for p in r.json()["paragraphs"]] == list(range(50))


def test_segment_over_400_paragraphs_is_a_502_not_a_cut():
    body = "".join(f"## s{i}\n" + "가" * 80 + "\n" for i in range(401))
    assert len(body) <= 50000
    with TestClient(make()) as c:
        r = post(c, PATHS[SEGMENT], segment_req(note=note(NOTE_A, body, "많은 노트", None, "미분류")))
    assert r.status_code == 502 and err(r) == "OUTPUT_LIMIT_EXCEEDED" and r.json()["error"]["retryable"] is False


@pytest.mark.parametrize("edit, status, code", [
    (lambda b: b["context"].update(noteId=NOTE_B), 422, "INVALID_REFERENCE"),
    (lambda b: b["context"].update(noteVersion=9), 422, "INVALID_REFERENCE"),
    (lambda b: b["context"].update(inputRevision=9), 422, "INVALID_REFERENCE"),
    (lambda b: b["note"].update(bodySha256="0" * 64), 422, "INVALID_REFERENCE"),
    (lambda b: b["note"].update(body=BODY_A + "다름", bodySha256=sha(BODY_A)), 422, "INVALID_REFERENCE"),
    (lambda b: b["note"].update(body="\u1100\u1161" * 90, bodySha256=sha("\u1100\u1161" * 90)), 422, "INVALID_REFERENCE"),      # 자모로 풀어 쓴 한글: NFC 가 아니다
    (lambda b: b.update(extra=1), 400, "VALIDATION_FAILED"),
    (lambda b: b.pop("note"), 400, "VALIDATION_FAILED"),
    (lambda b: b["note"].update(body="가" * 50001, bodySha256=sha("가" * 50001)), 413, "INPUT_TOO_LARGE"),
])
def test_segment_rejects_bad_requests(edit, status, code):
    body = json.loads(json.dumps(segment_req()))
    edit(body)
    with TestClient(make()) as c:
        r = post(c, PATHS[SEGMENT], body)
    assert r.status_code == status and err(r) == code


# ======================================================================== 공통 검사

def test_common_header_and_body_checks_apply_to_all_five():
    llm = FakeLLM()
    with TestClient(make(hypotheses=llm, rank=llm, map=llm, verify=llm)) as c:
        for profile, payload in ((SEGMENT, segment_req()), (HYPOTHESES, hypotheses_req()), (RANK, rank_req()), (MAP, map_req()), (VERIFY, verify_req())):
            path = PATHS[profile]
            assert post(c, path, payload, Authorization=None).status_code == 401
            assert post(c, path, payload, **{"X-Attempt-Id": None}).status_code == 400
            assert post(c, path, payload, **{"Idempotency-Key": str(uuid.uuid4())}).status_code == 409           # stageExecutionId 와 다르다
            assert post(c, path, payload, **{"X-Input-SHA256": "0" * 64}).status_code == 409
            assert post(c, path, payload, **{"Content-Type": "text/plain"}).status_code == 415
            assert post(c, path, payload, raw=b"{not json").status_code in (400, 409)
    assert not llm.prompts


@pytest.mark.parametrize("path_of, payload, wrong", [
    (SEGMENT, segment_req(), [HYPOTHESES, MAP, "extract-det-3", "analogy-segment-fixture-1", "no-such"]),
    (HYPOTHESES, hypotheses_req(), [SEGMENT, RANK, "merge-det-1"]),
    (RANK, rank_req(), [HYPOTHESES, VERIFY]),
    (MAP, map_req(), [VERIFY, SEGMENT]),
    (VERIFY, verify_req(), [MAP, HYPOTHESES]),
])
def test_a_profile_of_another_operation_is_422_unsupported_profile(path_of, payload, wrong):
    llm = FakeLLM()
    with TestClient(make(hypotheses=llm, rank=llm, map=llm, verify=llm)) as c:
        for profile in wrong:
            r = post(c, PATHS[path_of], {**payload, "profileVersion": profile})
            assert r.status_code == 422 and err(r) == "UNSUPPORTED_PROFILE", (path_of, profile)
            assert r.json()["error"]["details"] == [{"field": "profileVersion", "reason": "unknown_reference"}]
    assert not llm.prompts


# ======================================================================== 가상 대응

GEN_ANSWER = json.dumps({"summary": "한 자원을 먼저 잡은 쪽의 독점을 상한으로 끊는다.",
                         "analogs": [{"topic": "운영체제", "text": "Round Robin 은 time quantum 이 지나면 선점한다."}]}, ensure_ascii=False)


def test_hypotheses_one_result_per_paragraph_with_usage_and_stamp():
    llm = FakeLLM(GEN_ANSWER, model="gen-model", tokens=(100, 20))
    req = hypotheses_req(3)
    with TestClient(make(hypotheses=llm)) as c:
        r = post(c, PATHS[HYPOTHESES], req)
    assert r.status_code == 200, r.text
    d = r.json()
    assert [h["paragraphId"] for h in d["hypotheses"]] == [p["paragraphId"] for p in req["paragraphs"]]
    assert all(h["status"] == "generated" and h["summary"] and h["analogs"] == [{"topic": "운영체제", "text": "Round Robin 은 time quantum 이 지나면 선점한다."}] for h in d["hypotheses"])
    assert d["usage"] == {"inputTokens": 300, "outputTokens": 60} and len(llm.prompts) == 3                    # 문단마다 한 번
    m = d["meta"]
    assert (m["profileVersion"], m["provider"], m["model"], m["promptVersion"]) == (HYPOTHESES, "anthropic", "gen-model", HYPOTHESES)
    assert m["modelRevision"].startswith("gen-model@") and d["context"] == CONTEXT
    sent = [json.loads(p.rpartition("## 입력\n")[2]) for p in llm.prompts]
    assert {s["text"] for s in sent} == {p["text"] for p in req["paragraphs"]} and all(s["topic"] == "네트워크" and s["other_topics"] == ["운영체제", "데이터베이스"] for s in sent)


def test_hypotheses_run_the_paragraphs_in_parallel():
    llm = FakeLLM(GEN_ANSWER, barrier=threading.Barrier(8))                  # 8개가 동시에 와야 지나간다. 차례로 부르면 시간 초과로 깨진다
    with TestClient(make(hypotheses=llm)) as c:
        r = post(c, PATHS[HYPOTHESES], hypotheses_req(8))
    assert r.status_code == 200 and len(r.json()["hypotheses"]) == 8


def test_hypotheses_a_broken_answer_fails_only_that_paragraph():
    req = hypotheses_req(3)
    bad = req["paragraphs"][1]["text"]
    llm = FakeLLM(lambda prompt: "깨진 출력입니다" if bad in prompt else GEN_ANSWER)
    with TestClient(make(hypotheses=llm)) as c:
        r = post(c, PATHS[HYPOTHESES], req)
    assert r.status_code == 200
    h = r.json()["hypotheses"]
    assert [x["status"] for x in h] == ["generated", "failed", "generated"] and h[1]["summary"] == "" and h[1]["analogs"] == []


def test_hypotheses_topics_the_request_did_not_list_are_dropped():
    answer = json.dumps({"summary": "요약", "analogs": [{"topic": "물리", "text": "x"}, {"topic": "데이터베이스", "text": "락 타임아웃"}]}, ensure_ascii=False)
    with TestClient(make(hypotheses=FakeLLM(answer))) as c:
        r = post(c, PATHS[HYPOTHESES], hypotheses_req())
    assert [a["topic"] for a in r.json()["hypotheses"][0]["analogs"]] == ["데이터베이스"]


@pytest.mark.parametrize("error, status, code", [
    (LLMError("timeout"), 504, "MODEL_TIMEOUT"), (LLMError("rate_limit"), 429, "AI_BUSY"), (LLMError("auth"), 503, "SERVICE_UNAVAILABLE"),
    (LLMError("provider"), 502, "MODEL_PROVIDER_ERROR")])
def test_a_provider_error_or_timeout_is_an_error_for_the_whole_request(error, status, code):
    req = hypotheses_req(3)
    llm = FakeLLM(lambda prompt: error if req["paragraphs"][2]["text"] in prompt else GEN_ANSWER)
    with TestClient(make(hypotheses=llm)) as c:
        r = post(c, PATHS[HYPOTHESES], req)
    assert r.status_code == status and err(r) == code


@pytest.mark.parametrize("error", [LLMError("refusal", "category=x"), LLMError("invalid_output", "stop_reason=max_tokens")])
def test_hypotheses_a_refused_or_cut_off_answer_fails_only_that_paragraph(error):
    """계약: 한 문단의 모델 출력만 어긋나면 그 문단만 failed. 모델이 한 문단을 거절했거나 답이 출력 한도에서 끊겨도 나머지 문단의 결과를 버리지 않는다."""
    req = hypotheses_req(3)
    llm = FakeLLM(lambda prompt: error if req["paragraphs"][2]["text"] in prompt else GEN_ANSWER)
    with TestClient(make(hypotheses=llm)) as c:
        r = post(c, PATHS[HYPOTHESES], req)
    assert r.status_code == 200, r.text
    h = r.json()["hypotheses"]
    assert [x["status"] for x in h] == ["generated", "generated", "failed"] and h[2] == {"paragraphId": req["paragraphs"][2]["paragraphId"], "status": "failed", "summary": "", "analogs": []}
    assert "usage" not in r.json()                                  # 오류로 끝난 호출의 토큰은 셀 수 없다


def test_hypotheses_every_paragraph_refused_is_still_a_200_with_all_failed():
    with TestClient(make(hypotheses=FakeLLM(LLMError("refusal")))) as c:
        r = post(c, PATHS[HYPOTHESES], hypotheses_req(2))
    assert r.status_code == 200 and [x["status"] for x in r.json()["hypotheses"]] == ["failed", "failed"]


def test_hypotheses_text_that_is_not_nfc_or_not_utf8_never_reaches_the_response():
    import unicodedata
    nfd = json.dumps({"summary": unicodedata.normalize("NFD", "독점을 상한으로 끊는다"), "analogs": [{"topic": "운영체제", "text": unicodedata.normalize("NFD", "선점한다")}]}, ensure_ascii=False)
    req = hypotheses_req(2)
    llm = FakeLLM(lambda prompt: nfd if req["paragraphs"][0]["text"] in prompt else '{"summary": "요약 \\ud83d", "analogs": []}')
    with TestClient(make(hypotheses=llm)) as c:
        r = post(c, PATHS[HYPOTHESES], req)
    assert r.status_code == 200, r.text
    first, second = r.json()["hypotheses"]
    assert (first["summary"], first["analogs"][0]["text"]) == ("독점을 상한으로 끊는다", "선점한다")          # NFC 로 맞춰 준다 (BE 가 그대로 임베딩 요청에 싣는다)
    assert second["status"] == "failed"                             # 짝 없는 surrogate: 요청 전체 502 가 아니라 그 문단만


def test_the_whole_request_has_one_time_limit_even_with_many_paragraphs(monkeypatch):
    import time
    monkeypatch.setattr("app.api.v1.reasoning.REQUEST_TIMEOUT_S", 0.3)                    # 운영은 115초
    llm = FakeLLM(lambda prompt: (time.sleep(1.0), GEN_ANSWER)[1])
    with TestClient(make(hypotheses=llm)) as c:
        t0 = time.monotonic()
        r = post(c, PATHS[HYPOTHESES], hypotheses_req(8))
        took = time.monotonic() - t0
    assert r.status_code == 504 and err(r) == "MODEL_TIMEOUT" and r.json()["error"]["retryable"] is True
    assert took < 2.5 and len(llm.prompts) == 8                                         # 문단 여덟 개를 동시에 시작했다 (차례로 하면 8초)


@pytest.mark.parametrize("edit, status, code", [
    (lambda b: b["paragraphs"].append(dict(b["paragraphs"][0])), 422, "INVALID_REFERENCE"),                       # paragraphId 중복
    (lambda b: b["otherTopics"].append("운영체제"), 422, "INVALID_REFERENCE"),                                      # 주제 중복
    (lambda b: b["otherTopics"].append("네트워크"), 422, "INVALID_REFERENCE"),                                      # 이 노트의 주제
    (lambda b: b["otherTopics"].append("미분류"), 422, "INVALID_REFERENCE"),
    (lambda b: b.update(paragraphs=[]), 400, "VALIDATION_FAILED"),
    (lambda b: b.update(topicName=""), 400, "VALIDATION_FAILED"),
    (lambda b: b["paragraphs"][0].update(paragraphId="not-a-uuid"), 400, "VALIDATION_FAILED"),
    (lambda b: b["paragraphs"][0].update(headingPath=[""]), 400, "VALIDATION_FAILED"),
    (lambda b: b.update(paragraphs=hypotheses_req(9)["paragraphs"]), 413, "INPUT_TOO_LARGE"),                       # 문단 9개
    (lambda b: b.update(otherTopics=[f"주제{i}" for i in range(31)]), 413, "INPUT_TOO_LARGE"),                      # 다른 주제 31개
    (lambda b: b["paragraphs"][0].update(text="가" * 2001), 413, "INPUT_TOO_LARGE"),                                # 글 2,001자
    (lambda b: b.update(topicName="가" * 51), 413, "INPUT_TOO_LARGE"),
    (lambda b: b["paragraphs"][0].update(headingPath=["가"] * 7), 413, "INPUT_TOO_LARGE"),
    (lambda b: b["paragraphs"][0].update(headingPath=["가" * 201]), 413, "INPUT_TOO_LARGE"),
])
def test_hypotheses_request_limits_and_cross_checks(edit, status, code):
    llm = FakeLLM(GEN_ANSWER)
    body = hypotheses_req()
    edit(body)
    with TestClient(make(hypotheses=llm)) as c:
        r = post(c, PATHS[HYPOTHESES], body)
    assert r.status_code == status and err(r) == code and not llm.prompts


def test_hypotheses_exactly_at_the_limits_is_accepted():
    body = hypotheses_req(8, otherTopics=[f"주제{i}" for i in range(30)], topicName="가" * 50)
    body["paragraphs"][0].update(text="가" * 2000, headingPath=["나" * 200] * 6)
    with TestClient(make(hypotheses=FakeLLM(GEN_ANSWER))) as c:
        assert post(c, PATHS[HYPOTHESES], body).status_code == 200


# ======================================================================== 고르기

def ranked_answer(ids):
    return json.dumps({"ranked": ids})


def test_rankings_one_result_per_query_ranked_in_the_models_order():
    req = rank_req(2)
    ids = [c["candidateId"] for c in req["queries"][0]["candidates"]]
    llm = FakeLLM(ranked_answer([ids[4], ids[1], ids[7]]), model="rank-model", tokens=(500, 30))
    with TestClient(make(rank=llm)) as c:
        r = post(c, PATHS[RANK], req)
    assert r.status_code == 200, r.text
    d = r.json()
    assert [x["paragraphId"] for x in d["rankings"]] == [q["paragraphId"] for q in req["queries"]]
    assert all(x["status"] == "ranked" and x["ranked"] == [ids[4], ids[1], ids[7]] for x in d["rankings"])
    assert d["usage"] == {"inputTokens": 1000, "outputTokens": 60} and len(llm.prompts) == 2
    assert d["meta"]["profileVersion"] == RANK and d["meta"]["model"] == "rank-model" and d["meta"]["promptVersion"] == RANK
    sent = json.loads(llm.prompts[0].rpartition("## 입력\n")[2])
    assert sent["query"]["topic"] == "네트워크" and [x["cid"] for x in sent["candidates"]] == ids          # 후보는 받은 순서 그대로


def test_rankings_drop_ids_that_were_not_in_the_input_and_duplicates():
    req = rank_req(1, k=5)
    ids = [c["candidateId"] for c in req["queries"][0]["candidates"]]
    other = rank_req(1, k=5)["queries"][0]["candidates"]
    stranger = "99999999-0000-4000-8000-000000000001"
    llm = FakeLLM(ranked_answer([ids[2], stranger, ids[2], ids[0], stranger.upper(), ids[3]]))
    with TestClient(make(rank=llm)) as c:
        r = post(c, PATHS[RANK], req)
    assert r.json()["rankings"][0] == {"paragraphId": req["queries"][0]["paragraphId"], "status": "ranked", "ranked": [ids[2], ids[0], ids[3]]}
    assert other                                                                                     # (후보 id 는 질의마다 같은 값을 쓸 수 있다)


def test_rankings_at_most_ten_even_if_the_model_returns_more():
    req = rank_req(1, k=50)
    ids = [c["candidateId"] for c in req["queries"][0]["candidates"]]
    with TestClient(make(rank=FakeLLM(ranked_answer(ids)))) as c:
        r = post(c, PATHS[RANK], req)
    assert r.json()["rankings"][0]["ranked"] == ids[:10]


def test_rankings_fewer_candidates_than_ten_rank_them_all():
    req = rank_req(1, k=3)
    ids = [c["candidateId"] for c in req["queries"][0]["candidates"]]
    with TestClient(make(rank=FakeLLM(ranked_answer(ids[::-1])))) as c:
        assert post(c, PATHS[RANK], req).json()["rankings"][0]["ranked"] == ids[::-1]


def test_rankings_run_the_queries_in_parallel_and_fail_only_the_broken_one():
    req = rank_req(8, k=3)
    llm = FakeLLM(lambda p: "깨졌다" if "질의 5" in p else ranked_answer([req["queries"][0]["candidates"][0]["candidateId"]]), barrier=threading.Barrier(8))
    with TestClient(make(rank=llm)) as c:
        r = post(c, PATHS[RANK], req)
    assert r.status_code == 200
    assert [x["status"] for x in r.json()["rankings"]] == ["ranked"] * 5 + ["failed"] + ["ranked"] * 2
    assert r.json()["rankings"][5]["ranked"] == []


def test_rankings_a_provider_error_is_an_error_for_the_whole_request():
    with TestClient(make(rank=FakeLLM(LLMError("timeout")))) as c:
        r = post(c, PATHS[RANK], rank_req(2))
    assert r.status_code == 504 and err(r) == "MODEL_TIMEOUT"


@pytest.mark.parametrize("error", [LLMError("refusal"), LLMError("invalid_output", "finish_reason=MAX_TOKENS")])
def test_rankings_a_refused_or_cut_off_answer_fails_only_that_query(error):
    req = rank_req(3, k=3)
    ids = [c["candidateId"] for c in req["queries"][0]["candidates"]]
    llm = FakeLLM(lambda p: error if "질의 1" in p else ranked_answer(ids))
    with TestClient(make(rank=llm)) as c:
        r = post(c, PATHS[RANK], req)
    assert r.status_code == 200, r.text
    assert [(x["status"], x["ranked"]) for x in r.json()["rankings"]] == [("ranked", ids), ("failed", []), ("ranked", ids)]


# ======================================================================== LLM 동시 호출 상한

class Counting(FakeLLM):
    """동시에 들어와 있는 호출 수의 최댓값을 잰다."""

    def __init__(self, reply, seconds=0.05, **kw):
        super().__init__(reply, **kw)
        self.seconds, self.now, self.peak = seconds, 0, 0

    def complete(self, prompt):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
        try:
            time.sleep(self.seconds)
            return super().complete(prompt)
        finally:
            with self.lock:
                self.now -= 1


def test_llm_calls_are_bounded_across_requests_and_stages():
    """한 요청이 문단 8개를 동시에 부르고 요청 여럿이 겹쳐도, 프로세스 전체에서 동시에 나가는 호출은 상한을 넘지 않는다. 결과는 모두 온다."""
    gen = Counting(GEN_ANSWER)
    rank = Counting(lambda p: ranked_answer([cand(0)["candidateId"]]))
    rank.lock = gen.lock                                           # 두 단계의 호출을 함께 센다
    total = {"now": 0, "peak": 0}

    def counted(llm):
        inner = llm.complete

        def complete(prompt):
            with gen.lock:
                total["now"] += 1
                total["peak"] = max(total["peak"], total["now"])
            try:
                return inner(prompt)
            finally:
                with gen.lock:
                    total["now"] -= 1
        llm.complete = complete

    counted(gen), counted(rank)
    with TestClient(make(slots=3, hypotheses=gen, rank=rank)) as c:
        out = {}
        ts = [threading.Thread(target=lambda k=k, path=path, req=req: out.__setitem__(k, post(c, path, req)))
              for k, (path, req) in enumerate([(PATHS[HYPOTHESES], hypotheses_req(8)), (PATHS[RANK], rank_req(8, k=2)), (PATHS[HYPOTHESES], hypotheses_req(6))])]
        [t.start() for t in ts]
        [t.join() for t in ts]
    assert [out[k].status_code for k in range(3)] == [200, 200, 200]
    assert len(out[0].json()["hypotheses"]) == 8 and len(out[1].json()["rankings"]) == 8 and len(gen.prompts) == 14 and len(rank.prompts) == 8
    assert 1 < total["peak"] <= 3


def test_waiting_for_an_llm_slot_counts_against_the_request_time_limit(monkeypatch):
    """자리를 기다리다 요청 시간 제한을 넘기면 시간 초과다. 기다리던 호출은 제한이 지난 뒤에 나가지 않는다."""
    monkeypatch.setattr("app.api.v1.reasoning.REQUEST_TIMEOUT_S", 0.4)
    llm = FakeLLM(lambda prompt: (time.sleep(1.0), GEN_ANSWER)[1])
    with TestClient(make(slots=2, hypotheses=llm)) as c:
        r = post(c, PATHS[HYPOTHESES], hypotheses_req(8))
        assert r.status_code == 504 and err(r) == "MODEL_TIMEOUT" and r.json()["error"]["retryable"] is True
        time.sleep(1.2)
        assert len(llm.prompts) == 2                                # 자리 둘만 나갔고 나머지 여섯은 부르지 않았다
        llm.reply = GEN_ANSWER                                      # 자리가 모두 돌아와 다음 요청은 그대로 된다
        monkeypatch.setattr("app.api.v1.reasoning.REQUEST_TIMEOUT_S", 30)
        assert post(c, PATHS[HYPOTHESES], hypotheses_req(3)).status_code == 200


@pytest.mark.parametrize("edit, status, code", [
    (lambda b: b["queries"].append(dict(b["queries"][0])), 422, "INVALID_REFERENCE"),                                  # paragraphId 중복
    (lambda b: b["queries"][0]["candidates"].append(dict(b["queries"][0]["candidates"][0])), 422, "INVALID_REFERENCE"),  # candidateId 중복
    (lambda b: b.update(queries=[]), 400, "VALIDATION_FAILED"),
    (lambda b: b["queries"][0].update(candidates=[]), 400, "VALIDATION_FAILED"),
    (lambda b: b["queries"][0]["candidates"][0].update(topicName=""), 400, "VALIDATION_FAILED"),
    (lambda b: b.update(queries=rank_req(9, k=2)["queries"]), 413, "INPUT_TOO_LARGE"),                                 # 질의 9개
    (lambda b: b["queries"][0].update(candidates=[cand(i) for i in range(51)]), 413, "INPUT_TOO_LARGE"),               # 후보 51개
    (lambda b: b["queries"][0]["candidates"][0].update(text="가" * 701), 413, "INPUT_TOO_LARGE"),                      # 후보 글 701자
    (lambda b: b["queries"][0].update(text="가" * 2001), 413, "INPUT_TOO_LARGE"),
    (lambda b: b["queries"][0]["candidates"][0].update(headingPath=["가"] * 7), 413, "INPUT_TOO_LARGE"),
])
def test_rankings_request_limits_and_cross_checks(edit, status, code):
    llm = FakeLLM(ranked_answer([]))
    body = rank_req(1, k=3)
    edit(body)
    with TestClient(make(rank=llm)) as c:
        r = post(c, PATHS[RANK], body)
    assert r.status_code == status and err(r) == code and not llm.prompts


def test_rankings_exactly_at_the_limits_is_accepted_and_the_same_candidates_may_repeat_across_queries():
    body = rank_req(8, k=50)
    body["queries"][0]["candidates"][0]["text"] = "가" * 700
    with TestClient(make(rank=FakeLLM(ranked_answer([])))) as c:
        r = post(c, PATHS[RANK], body)
    assert r.status_code == 200 and [x["status"] for x in r.json()["rankings"]] == ["ranked"] * 8 and r.json()["rankings"][0]["ranked"] == []


# ======================================================================== 대응 작성

def test_mapping_converts_the_card_to_note_offsets(analogy_modules):
    mapping, _ = analogy_modules
    seen = {}

    def write_card(complete, a, b):
        seen.update(a=a, b=b, text=complete("프롬프트"))
        return outcome_card(mapping, 3, dropped=1)

    llm = FakeLLM("모델이 쓴 글", model="writer-model", tokens=(2100, 520))
    mapping.write_card = write_card
    with TestClient(make(map=llm)) as c:
        r = post(c, PATHS[MAP], map_req())
    assert r.status_code == 200, r.text
    d = r.json()
    assert seen["text"] == "모델이 쓴 글" and llm.prompts == ["프롬프트"]
    a, b = seen["a"], seen["b"]
    assert (a.topic, tuple(a.heading_path), a.quote) == ("네트워크", ("이더넷 🧵", "프레임 길이 상한"), PARA_A["quote"])
    assert (b.topic, tuple(b.heading_path), b.quote) == ("운영체제", ("CPU 스케줄링", "Round Robin"), PARA_B["quote"])
    assert (d["status"], d["noneReason"], d["droppedItems"]) == ("card", None, 1) and d["usage"] == {"inputTokens": 2100, "outputTokens": 520}
    assert d["card"]["idea"] == IDEA and d["card"]["difference"] == DIFF and [i["itemRef"] for i in d["card"]["items"]] == ["m-1", "m-2", "m-3"]
    for item, at, bt in zip(d["card"]["items"], A_TEXTS, B_TEXTS):
        for ev, body, text, para in ((item["aEvidence"], BODY_A, at, PARA_A), (item["bEvidence"], BODY_B, bt, PARA_B)):
            assert body.encode("utf-16-le")[2 * ev["startOffset"]:2 * ev["endOffset"]].decode("utf-16-le") == ev["quote"] == text       # 노트 본문의 원문 그대로
            assert (ev["noteId"], ev["noteVersion"], ev["bodySha256"]) == (para["noteId"], para["noteVersion"], para["bodySha256"])
            assert para["startOffset"] <= ev["startOffset"] < ev["endOffset"] <= para["endOffset"] and "\n" not in ev["quote"]
    assert d["meta"]["profileVersion"] == MAP and d["meta"]["model"] == "writer-model" and d["meta"]["promptVersion"] == MAP and d["context"] == CONTEXT


def test_mapping_none_has_a_reason_and_no_card(analogy_modules):
    mapping, _ = analogy_modules
    mapping.write_card = lambda complete, a, b: (complete("p"), mapping.MappingOutcome(None, "too_few_items", 2))[1]
    with TestClient(make(map=FakeLLM(tokens=(10, 5)))) as c:
        r = post(c, PATHS[MAP], map_req())
    d = r.json()
    assert r.status_code == 200 and (d["status"], d["card"], d["noneReason"], d["droppedItems"]) == ("none", None, "too_few_items", 2) and "usage" in d


def test_mapping_usage_is_left_out_when_tokens_are_unknown(analogy_modules):
    mapping, _ = analogy_modules
    mapping.write_card = lambda complete, a, b: (complete("p"), mapping.MappingOutcome(None, "declined", 0))[1]
    with TestClient(make(map=FakeLLM(tokens=(None, None)))) as c:
        r = post(c, PATHS[MAP], map_req())
    assert r.status_code == 200 and "usage" not in r.json()


def test_mapping_a_broken_model_output_is_502(analogy_modules):
    mapping, _ = analogy_modules

    def broken(complete, a, b):
        raise ValueError("깨진 출력")

    mapping.write_card = broken
    with TestClient(make(map=FakeLLM())) as c:
        r = post(c, PATHS[MAP], map_req())
    assert r.status_code == 502 and err(r) == "INVALID_MODEL_OUTPUT" and r.json()["error"]["retryable"] is False


def test_mapping_provider_errors_pass_through_the_complete_function(analogy_modules):
    mapping, _ = analogy_modules
    mapping.write_card = lambda complete, a, b: complete("p")
    with TestClient(make(map=FakeLLM(LLMError("timeout")))) as c:
        assert post(c, PATHS[MAP], map_req()).status_code == 504
    with TestClient(make(map=FakeLLM(LLMError("provider")))) as c:
        assert post(c, PATHS[MAP], map_req()).status_code == 502


def bad_evidence_cases(mapping):
    ev = lambda start, end, text: mapping.Evidence(start, end, text)
    good = outcome_card(mapping, 2)
    first = good.card.items[0]

    def with_a(e):
        return mapping.MappingOutcome(mapping.Card(IDEA, (mapping.MappingItem("x", "y", e, first.b_evidence), good.card.items[1]), DIFF), None, 0)
    q = PARA_A["quote"]
    return {
        "text-not-the-quote-slice": with_a(ev(first.a_evidence.start, first.a_evidence.end, "다른 글")),
        "outside-the-quote": with_a(ev(len(q.encode("utf-16-le")) // 2 - 2, len(q.encode("utf-16-le")) // 2 + 3, "끝글자글자글")),
        "a-line-break": with_a(ev(0, q.index("\n") + 1, q[:q.index("\n") + 1])),
        "empty-range": with_a(ev(5, 5, "")),
        "negative": with_a(ev(-1, 3, "x")),
    }


@pytest.mark.parametrize("case", ["text-not-the-quote-slice", "outside-the-quote", "a-line-break", "empty-range", "negative"])
def test_mapping_evidence_that_is_not_one_line_of_the_paragraph_is_502(analogy_modules, case):
    mapping, _ = analogy_modules
    out = bad_evidence_cases(mapping)[case]
    mapping.write_card = lambda complete, a, b: out
    with TestClient(make(map=FakeLLM())) as c:
        r = post(c, PATHS[MAP], map_req())
    assert r.status_code == 502 and err(r) == "INVALID_MODEL_OUTPUT"


def test_mapping_an_unknown_none_reason_or_too_many_dropped_is_502(analogy_modules):
    mapping, _ = analogy_modules
    for out in (mapping.MappingOutcome(None, "whatever", 0), mapping.MappingOutcome(None, None, 0), mapping.MappingOutcome(None, "declined", 11)):
        mapping.write_card = lambda complete, a, b, out=out: out
        with TestClient(make(map=FakeLLM())) as c:
            r = post(c, PATHS[MAP], map_req())
        assert r.status_code == 502 and err(r) == "INVALID_MODEL_OUTPUT"


def test_mapping_unclassified_notes_have_an_empty_topic(analogy_modules):
    mapping, _ = analogy_modules
    seen = {}
    mapping.write_card = lambda complete, a, b: (seen.update(a=a, b=b), mapping.MappingOutcome(None, "declined", 0))[1]
    req = map_req(documents=[note(NOTE_A, BODY_A, "이더넷", None, "미분류"), DOC_B])
    with TestClient(make(map=FakeLLM())) as c:
        assert post(c, PATHS[MAP], req).status_code == 200
    assert (seen["a"].topic, seen["b"].topic) == ("", "운영체제")


def pair_edits():
    """대응 작성과 검사가 함께 받는 documents · a · b 검사. (edit, status, code)"""
    return [
        (lambda b: b["a"].update(noteId=NOTE_B), 422, "INVALID_REFERENCE"),                                          # a 는 context.noteId 의 문단이어야 한다
        (lambda b: b["b"].update(noteId=NOTE_A), 422, "INVALID_REFERENCE"),                                          # a 와 b 가 같은 노트
        (lambda b: b["context"].update(noteId=NOTE_B), 422, "INVALID_REFERENCE"),
        (lambda b: b["documents"].__setitem__(1, note("5d5dd4b4-0000-4000-8000-000000000000", BODY_B, "다른", TOPIC_B, "운영체제")), 422, "INVALID_REFERENCE"),   # b 의 노트가 없다
        (lambda b: b["documents"].__setitem__(1, dict(b["documents"][0])), 422, "INVALID_REFERENCE"),                 # 같은 노트 두 번
        (lambda b: b["documents"][0].update(bodySha256="0" * 64), 422, "INVALID_REFERENCE"),
        (lambda b: b["context"].update(noteVersion=8), 422, "INVALID_REFERENCE"),
        (lambda b: b["a"].update(noteVersion=8), 422, "INVALID_REFERENCE"),
        (lambda b: b["b"].update(bodySha256="1" * 64), 422, "INVALID_REFERENCE"),
        (lambda b: b["a"].update(quote=b["a"]["quote"][:-1] + "!"), 422, "INVALID_SPAN"),
        (lambda b: b["a"].update(endOffset=b["a"]["endOffset"] + 1), 422, "INVALID_SPAN"),
        (lambda b: b["b"].update(startOffset=b["b"]["startOffset"] + 1), 422, "INVALID_SPAN"),
        (lambda b: b["a"].update(startOffset=99999, endOffset=100000), 422, "INVALID_SPAN"),
        (lambda b: b["a"].update(startOffset=12, endOffset=13, quote="x"), 422, "INVALID_SPAN"),
        (lambda b: b["documents"].pop(), 400, "VALIDATION_FAILED"),
        (lambda b: b.pop("a"), 400, "VALIDATION_FAILED"),
        (lambda b: b["a"].update(quote=""), 400, "VALIDATION_FAILED"),
        (lambda b: b["a"].update(headingPath=["가"] * 7), 413, "INPUT_TOO_LARGE"),
    ]


@pytest.mark.parametrize("edit, status, code", pair_edits())
def test_mapping_rejects_bad_pairs(analogy_modules, edit, status, code):
    mapping, _ = analogy_modules
    called = []
    mapping.write_card = lambda complete, a, b: called.append(1)
    body = json.loads(json.dumps(map_req()))
    edit(body)
    with TestClient(make(map=FakeLLM())) as c:
        r = post(c, PATHS[MAP], body)
    assert r.status_code == status and err(r) == code and not called


def test_mapping_a_surrogate_half_in_the_offsets_is_invalid_span(analogy_modules):
    mapping, _ = analogy_modules
    mapping.write_card = lambda complete, a, b: None
    body = json.loads(json.dumps(map_req()))
    emoji_at = BODY_A.index("😀")
    pos = len(BODY_A[:emoji_at].encode("utf-16-le")) // 2
    body["a"].update(startOffset=pos + 1, endOffset=pos + 4, quote="x")                 # 이모지의 뒤쪽 절반에서 시작한다
    with TestClient(make(map=FakeLLM())) as c:
        r = post(c, PATHS[MAP], body)
    assert r.status_code == 422 and err(r) == "INVALID_SPAN" and r.json()["error"]["details"] == [{"field": "a", "reason": "surrogate_boundary"}]


# ======================================================================== 검사

def verify_outcome(verify, overall="pass", items=("pass", "pass", "pass"), idea="pass", diff="pass", **reasons):
    return verify.VerifyOutcome(overall, idea, diff, tuple(items), **reasons) if reasons else verify.VerifyOutcome(overall, idea, diff, tuple(items))


def test_verify_maps_the_verdicts_to_the_cards_item_refs(analogy_modules):
    mapping, verify = analogy_modules
    seen = {}

    def verify_card(complete, a, b, card):
        seen.update(a=a, b=b, card=card, text=complete("검사 프롬프트"))
        return verify_outcome(verify, "fail", ("pass", "fail", "uncertain"))

    verify.verify_card = verify_card
    llm = FakeLLM("검사 글", model="checker-model", tokens=(900, 80))
    with TestClient(make(verify=llm)) as c:
        r = post(c, PATHS[VERIFY], verify_req())
    assert r.status_code == 200, r.text
    d = r.json()
    assert (d["overall"], d["ideaVerdict"]["outcome"], d["differenceVerdict"]["outcome"]) == ("fail", "pass", "pass")
    assert [(v["itemRef"], v["outcome"]) for v in d["itemVerdicts"]] == [("m-1", "pass"), ("m-2", "fail"), ("m-3", "uncertain")]
    assert all(v["reason"] for v in d["itemVerdicts"] + [d["ideaVerdict"], d["differenceVerdict"]])
    assert d["usage"] == {"inputTokens": 900, "outputTokens": 80} and d["context"] == CONTEXT
    assert (d["meta"]["profileVersion"], d["meta"]["model"], d["meta"]["promptVersion"]) == (VERIFY, "checker-model", VERIFY)
    card = seen["card"]
    assert card.idea == IDEA and card.difference == DIFF and seen["text"] == "검사 글" and len(card.items) == 3
    for it, at, bt in zip(card.items, A_TEXTS, B_TEXTS):
        assert (it.a_evidence.text, it.b_evidence.text) == (at, bt)
        assert PARA_A["quote"].encode("utf-16-le")[2 * it.a_evidence.start:2 * it.a_evidence.end].decode("utf-16-le") == at        # 문단 quote 안의 위치다
        assert PARA_B["quote"].encode("utf-16-le")[2 * it.b_evidence.start:2 * it.b_evidence.end].decode("utf-16-le") == bt
    assert (seen["a"].topic, seen["b"].topic, seen["a"].quote) == ("네트워크", "운영체제", PARA_A["quote"])


def test_verify_carries_the_reasons_the_check_step_gives(analogy_modules):
    _, verify = analogy_modules
    out = verify_outcome(verify, "pass", idea_reason="발상이 같다", difference_reason="차이가 적혀 있다", item_reasons=("가", "나", "다"))
    verify.verify_card = lambda complete, a, b, card: out
    with TestClient(make(verify=FakeLLM())) as c:
        d = post(c, PATHS[VERIFY], verify_req()).json()
    assert d["ideaVerdict"]["reason"] == "발상이 같다" and d["differenceVerdict"]["reason"] == "차이가 적혀 있다" and [v["reason"] for v in d["itemVerdicts"]] == ["가", "나", "다"]


def test_verify_two_items_are_enough(analogy_modules):
    _, verify = analogy_modules
    verify.verify_card = lambda complete, a, b, card: verify_outcome(verify, "pass", ("pass", "pass"))
    with TestClient(make(verify=FakeLLM())) as c:
        r = post(c, PATHS[VERIFY], verify_req(card=sample_card(2)))
    assert r.status_code == 200 and len(r.json()["itemVerdicts"]) == 2


@pytest.mark.parametrize("overall, idea, diff, items, expected", [
    ("pass", "pass", "pass", ("pass", "pass", "pass"), "pass"),
    ("fail", "fail", "pass", ("pass", "pass", "pass"), "fail"),
    ("fail", "pass", "pass", ("pass", "fail", "uncertain"), "fail"),
    ("uncertain", "pass", "uncertain", ("pass", "pass", "pass"), "uncertain"),
    ("uncertain", "pass", "pass", ("pass", "uncertain", "pass"), "uncertain"),
])
def test_verify_overall_follows_the_contract_rule(analogy_modules, overall, idea, diff, items, expected):
    _, verify = analogy_modules
    verify.verify_card = lambda complete, a, b, card: verify_outcome(verify, overall, items, idea, diff)
    with TestClient(make(verify=FakeLLM())) as c:
        r = post(c, PATHS[VERIFY], verify_req())
    assert r.status_code == 200 and r.json()["overall"] == expected


@pytest.mark.parametrize("out_args", [
    dict(overall="pass", items=("pass", "fail", "pass")),                       # 하나가 fail 인데 overall 이 pass
    dict(overall="fail", items=("pass", "pass", "pass")),                       # 모두 pass 인데 overall 이 fail
    dict(overall="maybe"), dict(idea="좋음"), dict(items=("pass", "pass")),      # 항목 수가 카드와 다르다
    dict(items=("pass", "pass", "pass", "pass")), dict(items=("pass", "pass", "yes")),
])
def test_verify_an_inconsistent_or_unknown_verdict_is_502(analogy_modules, out_args):
    _, verify = analogy_modules
    verify.verify_card = lambda complete, a, b, card: verify_outcome(verify, **out_args)
    with TestClient(make(verify=FakeLLM())) as c:
        r = post(c, PATHS[VERIFY], verify_req())
    assert r.status_code == 502 and err(r) == "INVALID_MODEL_OUTPUT"


def test_verify_a_broken_model_output_is_502_and_provider_errors_pass_through(analogy_modules):
    _, verify = analogy_modules

    def broken(complete, a, b, card):
        raise ValueError("깨짐")

    verify.verify_card = broken
    with TestClient(make(verify=FakeLLM())) as c:
        assert err(post(c, PATHS[VERIFY], verify_req())) == "INVALID_MODEL_OUTPUT"
    verify.verify_card = lambda complete, a, b, card: complete("p")
    with TestClient(make(verify=FakeLLM(LLMError("timeout")))) as c:
        assert post(c, PATHS[VERIFY], verify_req()).status_code == 504


def test_verify_with_the_same_model_as_the_writer_is_422_before_any_call(analogy_modules):
    _, verify = analogy_modules
    called = []
    verify.verify_card = lambda complete, a, b, card: called.append(1)
    llm = FakeLLM(model="writer-model")                                               # 대응을 쓴 모델과 같다
    with TestClient(make(verify=llm)) as c:
        r = post(c, PATHS[VERIFY], verify_req())
        assert r.status_code == 422 and err(r) == "UNSUPPORTED_PROFILE" and r.json()["error"]["details"] == [{"field": "generationProvenance.0", "reason": "invalid"}]
        other_prompt_only = {**STAMP, "promptVersion": "something-else"}              # prompt 만 다른 것으로는 부족하다
        assert post(c, PATHS[VERIFY], verify_req(generationProvenance=[other_prompt_only])).status_code == 422
        one_of_several = [{**STAMP, "model": "another"}, dict(STAMP)]                  # 어느 model 과도 달라야 한다
        assert post(c, PATHS[VERIFY], verify_req(generationProvenance=one_of_several)).status_code == 422
    assert not called and not llm.prompts


def test_verify_with_a_different_model_passes_the_independence_check(analogy_modules):
    _, verify = analogy_modules
    verify.verify_card = lambda complete, a, b, card: verify_outcome(verify)
    with TestClient(make(verify=FakeLLM(model="checker-model"))) as c:
        assert post(c, PATHS[VERIFY], verify_req()).status_code == 200


def test_verify_the_independence_is_checked_again_against_the_model_id_the_provider_reported(analogy_modules):
    _, verify = analogy_modules

    class Reports(FakeLLM):
        def complete(self, prompt):
            c = super().complete(prompt)
            return Completion(c.text, c.input_tokens, c.output_tokens, "writer-model")      # 설정은 checker-model 인데 제공자가 알려 준 id 가 같다

    verify.verify_card = lambda complete, a, b, card: (complete("p"), verify_outcome(verify))[1]
    with TestClient(make(verify=Reports(model="checker-model"))) as c:
        r = post(c, PATHS[VERIFY], verify_req())
    assert r.status_code == 422 and err(r) == "UNSUPPORTED_PROFILE"


def evidence_edits():
    def item(b, i=0):
        return b["card"]["items"][i]
    return [
        (lambda b: item(b)["aEvidence"].update(noteId=NOTE_B), 422, "INVALID_REFERENCE"),
        (lambda b: item(b)["bEvidence"].update(noteVersion=9), 422, "INVALID_REFERENCE"),
        (lambda b: item(b)["aEvidence"].update(bodySha256="2" * 64), 422, "INVALID_REFERENCE"),
        (lambda b: item(b)["aEvidence"].update(startOffset=0, endOffset=3, quote=BODY_A[:3]), 422, "INVALID_SPAN"),          # 문단 구간 밖
        (lambda b: item(b)["aEvidence"].update(quote=item(b)["aEvidence"]["quote"][:-1] + "!"), 422, "INVALID_SPAN"),
        (lambda b: item(b)["bEvidence"].update(endOffset=PARA_B["endOffset"] + 1), 422, "INVALID_SPAN"),
        (lambda b: item(b)["aEvidence"].update(startOffset=PARA_A["startOffset"], endOffset=PARA_A["startOffset"] + 25, quote=PARA_A["quote"][:25]), 422, "INVALID_SPAN"),   # 줄바꿈 포함
        (lambda b: item(b, 1).update(itemRef=item(b, 0)["itemRef"]), 422, "INVALID_REFERENCE"),                                # itemRef 중복
        (lambda b: item(b).update(itemRef="Bad Ref"), 400, "VALIDATION_FAILED"),
        (lambda b: b["card"].update(items=[b["card"]["items"][0]]), 400, "VALIDATION_FAILED"),                                 # 항목 1개
        (lambda b: b["card"].update(items=b["card"]["items"] + [dict(b["card"]["items"][0], itemRef="m-4")]), 413, "INPUT_TOO_LARGE"),   # 항목 4개
        (lambda b: b["card"].update(idea="가" * 301), 413, "INPUT_TOO_LARGE"),
        (lambda b: b["card"].update(difference="가" * 501), 413, "INPUT_TOO_LARGE"),
        (lambda b: b.update(generationProvenance=[]), 400, "VALIDATION_FAILED"),
        (lambda b: b.update(generationProvenance=[dict(STAMP)] * 9), 413, "INPUT_TOO_LARGE"),
        (lambda b: b["generationProvenance"][0].update(schemaVersion="2.0"), 400, "VALIDATION_FAILED"),
        (lambda b: b.pop("card"), 400, "VALIDATION_FAILED"),
    ]


@pytest.mark.parametrize("edit, status, code", evidence_edits() + pair_edits())
def test_verify_rejects_bad_requests(analogy_modules, edit, status, code):
    _, verify = analogy_modules
    called = []
    verify.verify_card = lambda complete, a, b, card: called.append(1)
    body = json.loads(json.dumps(verify_req()))
    edit(body)
    with TestClient(make(verify=FakeLLM(model="checker-model"))) as c:
        r = post(c, PATHS[VERIFY], body)
    assert r.status_code == status and err(r) == code and not called


# ======================================================================== 제공자의 시간 초과

class RaisingClient:
    """제공자 SDK client 자리에 넣는 가짜: 어느 호출이든 정해 둔 예외를 던진다 (messages.create · responses.create · models.generate_content)."""

    def __init__(self, exc):
        self.exc, self.calls = exc, 0

    def __getattr__(self, name):
        if name in ("messages", "responses", "models"):
            return self
        if name in ("create", "generate_content"):
            return self._raise
        raise AttributeError(name)

    def _raise(self, **kw):
        self.calls += 1
        raise self.exc


def provider_timeouts():
    import anthropic
    import httpx
    import openai
    from google.genai import errors
    req = httpx.Request("POST", "https://x")
    deadline = {"error": {"code": 504, "message": "Deadline expired before operation could complete.", "status": "DEADLINE_EXCEEDED"}}
    return [("google", errors.ServerError(504, deadline)), ("google", httpx.ReadTimeout("t")),
            ("openai", openai.APITimeoutError(request=req)), ("anthropic", anthropic.APITimeoutError(request=req))]


@pytest.mark.parametrize("provider, exc", provider_timeouts(), ids=lambda v: v if isinstance(v, str) else type(v).__name__)
@pytest.mark.parametrize("stage", [HYPOTHESES, RANK, MAP, VERIFY])
def test_a_provider_timeout_is_504_model_timeout_on_every_llm_stage(stage, provider, exc):
    """제공자가 제한 시간을 넘긴 것은 502 MODEL_PROVIDER_ERROR 가 아니라 계약의 504 MODEL_TIMEOUT 이다 (google SDK 는 이를 504 DEADLINE_EXCEEDED 로 올린다)."""
    from app.services.analogy.client import AnalogyLLM
    from app.services.llm import LLMConfig
    client = RaisingClient(exc)
    llm = AnalogyLLM(LLMConfig(provider, "slow-model"), client=client)
    role = {HYPOTHESES: "hypotheses", RANK: "rank", MAP: "map", VERIFY: "verify"}[stage]
    payload = {HYPOTHESES: hypotheses_req(2), RANK: rank_req(2), MAP: map_req(), VERIFY: verify_req()}[stage]
    with TestClient(make(**{role: llm})) as c:
        r = post(c, PATHS[stage], payload)
    assert r.status_code == 504 and err(r) == "MODEL_TIMEOUT" and r.json()["error"]["retryable"] is True, r.text
    assert client.calls == (2 if stage in (HYPOTHESES, RANK) else 1)                      # 다시 부르지 않는다


# ======================================================================== 기타

def test_a_request_is_429_when_no_slot_is_free_and_the_error_never_carries_the_note():
    app = create_app(Settings(service_token=TOKEN, concept_idf=Path("none.json"), analogy_llm=True, max_inflight=1))
    with TestClient(app) as c:
        import asyncio
        asyncio.run(app.state.inflight.acquire())
        r = post(c, PATHS[SEGMENT], segment_req())
    assert r.status_code == 429 and err(r) == "AI_BUSY" and r.json()["error"]["retryable"] is True
    assert "이더넷" not in r.text and BODY_A not in r.text


def test_the_note_text_and_model_text_are_not_logged(caplog):
    import logging
    llm = FakeLLM(GEN_ANSWER)
    with caplog.at_level(logging.DEBUG):
        with TestClient(make(hypotheses=llm)) as c:
            post(c, PATHS[HYPOTHESES], hypotheses_req(2))
            post(c, PATHS[SEGMENT], segment_req())
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "Round Robin 은 time quantum" not in text and "프레임 길이" not in text and "문단 0" not in text
