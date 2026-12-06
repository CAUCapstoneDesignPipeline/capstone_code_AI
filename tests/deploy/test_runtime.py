import hashlib
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

from fastapi.testclient import TestClient


def test_production_runtime_disables_private_response_caches_and_dev(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_SERVICE_TOKEN", "synthetic-runtime-token")
    monkeypatch.setenv("AI_CONCEPT_IDF", str(tmp_path / "missing-idf.json"))
    monkeypatch.setenv("AI_RELATION_LLM", "0")
    monkeypatch.setenv("AI_EXPLAIN_LLM", "0")
    monkeypatch.setenv("AI_VERIFY_LLM", "0")
    monkeypatch.setenv("AI_DEV_UI", "1")
    monkeypatch.setenv("AI_EMBEDDING_PROFILES", "")
    monkeypatch.setenv("AI_DRAIN_FILE", str(tmp_path / "drain"))
    from app.gcp_runtime import production_app
    app = production_app()
    settings = app.state.settings
    assert settings.concept_cache is settings.relation_cache is settings.explain_cache is settings.verify_cache is None
    assert settings.dev_ui is False
    with TestClient(app) as client:
        assert client.get("/dev/").status_code == 404
        headers={"Authorization":"Bearer synthetic-runtime-token", "X-Request-Id":"7dbe037d-3358-45cb-9f0f-61d24ea10311"}
        assert client.get("/internal/v1/health/live", headers=headers).status_code == 200
        assert client.get("/internal/v1/health/live", headers={**headers,"Authorization":"Bearer wrong-token"}).status_code == 401
        (tmp_path / "drain").touch()
        assert client.post("/internal/v1/facts", json={}).status_code == 503
        assert client.get("/internal/v1/health/ready").status_code == 503
        # Maintenance is still an API error: preserve the caller's correlation ID
        # so a BE retry can match the response to the original request.
        for request_id in [headers["X-Request-Id"], headers["X-Request-Id"].upper()]:
            for method, path in [("POST", "/internal/v1/facts"), ("GET", "/internal/v1/health/ready")]:
                response = client.request(method, path, headers={**headers, "X-Request-Id": request_id})
                assert response.status_code == 503
                assert response.json()["error"]["code"] == "SERVICE_UNAVAILABLE"
                assert response.headers["Retry-After"] == "30"
                assert response.headers["X-Request-Id"] == response.json()["error"]["requestId"] == request_id
        for request_id in ["", "not-a-uuid"]:
            response = client.post("/internal/v1/facts", headers={**headers, "X-Request-Id": request_id})
            generated = response.json()["error"]["requestId"]
            assert response.status_code == 503
            assert response.headers["X-Request-Id"] == generated
            assert generated != request_id
            UUID(generated)
        (tmp_path / "drain").unlink()
        # Still unavailable without IDF, never false-success after drain.
        assert client.get("/internal/v1/health/ready", headers={"Authorization":"Bearer synthetic-runtime-token",
            "X-Request-Id":"7dbe037d-3358-45cb-9f0f-61d24ea10311"}).status_code == 503


# --- 임베딩 요청 기록이 운영 로그에 나오는 좁은 통로 (#56) ---

TOKEN = "synthetic-runtime-token"
STAGE = "332de24b-02f8-5e53-8395-f19b1b89b035"
PROFILE = "embeddings-hash-dev-1"
SECRET = "비밀스러운노트문장"
BODY = {
    "context": {"analysisJobId": "d551b3d2-8825-5ae9-8e0e-96c4f63b5021", "stageExecutionId": STAGE,
                "userId": "c49bdcd3-9f13-5186-93c2-28eccf386140", "noteId": "10f77e94-6b1f-5e82-b8cd-f6847b0e5479",
                "noteVersion": 3, "inputRevision": 4, "graphRevision": 7, "pipelineVersion": "pipeline-fixture-1"},
    "profileVersion": PROFILE, "expectedDimensions": 256, "items": [{"itemId": "concept-a", "text": SECRET}],
}


@pytest.fixture
def runtime_logging(capsys):
    """configure_logging 은 루트 로거와 app.embeddings 를 바꾼다. 테스트가 끝나면 원래대로 돌린다."""
    from app.gcp_runtime import configure_logging
    root, lane = logging.getLogger(), logging.getLogger("app.embeddings")
    saved = (root.handlers[:], root.level, lane.handlers[:], lane.level, lane.propagate)
    configure_logging()
    yield capsys
    root.handlers[:], root.level = saved[0], saved[1]
    lane.handlers[:], lane.level, lane.propagate = saved[2], saved[3], saved[4]


def _embedding_post(client, request_id):
    from app.services.embeddings import HashEmbedder
    client.app.state.embedders[PROFILE] = HashEmbedder(dims=256)
    raw = json.dumps(BODY, ensure_ascii=False).encode()
    return client.post("/internal/v1/embeddings", content=raw, headers={
        "Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "X-Request-Id": request_id,
        "X-Attempt-Id": "7dbe037d-3358-45cb-9f0f-61d24ea10311", "Idempotency-Key": STAGE,
        "X-Input-SHA256": hashlib.sha256(raw).hexdigest()})


def _production_client(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("AI_CONCEPT_IDF", str(tmp_path / "missing-idf.json"))
    monkeypatch.setenv("AI_EMBEDDING_PROFILES", "")
    monkeypatch.setenv("AI_DRAIN_FILE", str(tmp_path / "drain"))
    from app.gcp_runtime import production_app
    return TestClient(production_app())


def test_runtime_prints_embedding_request_line_as_is(runtime_logging, monkeypatch, tmp_path):
    rid = "7dbe037d-3358-45cb-9f0f-61d24ea10311"
    with _production_client(monkeypatch, tmp_path) as client:
        assert _embedding_post(client, rid).status_code == 200
    err = runtime_logging.readouterr().err
    lines = [ln for ln in err.splitlines() if "임베딩 요청" in ln]
    assert len(lines) == 1 and f"request_id={rid} outcome=computed" in lines[0]
    assert re.fullmatch(r"임베딩 요청 request_id=\S+ outcome=computed lock_wait_ms=\d+ compute_ms=\d+ texts=1 tokens=na chars=\d+",
                        lines[0]), lines[0]
    assert "AI runtime diagnostic" not in lines[0] and SECRET not in err


def test_runtime_still_masks_other_loggers(runtime_logging):
    logging.getLogger("app.pipeline").warning("본문 %s 가 섞인 오류", SECRET)
    logging.getLogger("app").error("another %s", SECRET)
    # 같은 이름이라도 기록 형식이 아닌 줄은 통로를 지나지 못한다
    logging.getLogger("app.embeddings").warning("임베딩 요청 request_id=na outcome=computed 그리고 %s", SECRET)
    logging.getLogger("app.embeddings").error("model failed: %s", SECRET, exc_info=False)
    err = runtime_logging.readouterr().err
    assert SECRET not in err and "임베딩 요청" not in err
    assert err.count("AI runtime diagnostic") == 2          # 루트 쪽 두 줄만 고정 문구로 나온다


def test_runtime_request_line_has_only_uuid_request_id(runtime_logging, monkeypatch, tmp_path):
    with _production_client(monkeypatch, tmp_path) as client:
        for bad in ["not-a-uuid", "7dbe037d-3358-45cb-9f0f-61d24ea10311-extra", "<script>x</script>"]:
            assert _embedding_post(client, bad).status_code == 400      # 형식이 틀린 id 는 계산 전에 거절된다
    err = runtime_logging.readouterr().err
    assert "임베딩 요청" not in err and "not-a-uuid" not in err and "script" not in err

    # 미들웨어를 거치지 않고 값이 새어 들어와도 (예: "uuid\n주입") 기록에는 na 로 적고, 통로의 필터도 막는다
    from app.api.v1.embeddings import _log_request
    stat = {"outcome": "computed", "lock_wait_ms": 1, "compute_ms": 2, "tokens": None}
    for evil in ["7dbe037d-3358-45cb-9f0f-61d24ea10311\n주입", "x y=z", None, 7]:
        _log_request(SimpleNamespace(state=SimpleNamespace(request_id=evil)), 1, 5, stat)
    out = runtime_logging.readouterr().err.splitlines()
    assert len(out) == 4 and all(" request_id=na outcome=computed " in ln for ln in out)
    logging.getLogger("app.embeddings").info("임베딩 요청 request_id=a b outcome=computed lock_wait_ms=1 compute_ms=1 texts=1 tokens=na chars=1")
    assert runtime_logging.readouterr().err == ""
