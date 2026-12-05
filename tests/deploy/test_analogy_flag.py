"""비슷한 개념 추천을 운영에서 켜는 선택 flag: manifest 검증(기존 manifest 는 그대로 통과)과 host_driver 의 환경 변수."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "deploy/gcp"))
from manifest import ANALOGY_ROLES, OPTIONAL_FLAGS, OPTIONAL_ROLES, validate
from test_host_materials import material_driver, tls  # noqa: F401  (tls 는 fixture)
from test_release import manifest, with_chat, with_role

STAGES = ("analogy_hypotheses", "analogy_rank", "analogy_map", "analogy_verify")


def with_analogy(m, flag=True, models=None, effort="medium", roles=STAGES):
    models = models or {"analogy_hypotheses": "synthetic-gen-1", "analogy_rank": "synthetic-rank-1", "analogy_map": "synthetic-writer-1", "analogy_verify": "synthetic-checker-1"}
    for role in roles:
        m["provider"]["models"][role], m["provider"]["efforts"][role] = models[role], effort
    if flag is not None:
        m["flags"]["analogy"] = flag
    return m


def test_the_existing_roles_and_flags_are_unchanged_and_the_new_ones_are_optional():
    assert {"chat", "external", "concepts"} < OPTIONAL_ROLES and {"chat", "external", "concepts"} < OPTIONAL_FLAGS
    assert ANALOGY_ROLES == set(STAGES) and ANALOGY_ROLES <= OPTIONAL_ROLES and "analogy" in OPTIONAL_FLAGS
    assert validate(manifest())                                                   # 기존 manifest 는 그대로 유효하다
    assert validate(with_chat(manifest())) and validate(with_role(manifest(), "external"))


def test_a_manifest_can_pin_the_four_stage_models_and_turn_the_feature_on_or_leave_it_off():
    assert validate(with_analogy(manifest()))                                     # 켠다
    assert validate(with_analogy(manifest(), flag=False))                         # 모델은 고정해 두고 끈다
    assert validate(with_analogy(manifest(), flag=None))                          # flag 를 안 적으면 끈다 (host_driver 가 AI_ANALOGY_LLM=0 을 명시)
    assert validate(with_analogy(with_chat(manifest())))                          # 다른 선택 기능과 함께


@pytest.mark.parametrize("change", [
    lambda m: m["flags"].update(analogy=True),                                                                       # 켜려면 네 단계의 모델·effort 가 있어야 한다
    lambda m: with_analogy(m, roles=STAGES[:3]),                                                                     # 검사 모델이 없다
    lambda m: with_analogy(m, roles=STAGES[1:]),                                                                     # 가상 대응 모델이 없다
    lambda m: m["provider"]["models"].update(analogy_map="synthetic-writer-1"),                                      # 모델만 있고 effort 가 없다
    lambda m: with_analogy(m, models={r: "same-model-1" for r in STAGES}),                                           # 검사 모델이 대응 작성 모델과 같다
    lambda m: with_analogy(m).update(flags={**m["flags"], "analogy": "true"}),                                       # bool 이 아니다
    lambda m: with_analogy(m, effort="max"),                                                                         # 정해진 effort 가 아니다
    lambda m: with_analogy(m).update(flags={**m["flags"], "analogy_map": True}),                                     # 모르는 flag
])
def test_analogy_options_do_not_loosen_the_manifest(change):
    m = manifest()
    change(m)
    with pytest.raises(ValueError):
        validate(m)


def test_the_same_model_for_the_writer_and_the_checker_is_allowed_while_the_feature_is_off():
    same = {r: "same-model-1" for r in STAGES}
    assert validate(with_analogy(manifest(), flag=False, models=same))


def drive(tmp_path, monkeypatch, tls, edit):
    driver, m = material_driver(tmp_path, monkeypatch, tls)
    tmp_path.mkdir(exist_ok=True)
    driver.prepare(edit(m))
    return json.loads((tmp_path / "releases/r2/compose.json").read_bytes())["services"]["ai"]["environment"]


def test_analogy_is_off_unless_the_manifest_turns_it_on(tmp_path, monkeypatch, tls):
    off = drive(tmp_path / "off", monkeypatch, tls, lambda m: m)
    pinned_off = drive(tmp_path / "pinned-off", monkeypatch, tls, lambda m: with_analogy(m, flag=False))
    on = drive(tmp_path / "on", monkeypatch, tls, lambda m: with_analogy(m))
    assert off["AI_ANALOGY_LLM"] == "0" and not [k for k in off if k.startswith("AI_ANALOGY_") and k != "AI_ANALOGY_LLM"]
    assert pinned_off["AI_ANALOGY_LLM"] == "0"
    assert on["AI_ANALOGY_LLM"] == "1"
    for role, model in (("HYPOTHESES", "synthetic-gen-1"), ("RANK", "synthetic-rank-1"), ("MAP", "synthetic-writer-1"), ("VERIFY", "synthetic-checker-1")):
        assert on[f"AI_ANALOGY_{role}_LLM_MODEL"] == model and on[f"AI_ANALOGY_{role}_LLM_EFFORT"] == "medium" and on[f"AI_ANALOGY_{role}_LLM_PROVIDER"] == "anthropic"
    for other in ("AI_CHAT_LLM", "AI_EXTERNAL_LLM", "AI_CONCEPTS_LLM"):                 # 다른 선택 기능은 그대로 꺼져 있다
        assert off[other] == on[other] == "0"
    assert {k: v for k, v in on.items() if not k.startswith("AI_ANALOGY_")} == {k: v for k, v in off.items() if not k.startswith("AI_ANALOGY_")}
