"""연결형 카드를 운영에서 켜는 선택 flag: manifest 검증(기존 manifest 는 그대로 통과)과 host_driver 의 환경 변수."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "deploy/gcp"))
from manifest import LINK_ROLES, OPTIONAL_FLAGS, OPTIONAL_ROLES, validate
from test_analogy_flag import with_analogy
from test_host_materials import material_driver, tls  # noqa: F401  (tls 는 fixture)
from test_release import manifest, with_chat

STAGES = ("link_screen", "link_generate", "link_check")
MODELS = {"link_screen": "synthetic-screen-1", "link_generate": "synthetic-writer-1", "link_check": "synthetic-checker-1"}


def with_links(m, flag=True, models=None, effort="medium", roles=STAGES):
    models = models or MODELS
    for role in roles:
        m["provider"]["models"][role], m["provider"]["efforts"][role] = models[role], effort
    if flag is not None:
        m["flags"]["link_cards"] = flag
    return m


def test_the_new_roles_and_flag_are_optional_and_old_manifests_stay_valid():
    assert LINK_ROLES == set(STAGES) and LINK_ROLES <= OPTIONAL_ROLES and "link_cards" in OPTIONAL_FLAGS
    assert validate(manifest())
    assert validate(with_analogy(with_chat(manifest())))


def test_a_manifest_can_pin_the_three_stage_models_and_turn_the_feature_on_or_leave_it_off():
    assert validate(with_links(manifest()))                                       # 켠다
    assert validate(with_links(manifest(), flag=False))                           # 모델은 고정해 두고 끈다 (운영 시작값)
    assert validate(with_links(manifest(), flag=None))                            # flag 를 안 적으면 끈다 (host_driver 가 AI_LINK_CARDS_LLM=0 을 명시)
    assert validate(with_links(with_analogy(with_chat(manifest())), flag=False))  # 운영과 같은 꼴: 다른 선택 기능은 켜고 이것만 끈다


@pytest.mark.parametrize("change", [
    lambda m: m["flags"].update(link_cards=True),                                                  # 켜려면 세 단계의 모델·effort 가 있어야 한다
    lambda m: with_links(m, roles=STAGES[:2]),                                                     # 확인 모델이 없다
    lambda m: with_links(m, roles=STAGES[1:]),                                                     # 선별 모델이 없다
    lambda m: m["provider"]["models"].update(link_screen="synthetic-screen-1"),                    # 모델만 있고 effort 가 없다
    lambda m: with_links(m, models={r: "same-model-1" for r in STAGES}),                           # 확인 모델이 생성 모델과 같다
    lambda m: with_links(m).update(flags={**m["flags"], "link_cards": 1}),                         # bool 이 아니다
    lambda m: with_links(m, effort="max"),                                                         # 정해진 effort 가 아니다
    lambda m: with_links(m).update(flags={**m["flags"], "link_generate": True}),                   # 모르는 flag
    lambda m: with_links(m)["provider"].update(name="openai"),                                     # 카드 생성은 Anthropic 웹 검색을 쓴다
])
def test_link_card_options_do_not_loosen_the_manifest(change):
    m = manifest()
    change(m)
    with pytest.raises(ValueError):
        validate(m)


def test_checks_that_only_matter_when_on_do_not_block_a_switched_off_feature():
    assert validate(with_links(manifest(), flag=False, models={r: "same-model-1" for r in STAGES}))
    off = with_links(manifest(), flag=False)
    off["provider"]["name"] = "openai"
    assert validate(off)


def drive(tmp_path, monkeypatch, tls, edit):
    driver, m = material_driver(tmp_path, monkeypatch, tls)
    tmp_path.mkdir(exist_ok=True)
    driver.prepare(edit(m))
    return json.loads((tmp_path / "releases/r2/compose.json").read_bytes())["services"]["ai"]["environment"]


def test_link_cards_are_off_unless_the_manifest_turns_them_on(tmp_path, monkeypatch, tls):
    off = drive(tmp_path / "off", monkeypatch, tls, lambda m: m)
    pinned_off = drive(tmp_path / "pinned-off", monkeypatch, tls, lambda m: with_links(m, flag=False))
    on = drive(tmp_path / "on", monkeypatch, tls, lambda m: with_links(m))
    assert off["AI_LINK_CARDS_LLM"] == "0" and not [k for k in off if k.startswith("AI_LINK_") and k != "AI_LINK_CARDS_LLM"]
    assert pinned_off["AI_LINK_CARDS_LLM"] == "0"
    assert on["AI_LINK_CARDS_LLM"] == "1"
    for role in STAGES:
        name = role.upper()
        assert on[f"AI_{name}_LLM_MODEL"] == MODELS[role] and on[f"AI_{name}_LLM_EFFORT"] == "medium" and on[f"AI_{name}_LLM_PROVIDER"] == "anthropic"
    assert on["AI_LINK_SCREEN_LLM_MODEL"] == "synthetic-screen-1" and on["AI_LINK_CHECK_LLM_MODEL"] == "synthetic-checker-1"
    for other in ("AI_CHAT_LLM", "AI_EXTERNAL_LLM", "AI_CONCEPTS_LLM", "AI_ANALOGY_LLM"):   # 다른 선택 기능은 그대로 꺼져 있다
        assert off[other] == on[other] == "0"
    assert {k: v for k, v in on.items() if not k.startswith("AI_LINK_")} == {k: v for k, v in off.items() if not k.startswith("AI_LINK_")}
