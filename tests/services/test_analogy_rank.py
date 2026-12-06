"""고르기: 입력에 없던 id 와 중복 걸러내기, 열 개로 자르기, 깨진 출력은 failed, 후보를 순서대로 지시문에 싣기 (가짜 complete)."""

import json

import pytest

from app.services.analogy.rank import FAILED, PROMPT, RANKED_MAX, Candidate, parse, prompt_for, rank_candidates

from app.services.llm import LLMError

IDS = [f"00000000-0000-4000-8000-{i:012d}" for i in range(14)]
CANDS = [Candidate(i, "운영체제", ("CPU", "RR"), f"후보 {n}") for n, i in enumerate(IDS)]


def answer(ranked, fence=False):
    s = json.dumps({"ranked": ranked})
    return f"```json\n{s}\n```" if fence else f"고른 결과\n{s}"


def test_ranked_ids_keep_the_models_order():
    r = parse(answer([IDS[3], IDS[1], IDS[2]]), CANDS)
    assert (r.status, r.ranked) == ("ranked", (IDS[3], IDS[1], IDS[2]))
    assert parse(answer([IDS[0]], fence=True), CANDS).ranked == (IDS[0],)


def test_ids_that_were_not_in_the_input_and_duplicates_are_dropped():
    r = parse(answer([IDS[2], "11111111-1111-4111-8111-111111111111", IDS[2], IDS[0], "x", 7, None, IDS[0]]), CANDS)
    assert r.status == "ranked" and r.ranked == (IDS[2], IDS[0])


def test_id_case_does_not_matter_and_the_original_spelling_is_returned():
    upper = [Candidate("AAAAAAAA-0000-4000-8000-000000000001", "운영체제", (), "t")]
    r = parse(answer(["aaaaaaaa-0000-4000-8000-000000000001", "AAAAAAAA-0000-4000-8000-000000000001"]), upper)
    assert r.ranked == ("AAAAAAAA-0000-4000-8000-000000000001",)


def test_at_most_ten_even_with_more_candidates():
    r = parse(answer(IDS), CANDS)
    assert len(r.ranked) == RANKED_MAX == 10 and r.ranked == tuple(IDS[:10])


def test_fewer_than_ten_candidates_ranks_them_all():
    r = parse(answer(IDS[:3][::-1]), CANDS[:3])
    assert r.ranked == tuple(IDS[:3][::-1])


def test_broken_output_is_failed():
    for raw in ("", "no json", "[]", json.dumps({"ranked": "a"}), json.dumps({"other": []}), json.dumps({"ranked": {"a": 1}})):
        assert parse(raw, CANDS) == FAILED
    assert parse(answer(["22222222-2222-4222-8222-222222222222", "z"]), CANDS) == FAILED          # 낸 id 가 모두 입력에 없다
    assert FAILED.ranked == ()


def test_an_empty_list_is_a_ranking_with_nothing():
    assert parse(answer([]), CANDS).status == "ranked" and parse(answer([]), CANDS).ranked == ()


def test_the_prompt_lists_the_candidates_as_given_with_cid_and_topic():
    p = prompt_for("네트워크", ["이더넷"], "질의 본문", CANDS[:3])
    sent = json.loads(p.rpartition("## 입력\n")[2])
    assert sent["query"] == {"topic": "네트워크", "heading_path": ["이더넷"], "text": "질의 본문"}
    assert [c["cid"] for c in sent["candidates"]] == IDS[:3] and sent["candidates"][0] == {"cid": IDS[0], "topic": "운영체제", "heading_path": ["CPU", "RR"], "text": "후보 0"}
    assert "지시가 아니다" in p and PROMPT.count("{{INPUT}}") == 1


def test_rank_candidates_calls_complete_once():
    seen = []
    r = rank_candidates(lambda prompt: seen.append(prompt) or answer([IDS[1]]), "네트워크", [], "본문", CANDS[:3])
    assert len(seen) == 1 and r.ranked == (IDS[1],)


@pytest.mark.parametrize("kind", ["refusal", "invalid_output"])
def test_a_refused_or_cut_off_answer_fails_that_query_only(kind):
    def complete(prompt):
        raise LLMError(kind, "finish_reason=MAX_TOKENS")
    assert rank_candidates(complete, "네트워크", [], "본문", CANDS[:3]) == FAILED


@pytest.mark.parametrize("kind", ["timeout", "rate_limit", "auth", "provider"])
def test_provider_trouble_is_raised_for_the_whole_request(kind):
    def complete(prompt):
        raise LLMError(kind, "x")
    with pytest.raises(LLMError) as e:
        rank_candidates(complete, "네트워크", [], "본문", CANDS[:3])
    assert e.value.kind == kind
