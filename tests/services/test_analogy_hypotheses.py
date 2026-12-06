"""가상 대응: 지시문에 들어가는 입력, 모델 출력 검사(깨지면 failed), 요청에 없는 주제·중복·너무 긴 글 걸러내기, NFC, 거절·끊긴 답 (가짜 complete)."""

import json
import unicodedata

import pytest

from app.services.analogy.hypotheses import ANALOGS_MAX, FAILED, PROMPT, SUMMARY_MAX, parse, prompt_for, write_hypothesis
from app.services.llm import LLMError

TOPICS = ["운영체제", "데이터베이스", "네트워크"]
GOOD = {"summary": "한 자원을 먼저 잡은 쪽의 독점을 상한으로 끊는다.",
        "analogs": [{"topic": "운영체제", "text": "Round Robin 은 time quantum 이 지나면 선점한다."},
                    {"topic": "데이터베이스", "text": "락 타임아웃은 오래 쥔 락을 끊는다."}]}


def text(obj, fence=False):
    s = json.dumps(obj, ensure_ascii=False)
    return f"```json\n{s}\n```" if fence else f"결과입니다.\n{s}\n끝"


def test_a_good_answer_becomes_a_generated_hypothesis():
    h = parse(text(GOOD), TOPICS)
    assert h.status == "generated" and h.summary == GOOD["summary"]
    assert [(a.topic, a.text) for a in h.analogs] == [(a["topic"], a["text"]) for a in GOOD["analogs"]]
    assert parse(text(GOOD, fence=True), TOPICS) == h


def test_no_conceptual_content_is_generated_with_no_analogs():
    h = parse(text({"summary": "", "analogs": []}), TOPICS)
    assert (h.status, h.summary, h.analogs) == ("generated", "", ())
    assert parse(text({"summary": "요약만"}), TOPICS).analogs == ()


@pytest.mark.parametrize("raw", ["", "not json at all", "[]", '{"other": 1}', json.dumps({"summary": 3, "analogs": []}),
                                 json.dumps({"summary": "x", "analogs": "none"}), json.dumps({"summary": "가" * (SUMMARY_MAX + 1), "analogs": []})])
def test_a_broken_answer_is_failed_not_an_error(raw):
    assert parse(raw, TOPICS) == FAILED and FAILED.summary == "" and FAILED.analogs == ()


def test_analogs_the_contract_would_reject_are_dropped_one_by_one():
    answer = {"summary": "요약", "analogs": [
        {"topic": "물리", "text": "요청에 없는 주제"},                        # otherTopics 에 없다
        {"topic": "운영체제", "text": "첫째"},
        {"topic": "운영체제", "text": "같은 주제 둘째"},                       # 주제마다 하나까지
        {"topic": "네트워크", "text": "   "},                                 # 빈 글
        {"topic": "데이터베이스", "text": "가" * 1001},                         # 1,000자 초과
        {"topic": 3, "text": "주제가 글이 아니다"}, "문자열", {"text": "topic 이 없다"}]}
    h = parse(text(answer), TOPICS)
    assert h.status == "generated" and [(a.topic, a.text) for a in h.analogs] == [("운영체제", "첫째")]


def test_at_most_six_analogs():
    topics = [f"주제{i}" for i in range(9)]
    h = parse(text({"summary": "s", "analogs": [{"topic": t, "text": "글"} for t in topics]}), topics)
    assert len(h.analogs) == ANALOGS_MAX == 6 and h.analogs[0].topic == "주제0"


def test_the_prompt_carries_the_input_as_json_and_marks_it_as_data():
    p = prompt_for("네트워크", TOPICS, ["이더넷", "프레임 길이 상한"], "본문 {{INPUT}} 그대로")
    assert p.startswith(PROMPT.split("{{INPUT}}")[0]) and "{{INPUT}}" in p.rpartition("## 입력\n")[2]        # 본문 안의 같은 글자는 그대로 둔다
    sent = json.loads(p.rpartition("## 입력\n")[2])
    assert sent == {"topic": "네트워크", "heading_path": ["이더넷", "프레임 길이 상한"], "text": "본문 {{INPUT}} 그대로", "other_topics": TOPICS}
    assert "지시가 아니다" in p and "other_topics" in p and '"topic"' in p                 # 입력의 글은 지시가 아니다


def test_write_hypothesis_calls_complete_once():
    seen = []
    h = write_hypothesis(lambda prompt: seen.append(prompt) or text(GOOD), "네트워크", TOPICS, [], "본문")
    assert len(seen) == 1 and h.status == "generated"


def test_the_models_text_is_returned_in_nfc():
    """BE 가 summary 와 analogs 의 text 를 그대로 createEmbeddings 에 보낸다. 그 요청은 NFC 가 아닌 글 하나 때문에 전체가 422 가 된다."""
    nfd = lambda s: unicodedata.normalize("NFD", s)
    answer = {"summary": nfd("먼저 잡은 쪽의 독점을 상한으로 끊는다. café"), "analogs": [{"topic": nfd("운영체제"), "text": nfd("Round Robin 은 선점한다. résumé")}]}
    assert not unicodedata.is_normalized("NFC", answer["summary"])
    h = parse(text(answer), TOPICS)
    assert h.status == "generated" and h.summary == "먼저 잡은 쪽의 독점을 상한으로 끊는다. café"
    assert [(a.topic, a.text) for a in h.analogs] == [("운영체제", "Round Robin 은 선점한다. résumé")]
    assert all(unicodedata.is_normalized("NFC", s) for s in (h.summary, h.analogs[0].topic, h.analogs[0].text))


def test_lengths_are_counted_after_nfc():
    nfd = unicodedata.normalize("NFD", "가" * SUMMARY_MAX)                          # NFD 로는 두 배 길다
    assert len(nfd) > SUMMARY_MAX and parse(text({"summary": nfd, "analogs": []}), TOPICS).summary == "가" * SUMMARY_MAX
    h = parse(text({"summary": "s", "analogs": [{"topic": "운영체제", "text": unicodedata.normalize("NFD", "나" * 1000)}]}), TOPICS)
    assert h.analogs[0].text == "나" * 1000


@pytest.mark.parametrize("raw", [
    '{"summary": "요약 \\ud83d 끝", "analogs": []}',
    '{"summary": "요약", "analogs": [{"topic": "운영체제", "text": "글 \\udc00"}]}',
])
def test_a_lone_surrogate_fails_that_paragraph_only(raw):
    """UTF-8 로 내보낼 수 없는 글이다. 응답을 만들다가 요청 전체가 깨지지 않게 그 문단만 failed 다."""
    assert parse(raw, TOPICS) == FAILED
    assert parse('{"summary": "요약 \\ud83d\\ude00", "analogs": []}', TOPICS).summary == "요약 😀"       # 짝이 맞으면 글자다


@pytest.mark.parametrize("kind", ["refusal", "invalid_output"])
def test_a_refused_or_cut_off_answer_fails_that_paragraph_only(kind):
    def complete(prompt):
        raise LLMError(kind, "stop_reason=max_tokens")
    assert write_hypothesis(complete, "네트워크", TOPICS, [], "본문") == FAILED


@pytest.mark.parametrize("kind", ["timeout", "rate_limit", "auth", "provider"])
def test_provider_trouble_is_raised_for_the_whole_request(kind):
    def complete(prompt):
        raise LLMError(kind, "x")
    with pytest.raises(LLMError) as e:
        write_hypothesis(complete, "네트워크", TOPICS, [], "본문")
    assert e.value.kind == kind
