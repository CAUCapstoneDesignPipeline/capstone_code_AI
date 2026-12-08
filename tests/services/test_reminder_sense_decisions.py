"""알림 다른 뜻 판정의 입력 글·질문·확률 읽기 (app/services/reminder/sense.py).

서버가 Decisions 에 보내는 입력 글과 질문이 실험(experiments/reminder/sense_batch.py)이 보낸 것과 글자 그대로 같은지, 실험의 캐시 키가 이 모듈로 옮기기 전과 같은지를 고정한다.
쌍은 모두 지어낸 것이다. 외부 호출은 없다 (가짜 Decisions 클라이언트).
"""

import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from app.services.concepts.judge import DEFAULT_MODEL
from app.services.llm import LLMError
from app.services.reasoning import REASONING_PROFILES
from app.services.reminder import sense as R
from experiments.reminder import items as I
from experiments.reminder import sense as S
from experiments.reminder import sense_batch as B
from fake_decisions import FakeSense

CUR = {"topicName": "데이터베이스", "title": "트랜잭션과 잠금"}


def mark(label, cur_sentence, old_topic, old_title, old_sentence):
    return {"label": label, "current": {"sentence": {"text": cur_sentence}},
            "source": {"topicName": old_topic, "title": old_title, "sentence": {"text": old_sentence}}}


def pair(label, cur_sentence, old_topic, old_title, old_sentence, cur=CUR):
    return R.Pair(label, R.Side(cur["topicName"], cur["title"], cur_sentence), R.Side(old_topic, old_title, old_sentence))


ROWS = [("a", mark("교착 상태", "교착 상태가 생기면\n한쪽 트랜잭션을 되돌린다.", "운영체제", "프로세스 동기화", "교착 상태는 " + "가" * 700)),
        ("b", mark("오류 검출", "오류 검출 뒤에는\r\n동기화 토큰까지 건너뛴다.", "컴퓨터통신", "데이터 링크 계층", "오류 검출은 프레임의\r비트가 바뀌었는지 확인한다."))]


# ---------------------------------------------------------------- 실험과 같은 요청, 같은 캐시 키

def test_the_experiments_request_text_questions_and_cache_keys_are_what_they_were_before_the_move():
    """옮기기 전의 실험 코드로 잰 값이다. 바뀌면 실험의 캐시를 다시 쓰지 못하고 promptVersion 도 올려야 한다."""
    text, questions = B.batch_input(ROWS, CUR), B.batch_questions(ROWS)
    assert hashlib.sha256(json.dumps([text, questions], ensure_ascii=False).encode()).hexdigest() == "f08f9229154bdac5dcf31f17913c7729805b67e8f7725b4f71b67064439193ca"
    assert B.batch_key("gpt-6-luna", text, questions) == "fd955dfd4ac7332cd4f5531bf1e87d73586a601252c2abdc32eb2a66f4bbeb15"
    assert S.cache_key("gpt-6-luna", S.input_text(ROWS[0][1], CUR), S.questions_for("교착 상태")) == \
        "e998f377ccc3bea613553046617731014078cd9e418b066032e3ec0f38cc7c8b"
    assert S.PROMPT_VERSION == R.PROMPT_VERSION == "reminder-sense-1"


def test_the_servers_input_and_questions_equal_the_experiments_for_the_same_pairs():
    rows = [("a", mark("교착 상태", "교착 상태가 생기면 한쪽 트랜잭션을 되돌린다.", "운영체제", "프로세스 동기화", "교착 상태는 서로의 자원을 기다리며 멈춘 상태이다.")),
            ("b", mark("오류 검출", "오류 검출 뒤에는 동기화 토큰까지 건너뛴다.", "컴퓨터통신", "데이터 링크 계층", "오류 검출은 비트가 바뀌었는지 확인한다.")),
            ("c", mark("  힙 ", "**힙**은 `완전 이진 트리`다 — {k} \"인용\"", "자료구조", "미분류", "힙(Heap)은 우선순위 큐를 구현한다."))]
    pairs = [pair(m["label"], m["current"]["sentence"]["text"], m["source"]["topicName"], m["source"]["title"], m["source"]["sentence"]["text"]) for _, m in rows]
    assert R.batch_input(pairs) == B.batch_input(rows, CUR)
    assert R.batch_questions(pairs) == B.batch_questions(rows)
    assert json.dumps(R.batch_questions(pairs), ensure_ascii=False) == json.dumps(B.batch_questions(rows), ensure_ascii=False)


def test_the_block_shape_and_the_order_of_blocks_and_questions():
    pairs = [pair("스택", "스택은 LIFO 다.", "자료구조", "선형 구조", "스택은 나중에 넣은 것을 먼저 꺼낸다."),
             pair("큐", "큐는 FIFO 다.", "운영체제", "스케줄링", "큐는 먼저 넣은 것을 먼저 꺼낸다.")]
    assert R.batch_input(pairs) == ("KEYWORD: 스택\n"
                                    "CURRENT NOTE (데이터베이스 / 트랜잭션과 잠금): 스택은 LIFO 다.\n"
                                    "EARLIER NOTE (자료구조 / 선형 구조): 스택은 나중에 넣은 것을 먼저 꺼낸다.\n"
                                    "\n"
                                    "KEYWORD: 큐\n"
                                    "CURRENT NOTE (데이터베이스 / 트랜잭션과 잠금): 큐는 FIFO 다.\n"
                                    "EARLIER NOTE (운영체제 / 스케줄링): 큐는 먼저 넣은 것을 먼저 꺼낸다.")
    qs = R.batch_questions(pairs)
    assert [q["type"] for q in qs] == ["predicate"] * 4
    assert [q["instructions"] for q in qs] == [R.SENSE_QUESTION.format(k="스택"), R.EXPLAINS_QUESTION.format(k="스택"),
                                                R.SENSE_QUESTION.format(k="큐"), R.EXPLAINS_QUESTION.format(k="큐")]
    assert R.batch_input(pairs[:1]) == R.block(pairs[0]) and "\n\n" not in R.block(pairs[0])


def test_clip_turns_every_newline_into_one_space_and_cuts_at_600_code_points():
    assert R.clip("가\r\n나\n다\r라") == "가 나 다 라"
    assert R.clip("😀" * 601) == "😀" * 600 and len(R.clip("a" * 600)) == 600
    assert I.clip is R.clip and I.SENTENCE_LIMIT == R.SENTENCE_LIMIT == 600


# ---------------------------------------------------------------- Decisions 호출

def pairs3():
    return [pair("스택", "스택은 LIFO 다.", "자료구조", "선형 구조", "스택 설명."), pair("큐", "큐는 FIFO 다.", "운영체제", "스케줄링", "큐 설명."),
            pair("힙", "힙 문장.", "자료구조", "트리", "힙 설명.")]


def test_decide_sends_one_request_and_reads_the_probabilities_per_pair_in_order():
    client = FakeSense({"스택": (0.123456789, 0.9), "큐": (0.04, 0.81), "힙": (1.0, 0.0)})
    r = R.SenseJudge(client, "m-1").decide(pairs3())
    assert r.probabilities == [(0.123456789, 0.9), (0.04, 0.81), (1.0, 0.0)]      # 반올림하지 않는다
    assert len(client.calls) == 1
    model, text, questions = client.calls[0]
    assert model == "m-1" and text == R.batch_input(pairs3()) and questions == R.batch_questions(pairs3())
    assert r.model == "gpt-test-2026" and r.usage == {"input_tokens": 1252, "output_tokens": 0}


def test_a_refused_question_is_0():
    r = R.SenseJudge(FakeSense({"스택": (0.9, 0.9)}, refuse={("스택", "explains"), ("큐", "sense")}), "m").decide(pairs3())
    assert r.probabilities[0] == (0.9, 0.0) and r.probabilities[1] == (0.0, 0.6)


@pytest.mark.parametrize("answers", [
    [SimpleNamespace(type="predicate", probability=0.5)] * 5,                    # 질문 6개에 답 5개
    [SimpleNamespace(type="predicate", probability=0.5)] * 7,
    [SimpleNamespace(type="predicate", probability=1.5)] * 6,                    # 확률이 0~1 밖
    [SimpleNamespace(type="predicate", probability=float("nan"))] * 6,
    [SimpleNamespace(type="predicate")] * 6,                                     # 확률이 없다
    [SimpleNamespace(type="predicate", probability="0.5x")] * 6,
])
def test_an_answer_count_or_a_probability_that_cannot_be_read_is_invalid_output(answers):
    with pytest.raises(LLMError) as e:
        R.SenseJudge(FakeSense(answers=answers), "m").decide(pairs3())
    assert e.value.kind == "invalid_output"


@pytest.mark.parametrize("answers", [FakeSense.MISSING, None, {"0": 0.5}, "answers", 3])
def test_a_response_without_an_answer_list_is_invalid_output(answers):
    with pytest.raises(LLMError) as e:
        R.SenseJudge(FakeSense(answers=answers), "m").decide(pairs3())
    assert e.value.kind == "invalid_output"


def test_the_call_is_bounded_by_the_deadline():
    client = FakeSense()
    R.SenseJudge(client, "m").decide(pairs3(), deadline=time.monotonic() + 10)
    t = client.timeouts[0]
    assert 9 < t.pool + t.connect + t.write + t.read <= 10
    R.SenseJudge(client, "m").decide(pairs3())
    assert client.timeouts[1] is None                                               # 마감이 없으면 클라이언트의 제한 그대로
    with pytest.raises(LLMError) as e:
        R.SenseJudge(client, "m").decide(pairs3(), deadline=time.monotonic() - 0.1)
    assert e.value.kind == "timeout" and len(client.calls) == 2                      # 남은 시간이 없으면 부르지 않는다


@pytest.mark.parametrize("remaining", [29.9, 10.0, 2.0, 0.01])
def test_call_timeout_splits_the_time_left_so_that_the_phases_add_up_to_it(remaining):
    t = R.call_timeout(remaining)
    assert t.pool + t.connect + t.write + t.read == pytest.approx(remaining) and min(t.pool, t.connect, t.write, t.read) > 0
    assert t.pool <= 1 and t.connect <= 3 and t.write <= 3


def test_usage_is_none_unless_both_token_counts_are_given_and_the_model_falls_back_to_the_requested_one():
    r = R.SenseJudge(FakeSense(usage=None, model=None), "m-asked").decide(pairs3())
    assert r.usage is None and r.model == "m-asked"
    r = R.SenseJudge(FakeSense(usage=SimpleNamespace(input_tokens=10)), "m").decide(pairs3())
    assert r.usage is None


def test_judge_from_env_needs_the_openai_key_and_reads_the_model(monkeypatch):
    with pytest.raises(ValueError):
        R.judge_from_env({})
    with pytest.raises(ValueError):
        R.judge_from_env({"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "sk-x"})
    j = R.judge_from_env({"OPENAI_API_KEY": "sk-test"})
    assert j.model == DEFAULT_MODEL and j.provider == "openai"
    assert j.client.max_retries == R.CLIENT_RETRIES == 0 and j.client.timeout == R.CLIENT_TIMEOUT_S == 25.0
    assert R.judge_from_env({"OPENAI_API_KEY": "sk-test", "AI_DECISIONS_MODEL": "gpt-x"}).model == "gpt-x"
    assert R.judge_from_env({"OPENAI_API_KEY": "sk-test", "AI_DECISIONS_MODEL": ""}).model == DEFAULT_MODEL


def test_the_profile_uses_the_modules_versions():
    p = REASONING_PROFILES[R.PROFILE_ID]
    assert (p.id, p.operation, p.prompt, p.requires) == ("reminder-sense-decisions-1", "reminder-sense", R.PROMPT_VERSION, ("reminder_sense",))
    assert len(p.revision) == 12
