"""노트 사이 추론 단계 (병합 판단·매개 검증·간선 검증·설명 생성·설명 검증). 설명 생성만 LLM, 나머지는 결정적이다.

  identity     두 occurrence 가 같은 개념인가          → /merge-decisions, /verifications/bridges
  identity_llm 규칙이 정하지 못한 병합 후보의 LLM 판정  → /merge-decisions (hybrid)
  entailment   간선 근거가 그 관계를 말하는가          → /verifications/edges
  explain_llm  A-B-C 경로 설명 = 새 지식 제안 (LLM)   → /explanations
  explain      설명 검증 (결정적)                       → /verifications/explanations
  explanation_llm 설명 검증의 LLM 판정 (근거 뒷받침·구체성·새로움) → /verifications/explanations (hybrid)
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

_SERVICES = Path(__file__).parent.parent


def code_revision(*files: str) -> str:
    """방법 코드의 hash. 코드를 바꾸면 modelRevision 이 바뀌어 BE 가 다른 결과임을 안다."""
    h = hashlib.sha256()
    for f in files:
        h.update((_SERVICES / f).read_bytes())
    return h.hexdigest()[:12]


@dataclass(frozen=True)
class ReasoningProfile:
    """불변 추론 profile. 검증 profile 은 생성 profile 과 model 또는 prompt 가 달라야 한다 (계약 §5)."""
    id: str
    operation: str              # merge | bridges | edges | explain | explanation | links | facts | derive | external | analogy-segment | analogy-hypotheses | analogy-rank | analogy-map | analogy-verify | conversion-handwriting | reminder-sense | link-sentences | link-screen | link-card
    model: str
    prompt: str
    files: tuple[str, ...]
    requires: tuple[str, ...] = ()   # 이 profile 이 쓰는 서버 구성 요소 (app.state 속성): extractor, typer, explainer, edge_judge, explanation_judge, merge_judge, analogy_*
    # 설명 검증: 단계 근거가 아닌 단계 노트의 요청 근거를 문맥 근거로 받아 보조 전제를 인정하는가 (아니면 경로 밖 근거)
    context_evidence: bool = False
    # 설명 검증: 합성 규칙이 없는 경로의 결론을 규칙 때문에 uncertain 으로 두지 않는다 (내용은 LLM 판정이 본다)
    rule_optional: bool = False

    @property
    def revision(self) -> str:
        return code_revision(*self.files)

    def ready(self, state) -> bool:
        return all(getattr(state, r, None) is not None for r in self.requires)


_ID = ("reasoning/identity.py", "reasoning/text.py",       # 문맥은 추출기의 명사구 후보라 그 코드도 넣는다
       "concepts/extract.py", "concepts/markdown.py", "concepts/config.py")
_EX = ("reasoning/explain.py", "reasoning/text.py")
_DERIVE = ("derive/rules.py", "derive/bigo.py", "derive/facts.py", "derive/korean.py")
_LINKS = ("links/corpus.py", "links/linker.py", "links/context.py")
# 대응 작성: 지시문 + 근거 대조. 근거 대조는 문단 분할의 줄 나누기·제목 줄·코드 블록 판정과 JSON 읽기를 가져다 쓴다
_ANALOGY_MAP = ("analogy/mapping.py", "analogy/prompts.py", "analogy/llm_json.py", "analogy/segment.py", "concepts/markdown.py")
# 연결형 카드의 개념 문장: 학생 모델(코드와 가중치)이 고른 키워드 → 키워드 묶기·설명 문장 고르기 → 혼자 읽을 수 있는 문장 거르기
_LINK_SENTENCES = ("links/pairing.py", "links/keywords.py", "links/corpus.py", "concepts/describe.py", "concepts/markdown.py",
                   "concepts/student.py", "concepts/student-1.json")
# 알림 다른 뜻 판정: 입력 글·질문 문구 + Decisions 호출과 확률 읽기 (키워드 추출의 Decisions 판정과 같은 create_answers)
_REMINDER_SENSE = ("reminder/sense.py", "concepts/judge.py")

REASONING_PROFILES = {p.id: p for p in (
    ReasoningProfile("merge-det-1", "merge", "rules-identity", "merge-rules-1", _ID, ("extractor",)),
    # merge-det-1 + 규칙이 same 이라 하지 못한 쌍(번역·음역)과 주제가 다른 same 쌍을 LLM 이 판정한다
    ReasoningProfile("merge-hybrid-1", "merge", "llm", "merge-llm-1", (*_ID, "reasoning/identity_llm.py"),
                     ("extractor", "merge_judge")),
    ReasoningProfile("bridges-det-1", "bridges", "rules-identity", "bridges-rules-1", _ID, ("extractor",)),
    ReasoningProfile("edges-det-1", "edges", "rules-entailment-cues", "edges-cues-1",
                     ("reasoning/entailment.py", "reasoning/text.py")),
    # LLM 이 근거를 읽고 간선을 판정한다. 관계 판정(relation-typing)과 prompt 가 달라 계약 §5 독립성을 지킨다
    ReasoningProfile("edges-llm-1", "edges", "llm", "edges-llm-1", ("reasoning/entailment_llm.py",), ("edge_judge",)),
    # + 근거마다 노트의 제목 경로를 보여 준다 ('오해'·'예전 방식' 절의 문장을 관계로 읽지 않게)
    ReasoningProfile("edges-llm-2", "edges", "llm", "edges-llm-2",
                     ("reasoning/entailment_llm.py", "links/context.py", "concepts/markdown.py"), ("edge_judge",)),
    # 새 지식 제안은 항상 LLM 이 쓴다 (해요체, 모든 사실은 근거 인용). 경로·근거·합성 규칙은 입력으로 고정, 응답은 §3.9 로 코드가 다시 검사한다
    ReasoningProfile("explain-llm-8", "explain", "llm", "explain-llm-8",
                     ("reasoning/explain_llm.py", "reasoning/explain.py", "reasoning/text.py"), ("explainer",)),
    ReasoningProfile("explanation-det-2", "explanation", "rules-explanation-check", "explanation-rules-1", _EX),
    # det-2 + 문맥 근거만 인용하는 보조 전제를 받는다
    ReasoningProfile("explanation-det-3", "explanation", "rules-explanation-check", "explanation-rules-2", _EX,
                     context_evidence=True),
    # det-3 + LLM 이 주장의 근거 뒷받침과 결론의 구체성·새로움을 본다. 구체적이지 않거나 새롭지 않은 결론은 fail
    ReasoningProfile("explanation-hybrid-2", "explanation", "llm", "explanation-llm-2",
                     (*_EX, "reasoning/explanation_llm.py"), ("explanation_judge",), context_evidence=True),
    # hybrid-2 와 같지만 합성 규칙이 없어도 결론을 가설로 묶지 않는다. 합성 규칙은 관계 유형(A→C)을 정할 뿐이고,
    # 규칙이 없는 대비·조건 경로(Apriori ↔ ECLAT → TID list)가 오히려 좋은 제안이 많았다 (experiments/llm_only/README.md).
    # 결론의 근거 뒷받침·구체성·새로움은 hybrid-2 와 같은 LLM 판정이 본다
    ReasoningProfile("explanation-hybrid-3", "explanation", "llm", "explanation-llm-2",
                     (*_EX, "reasoning/explanation_llm.py"), ("explanation_judge",), context_evidence=True,
                     rule_optional=True),
    # 노트 사이 연결·경로 후보. 계약 v0.1.0 에는 없는 AI 쪽 제안 operation (경로·순위는 계약상 BE 책임)
    ReasoningProfile("links-det-1", "links", "kiwi-tfidf-adamic-adar", "links-det-1", _LINKS, ("extractor",)),
    # 같은 방법에 관계를 LLM 으로 보탠다 (extract-hybrid-2 의 관계와 같다). 규칙만으로는 관계가 적어 경로가 거의 없다
    # 계산용 사실 추출 (노트 하나). 노트에 쓰인 것만, quote 가 원문에 그대로 있어야 한다
    ReasoningProfile("facts-llm-3", "facts", "llm", "facts-llm-3",
                     ("derive/extract_llm.py", "derive/facts.py", "derive/cases.py"), ("fact_extractor",)),
    # 조건부 결론 도출 R1 구현 적용 · R2 비용 합성 (결정적). 규칙 검사만
    ReasoningProfile("derive-rules-1", "derive", "rules-r1-r2", "derive-rules-1", _DERIVE),
    # + 규칙을 통과한 결론의 원문 충실성·soundness 를 LLM 이 판정 (판정만, 전제를 채우지 않는다)
    ReasoningProfile("derive-sound-1", "derive", "llm", "derive-sound-1", (*_DERIVE, "derive/sound_llm.py"),
                     ("soundness_judge",)),
    # 추천 결론의 외부 지식: 웹 검색 한 번 + 출처 판정 (제목·URL). 모델이 지어낸 URL·안전하지 않은 URL 은 코드가 버린다
    ReasoningProfile("external-knowledge-llm-1", "external", "llm", "external-knowledge-llm-1",
                     ("links/external.py",), ("external_finder",)),
    ReasoningProfile("links-hybrid-1", "links", "kiwi-tfidf-adamic-adar+llm-typing", "links-hybrid-1",
                     (*_LINKS, "relations/typer.py"), ("extractor", "typer")),
    # 비슷한 개념 추천 (docs #55, 기본 꺼짐: AI_ANALOGY_LLM=1 일 때만 준비된다). BE 의 분석 필수 profile 이 아니다
    # 문단 분할: 모델 없이 결정적. 제목 단위 문단을 UTF-16 구간과 원문 그대로의 quote 로 낸다
    ReasoningProfile("analogy-segment-1", "analogy-segment", "analogy-segment-rules", "analogy-segment-rules-1",
                     ("analogy/segment.py", "concepts/markdown.py"), ("analogy_segment",)),
    # 가상 대응: 문단마다 구조 요약과 다른 주제의 대응 개념 글 (LLM)
    ReasoningProfile("analogy-hypotheses-llm-1", "analogy-hypotheses", "llm", "analogy-hypotheses-llm-1",
                     ("analogy/hypotheses.py", "analogy/llm_json.py"), ("analogy_hypotheses",)),
    # 고르기: 질의 문단마다 후보에서 구조가 같은 순서 (LLM)
    ReasoningProfile("analogy-rank-llm-1", "analogy-rank", "llm", "analogy-rank-llm-1",
                     ("analogy/rank.py", "analogy/llm_json.py"), ("analogy_rank",)),
    # 대응 작성: 문단 쌍의 대응 항목·공통 발상·다른 점, 근거를 원문과 대조 (LLM + 규칙)
    ReasoningProfile("analogy-map-llm-1", "analogy-map", "llm", "analogy-map-llm-1", _ANALOGY_MAP, ("analogy_map",)),
    # 검사: 대응을 쓴 것과 다른 모델의 판정. 같은 모델이면 요청을 받지 않는다 (422). 문단을 지시문에 넣는 모양과 JSON 읽기는 대응 작성의 것을 쓴다
    ReasoningProfile("analogy-verify-llm-1", "analogy-verify", "llm", "analogy-verify-llm-1",
                     ("analogy/verify.py", *_ANALOGY_MAP), ("analogy_verify",)),
    # 쪽 이미지 변환 (docs #73, 기본 꺼짐: AI_CONVERSION_LLM=1 이고 모델·키가 있을 때만 준비된다). BE 의 분석 필수 profile 이 아니다
    # handwriting 길: 멀티모달 LLM 을 한 번 불러 쪽의 Markdown 과 읽지 못한 곳을 받는다. prompt 는 지시문의 판(promptVersion)이다
    ReasoningProfile("conversion-handwriting-llm-1", "conversion-handwriting", "llm", "handwriting-2",
                     ("conversion/handwriting.py", "conversion/prompts.py"), ("conversion_handwriting",)),
    # 알림 후보 쌍의 다른 뜻 판정 (docs #77, 기본 꺼짐: AI_REMINDER_SENSE_LLM=1 이고 OPENAI_API_KEY 가 있을 때만 준비된다). BE 의 분석 필수 profile 이 아니다
    # 한 요청의 쌍 전부를 OpenAI Decisions 요청 하나로 묻는다. prompt 는 블록 모양과 두 질문 문구의 판(promptVersion)이다
    ReasoningProfile("reminder-sense-decisions-1", "reminder-sense", "llm", "reminder-sense-1", _REMINDER_SENSE, ("reminder_sense",)),
    # 연결형 카드 (docs #92, 기본 꺼짐: AI_LINK_CARDS_LLM=1 일 때만 준비된다). BE 의 분석 필수 profile 이 아니다
    # 개념 문장 뽑기: 학생 모델만 쓰고 LLM·OpenAI 를 부르지 않는다. model 은 학생 모델 id 다
    ReasoningProfile("link-sentences-student-1", "link-sentences", "extract-student-1", "link-sentences-rules-1", _LINK_SENTENCES,
                     ("link_sentences", "student", "extractor")),
    # 쌍 선별: 작은 LLM 이 쌍마다 라벨 다섯 가지 (prompt 는 links/pair_screen.py 의 PROMPT_VERSION)
    ReasoningProfile("link-screen-llm-1", "link-screen", "llm", "pairscreen-llm-1", ("links/pair_screen.py",), ("link_screen",)),
    # 카드 만들기: 생성(웹 검색 한 번)·코드 검사·별도 모델 확인 (prompt 는 생성 지시문의 판, 확인의 판은 응답의 check 에 따로 온다).
    # link_card 는 스위치가 켜졌고 웹 검색이 켜져 있고 생성 제공자가 anthropic 이고 확인 모델이 있을 때만 준비된다 (app/api/v1/link_cards.py prepare_state)
    ReasoningProfile("link-card-llm-1", "link-card", "llm", "newknowledge-llm-4", ("links/generate.py", "links/check.py", "links/external.py"), ("link_card",)),
)}
