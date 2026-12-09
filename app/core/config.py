"""서비스 설정과 추론 profile 등록부.

환경 변수
  AI_SERVICE_TOKEN        BE 서비스 secret (Bearer). 없으면 모든 요청에 503
  AI_CONCEPT_IDF          기준 IDF 파일 (기본 data/private/concepts/idf.json). 없으면 추출 profile 이 준비되지 않음
  AI_CONCEPT_CACHE        개념 추출 결과 캐시 폴더 (선택). 같은 원문·설정이면 다시 분석하지 않는다
  AI_MAX_INFLIGHT         동시에 받을 요청 수 (기본 8). 넘으면 429 AI_BUSY. 대부분 LLM 응답을 기다리는 시간이다
  AI_RELATION_LLM         1 이면 관계 판정 LLM 을 켠다: extract-hybrid-1·2, links-hybrid-1 (제공자가 없고
                          ANTHROPIC_API_KEY 가 있으면 anthropic · claude-opus-5-5 · effort low, AI_RELATION_LLM_EFFORT)
  AI_LLM_PROVIDER         LLM 제공자: anthropic | openai | google
  AI_LLM_MODEL            모델 id (anthropic 기본 claude-opus-5-5, google 기본 gemini-3.5-flash, openai 는 필수)
  AI_RELATION_LLM_PROVIDER / AI_RELATION_LLM_MODEL   관계 판정에만 다른 제공자·모델을 쓸 때
  인증은 각 회사 SDK 표준 변수: ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY (또는 GOOGLE_API_KEY)
  AI_RELATION_CACHE       LLM 판정 캐시 폴더 (기본 data/private/cache/relations)
  AI_LINKS_TYPING_SECONDS links-hybrid-1 한 요청이 캐시에 없는 관계를 LLM 으로 판정하는 시간 (기본 60초). 지나면 새 묶음을 보내지 않고
                          남은 쌍은 그 요청에서 규칙 관계만 쓴다 (판정한 쌍은 캐시에 남아 다음 요청이 쓴다)
  AI_LINKS_TYPING_WORKERS links-hybrid-1 이 동시에 보내는 관계 판정 묶음 수 (기본 6)
  AI_EXPLAIN_LLM          1 이면 설명 생성 LLM 을 켠다 (기본 1). 지식 제안(explain-llm-8)은 LLM 으로만 하므로 끄면 /explanations 는 503
  AI_EXPLAIN_LLM_PROVIDER / AI_EXPLAIN_LLM_MODEL / AI_EXPLAIN_LLM_EFFORT
                          설명 생성에만 다른 제공자·모델·effort. 제공자가 정해지지 않았고 ANTHROPIC_API_KEY 가 있으면
                          anthropic · claude-opus-5-5 · effort medium
  AI_EXPLAIN_CACHE        LLM 설명 캐시 폴더 (기본 data/private/cache/explanations)
  AI_VERIFY_LLM           1 이면 LLM 간선 검증(edges-llm-1)을 켠다 (기본 1). 제공자 설정은 AI_VERIFY_LLM_* (없으면 anthropic,
                          effort low). AI_VERIFY_CACHE 캐시 폴더 (기본 data/private/cache/verifications)
  AI_FACTS_LLM_PROVIDER / _MODEL / _EFFORT   계산용 사실 추출(facts-llm-3, AI_RELATION_LLM=1 일 때)에만 다른 설정 (effort 기본 medium)
  AI_SOUND_LLM_PROVIDER / _MODEL / _EFFORT   조건부 결론 판정(derive-sound-1, AI_VERIFY_LLM=1 일 때)에만 다른 설정 (effort 기본 medium)
  AI_CONCEPTS_LLM         1 이면 LLM 으로 개념을 뽑는 profile(extract-llm-1) 을 켠다 (기본 0 — 노트 원문이 LLM 제공자로 나가고 호출마다 몇 초·비용이 든다). 모델은 AI_CONCEPTS_LLM_PROVIDER / _MODEL / _EFFORT (기본 effort medium)
  AI_DECISIONS_JUDGE      OpenAI Decisions API 를 쓰는 profile (extract-student-decisions-1: 학생 후보를 판정, extract-student-pairs-1·extract-student-decisions-pairs-1: 관계를 후보 쌍마다 판정) 을 켠다.
                          정하지 않으면 OPENAI_API_KEY 가 있을 때만 켜진다 (키가 없으면 꺼져 있고 오류도 남기지 않는다). 0 이면 키가 있어도 끄고 1 이면 켠다.
                          켜는 것은 profile 을 쓸 수 있게 할 뿐이다 — 노트 원문은 그 profile 을 요청했을 때(또는 기본 파이프라인이 그것일 때)만 OpenAI 로 나가고 호출마다 약 1초·토큰 비용이 든다.
                          미리보기 API 라 모델은 AI_DECISIONS_MODEL, 기본 gpt-6-luna
  AI_PIPELINE             profileVersion "extract-default" 가 가리킬 /extract profile id (선택). 없으면 자동: 준비된 것 중 DEFAULT_PIPELINE 의 첫 번째.
                          실행 중에는 PUT /internal/v1/pipeline 으로 바꾼다 (이 프로세스에서만, 다시 시작하면 이 값으로 돌아온다)
  AI_EXTERNAL_LLM         1 이면 외부 지식(/external-knowledge, 웹 검색) 을 켠다 (기본 0 — 비용·한도 결정 뒤 배포에서 명시적으로 켠다). 모델은 AI_EXTERNAL_LLM_PROVIDER / _MODEL / _EFFORT (anthropic 만, 기본 effort medium)
  AI_CHAT_LLM             1 이면 챗봇(/chat) 을 켠다 (기본 0 — 관계 판정 LLM 처럼 배포에서 명시적으로 켠다). 모델은 AI_CHAT_LLM_PROVIDER / _MODEL / _EFFORT (기본 anthropic claude-sonnet-5-5, effort low)
  AI_ANALOGY_LLM          1 이면 비슷한 개념 추천(/analogy/*, /verifications/analogies)을 켠다 (기본 0 — 노트 문단이 LLM 제공자로 나가고 호출마다 비용이 든다). 문단 분할은 모델을 부르지 않지만 같은 스위치를 따른다.
                          단계마다 따로 정한다: AI_ANALOGY_HYPOTHESES_LLM_* (가상 대응) · AI_ANALOGY_RANK_LLM_* (고르기) · AI_ANALOGY_MAP_LLM_* (대응 작성) · AI_ANALOGY_VERIFY_LLM_* (검사)
                          의 _PROVIDER / _MODEL / _EFFORT (기본 effort medium, 세 제공자 모두에 넘긴다). 검사 모델은 대응 작성 모델과 달라야 한다 (같으면 검사 요청이 422)
  AI_ANALOGY_LLM_MAX_CONCURRENCY  비슷한 개념 추천이 프로세스 전체에서 동시에 내보내는 LLM 호출 수 (기본 16). 한 요청이 문단마다 동시에 부르므로 요청 수(AI_MAX_INFLIGHT)와 따로 묶는다. 자리를 기다리다 요청 시간 제한을 넘기면 504 MODEL_TIMEOUT
  AI_CONVERSION_LLM       1 이면 쪽 이미지 변환(POST /conversions/pages, profile conversion-handwriting-llm-1)을 켠다 (기본 0 — 쪽 이미지가 LLM 제공자로 나가고 호출마다 비용이 든다).
                          모델은 AI_CONVERSION_HANDWRITING_LLM_PROVIDER · _MODEL (둘 다 있어야 한다. 다른 역할의 설정이나 코드의 기본 모델로 물러나지 않는다) 과 _EFFORT (기본 medium).
                          설정이나 제공자 키가 없으면 켜져 있어도 이 경로만 준비되지 않아 503 이다
  AI_REMINDER_SENSE_LLM   1 이면 알림 후보 쌍의 다른 뜻 판정(POST /reminder/sense-decisions, profile reminder-sense-decisions-1)을 켠다 (기본 0 — 키워드·문장·과목 이름·노트 제목이
                          OpenAI 로 나가고 호출마다 비용이 든다). OpenAI Decisions 를 OPENAI_API_KEY 와 AI_DECISIONS_MODEL (기본 gpt-6-luna) 로 부른다.
                          키가 없으면 켜져 있어도 이 경로만 준비되지 않아 503 이다. AI_DECISIONS_JUDGE(키워드 추출의 Decisions 판정)와 따로다: 한쪽을 켜거나 꺼도 다른 쪽은 그대로다
  AI_LINK_CARDS_LLM       1 이면 연결형 카드(/link-cards/*)를 켠다 (기본 0 — 문장·키워드·노트 제목이 LLM 제공자로 나가고 호출마다 비용이 든다). 꺼져 있으면 세 operation 모두 503 SERVICE_UNAVAILABLE 이고
                          readiness 에 이 기능의 profile 이 나오지 않는다. 개념 문장 뽑기는 학생 모델만 쓰고 모델을 부르지 않지만 같은 스위치를 따른다.
  AI_LINK_SCREEN_LLM_PROVIDER / _MODEL / _EFFORT   쌍 선별(link-screen-llm-1)의 모델 (기본 effort low). 읽는 방식은 AI_ANALOGY_<단계>_LLM_* 와 같다
                          (없으면 AI_LLM_*, 그것도 없고 ANTHROPIC_API_KEY 가 있으면 anthropic 기본 모델)
  연결형 카드 만들기 (POST /link-cards/cards, profile link-card-llm-1, app/api/v1/link_cards.py)
    AI_LINK_GENERATE_LLM_PROVIDER / _MODEL / _EFFORT   생성 (웹 검색). anthropic 만 (기본 effort medium). 다른 제공자면 503 WEB_SEARCH_UNAVAILABLE
    AI_LINK_CHECK_LLM_PROVIDER / _MODEL / _EFFORT      확인 (웹 검색 없음, 기본 effort low). 모델을 정하지 않았고 anthropic 이면 claude-sonnet-5-5.
                            생성 모델과 같으면 422 UNSUPPORTED_PROFILE
    AI_LINK_WEB_SEARCH      0 이면 카드 만들기의 웹 검색을 끈다 (기본 1). 꺼져 있으면 503 WEB_SEARCH_UNAVAILABLE (검색 없이 만들지 않는다)
    AI_LINK_CARDS_LLM_MAX_CONCURRENCY  카드 만들기가 프로세스 전체에서 동시에 내보내는 LLM 호출 수 (기본 4). 자리를 기다리는 시간도 요청 시간 제한에 든다
  AI_EMBEDDING_PROFILES   켤 임베딩 profile id, 쉼표로 구분 (기본 없음)
  AI_DEV_UI               1 이면 개발용 playground (/dev/) 를 붙인다. 배포에서는 켜지 않는다

profile 은 불변이다. 동작을 바꾸면 새 id 를 만든다 (ai-api.md §2, ai-communication.md "pipelineVersion").
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from app.services.concepts import ExtractConfig
from app.services.relations import Limits

API_PREFIX = "/internal/v1"
SCHEMA_VERSION = "1.0"
MAX_BODY_BYTES = 2 * 1024 * 1024        # 요청 본문 2 MiB
CONVERSION_MAX_BODY_BYTES = 6 * 1024 * 1024     # 쪽 이미지 변환(POST /conversions/pages)만 6 MiB: 이미지 4 MiB 의 base64 가 약 5.34 MiB 다
REQUEST_TIMEOUT_S = 115                 # AI 전체 처리 (BE 호출 제한 130s 안쪽)
EMBEDDING_TIMEOUT_S = 30
REMINDER_SENSE_TIMEOUT_S = 30           # 알림 다른 뜻 판정(POST /reminder/sense-decisions)만 AI 전체 처리 30초 (BE 호출 제한 35초 안쪽)


@dataclass(frozen=True)
class ExtractProfile:
    """개념 선택 규칙과 관계 방식. 개념·언급 수 상한은 잘라내기가 아니라 이 profile 의 선택 규칙이다
    (점수 순 → key 순으로 max_concepts 개, 개념마다 위치 순으로 max_mentions 개)."""
    id: str
    concepts: ExtractConfig = field(default_factory=ExtractConfig)
    max_concepts: int = 200             # ExtractResponse.concepts maxItems
    max_mentions: int = 20              # ExtractedConcept.mentions maxItems
    relations: str = "none"             # "none" 또는 "rules" / "structure" / "llm" 을 + 로 이은 것, 또는 "pairs" (후보 쌍을 Decisions 로 판정해 학습한 분류기로 고른다: app/services/relations/pairs.py)
    concept_filter: bool = False        # 결정적으로 뽑은 개념 후보 중 개념이 아닌 것을 LLM 이 거른다 (빼기만)
    student: str | None = None          # 토큰 n-gram 후보를 학습한 모델로 고른다 (추출기 후보를 쓰지 않는다, LLM 아님: app/services/concepts/student.py)
    llm_concepts: bool = False          # LLM 이 노트를 읽고 개념을 직접 뽑는다 (app/services/concepts/llm_concepts.py)
    decisions: bool = False             # student 후보를 OpenAI Decisions API 가 판정해 학생 확률과 섞는다 (app/services/concepts/judge.py)

    @property
    def uses_llm(self) -> bool:
        return "llm" in self.relations.split("+") or self.concept_filter

    @property
    def uses_structure(self) -> bool:
        return "structure" in self.relations.split("+")

    @property
    def uses_pairs(self) -> bool:
        return "pairs" in self.relations.split("+")
    limits: Limits = field(default_factory=Limits)


EXTRACT_PROFILES = {p.id: p for p in (
    ExtractProfile("extract-concepts-det-1"),                     # 개념만 (첫 버전, 그대로 유지)
    ExtractProfile("extract-det-2", relations="rules"),           # 개념 + 규칙 관계·근거
    ExtractProfile("extract-hybrid-1", relations="rules+llm"),    # + 규칙이 못 정한 쌍은 LLM (캐시)
    ExtractProfile("extract-det-3", relations="rules+structure"), # + 마크다운 구조(제목·목록·정의·비교 표)
    ExtractProfile("extract-hybrid-2", relations="rules+structure+llm"),
    # + 개념 후보를 LLM 이 거른다 (처음 보는 노트의 일반 낱말·문장 조각·예시 값). 위치·표기는 결정적 추출 그대로
    ExtractProfile("extract-hybrid-3", relations="rules+structure+llm", concept_filter=True),
    # 두 단계 흐름 (docs/be-integration.md): student 가 약 0.1초에 첫 결과를 주고, llm 이 몇 초 뒤 더 나은 결과로 바꿔 넣게 한다. 관계는 둘 다 규칙+구조
    ExtractProfile("extract-student-1", relations="rules+structure", student="extract-student-1"),
    ExtractProfile("extract-llm-1", relations="rules+structure", llm_concepts=True),
    # 중간 단계 (OPENAI_API_KEY 가 있으면 켜짐): student 가 후보를 내고 Decisions API 가 약 1초에 판정해 섞는다. 정확도는 student 와 llm 사이 (docs/eval/concept-student.md)
    ExtractProfile("extract-student-decisions-1", relations="rules+structure", student="extract-student-1", decisions=True),
    # 빠른 관계 (OPENAI_API_KEY 가 있으면 켜짐, AI_DECISIONS_JUDGE=0 이면 끔): 관계를 후보 쌍마다 Decisions 로 판정해 학습한 분류기로 고른다 (규칙·구조 관계는 쓰지 않는다). 관계만 약 1초 더 든다 (docs/eval/relations.md)
    ExtractProfile("extract-student-pairs-1", relations="pairs", student="extract-student-1"),
    ExtractProfile("extract-student-decisions-pairs-1", relations="pairs", student="extract-student-1", decisions=True),
)}
EXTRACT_PROFILE = "extract-det-3"       # 추출기 설정(IDF·개념 후보 규칙)과 playground·CLI 의 기준 profile. 완전 결정적이라 모델 없이 돈다. /extract 의 기본 파이프라인은 아래 DEFAULT_PIPELINE

# /extract 의 기본 파이프라인 (profileVersion "extract-default"): 학생 + Decisions 개념, pairs-1 관계 (docs/eval/concept-student.md, docs/eval/relations.md).
# 앞에서부터 처음 준비된 것을 쓴다. Decisions 를 쓸 수 없으면 (키 없음·AI_DECISIONS_JUDGE=0) 학생 + 규칙 관계(LLM·OpenAI 없음)로, 그것도 안 되면 결정적 규칙으로 물러난다.
DEFAULT_ALIAS = "extract-default"
DEFAULT_PIPELINE = ("extract-student-decisions-pairs-1", "extract-student-1", "extract-det-3")


@dataclass(frozen=True)
class EmbeddingProfile:
    id: str
    backend: str                        # "hash" | "sentence-transformers"
    dims: int
    model: str = ""
    revision: str = ""
    prefix: str = ""


EMBEDDING_PROFILES = {p.id: p for p in (
    # 별칭 병합 후보 찾기용 (docs/eval/alias-embeddings.md). revision 은 commit hash 로 고정한다 (ai-communication.md 34행).
    # 권장: bge-m3. 같은 개념의 다른 표기가 최근접 5개 안에 드는 비율이 가장 높다 (CPU 메모리 약 1.6 GB)
    EmbeddingProfile("embeddings-bge-m3-1", "sentence-transformers", 1024,
                     model="BAAI/bge-m3", revision="5617a9f61b028005a4858fdac845db406aefb181"),
    # 메모리가 모자랄 때 (약 0.5 GB). 표기 쌍 찾기는 bge-m3 보다 약하다
    EmbeddingProfile("embeddings-e5-small-1", "sentence-transformers", 384,
                     model="intfloat/multilingual-e5-small", revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
                     prefix="query: "),
    # 모델 파일 없이 쓰는 개발·테스트용. 한국어↔영어 표기를 잇지 못하므로 실제 분석에 쓰지 않는다.
    EmbeddingProfile("embeddings-hash-dev-1", "hash", 256),
)}


@dataclass(frozen=True)
class Settings:
    service_token: str | None
    concept_idf: Path
    concept_cache: Path | None = None
    max_inflight: int = 8
    relation_llm: bool = False
    relation_cache: Path | None = Path("data/private/cache/relations")
    links_typing_seconds: float = 60.0         # AI_LINKS_TYPING_SECONDS: note-links 한 요청의 관계 LLM 판정 시간
    links_typing_workers: int = 6              # AI_LINKS_TYPING_WORKERS: 동시에 보내는 관계 판정 묶음 수
    explain_llm: bool = False
    chat_llm: bool = False
    external_llm: bool = False
    concepts_llm: bool = False
    decisions_judge: bool = False
    pipeline: str | None = None                # AI_PIPELINE: "extract-default" 가 가리킬 profile id (없으면 자동)
    explain_cache: Path | None = Path("data/private/cache/explanations")
    verify_llm: bool = False
    verify_cache: Path | None = Path("data/private/cache/verifications")
    embedding_profiles: tuple[str, ...] = ()
    dev_ui: bool = False
    analogy_llm: bool = False                  # AI_ANALOGY_LLM: 비슷한 개념 추천 (기본 꺼짐)
    analogy_llm_max_concurrency: int = 16      # AI_ANALOGY_LLM_MAX_CONCURRENCY: 비슷한 개념 추천의 LLM 동시 호출 수 (프로세스 전체)
    conversion_llm: bool = False               # AI_CONVERSION_LLM: 쪽 이미지 변환 (기본 꺼짐)
    reminder_sense_llm: bool = False           # AI_REMINDER_SENSE_LLM: 알림 후보 쌍의 다른 뜻 판정 (기본 꺼짐)
    link_cards_llm: bool = False               # AI_LINK_CARDS_LLM: 연결형 카드 (기본 꺼짐). 역할별 모델은 AI_LINK_<역할>_LLM_* (위 설명)
    link_web_search: bool = True               # AI_LINK_WEB_SEARCH: 카드 만들기의 웹 검색
    link_cards_llm_max_concurrency: int = 4    # AI_LINK_CARDS_LLM_MAX_CONCURRENCY: 카드 만들기의 LLM 동시 호출 수 (프로세스 전체)

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        return cls(
            service_token=env("AI_SERVICE_TOKEN"),
            concept_idf=Path(env("AI_CONCEPT_IDF", "data/private/concepts/idf.json")),
            concept_cache=Path(env("AI_CONCEPT_CACHE")) if env("AI_CONCEPT_CACHE") else None,
            max_inflight=int(env("AI_MAX_INFLIGHT", "8")),
            relation_llm=env("AI_RELATION_LLM", "0") == "1",
            relation_cache=Path(env("AI_RELATION_CACHE", "data/private/cache/relations")),
            links_typing_seconds=max(0.0, float(env("AI_LINKS_TYPING_SECONDS", "60"))),
            links_typing_workers=max(1, int(env("AI_LINKS_TYPING_WORKERS", "6"))),
            explain_llm=env("AI_EXPLAIN_LLM", "1") == "1",
            chat_llm=env("AI_CHAT_LLM", "0") == "1",
            external_llm=env("AI_EXTERNAL_LLM", "0") == "1",
            concepts_llm=env("AI_CONCEPTS_LLM", "0") == "1",
            decisions_judge=(env("AI_DECISIONS_JUDGE") == "1") if env("AI_DECISIONS_JUDGE") in ("0", "1") else bool(env("OPENAI_API_KEY")),
            pipeline=env("AI_PIPELINE") or None,
            explain_cache=Path(env("AI_EXPLAIN_CACHE", "data/private/cache/explanations")),
            verify_llm=env("AI_VERIFY_LLM", "1") == "1",
            verify_cache=Path(env("AI_VERIFY_CACHE", "data/private/cache/verifications")),
            embedding_profiles=tuple(p.strip() for p in env("AI_EMBEDDING_PROFILES", "").split(",") if p.strip()),
            dev_ui=env("AI_DEV_UI", "0") == "1",
            analogy_llm=env("AI_ANALOGY_LLM", "0") == "1",
            analogy_llm_max_concurrency=max(1, int(env("AI_ANALOGY_LLM_MAX_CONCURRENCY", "16"))),
            conversion_llm=env("AI_CONVERSION_LLM", "0") == "1",
            reminder_sense_llm=env("AI_REMINDER_SENSE_LLM", "0") == "1",
            link_cards_llm=env("AI_LINK_CARDS_LLM", "0") == "1",
            link_web_search=env("AI_LINK_WEB_SEARCH", "1") == "1",
            link_cards_llm_max_concurrency=max(1, int(env("AI_LINK_CARDS_LLM_MAX_CONCURRENCY", "4"))),
        )
