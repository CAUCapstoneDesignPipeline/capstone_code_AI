"""내부 BE–AI API (계약: docs api/ai-api.md, api/ai-openapi.yaml).

  POST /internal/v1/extract        extractKnowledge — 개념 + 관계·근거 (profile 에 따라)
  POST /internal/v1/embeddings     createEmbeddings — 개념 검색용 벡터
  POST /internal/v1/merge-decisions              decideConceptMerges — 같은 개념인가
  POST /internal/v1/verifications/bridges        verifyBridgeIdentity — 두 노트의 매개 개념이 같은가
  POST /internal/v1/verifications/edges          verifyEdgeEntailment — 간선 근거가 관계를 말하는가
  POST /internal/v1/explanations                 generateExplanation — A-B-C 경로의 근거 기반 설명 (새 지식 제안)
  POST /internal/v1/verifications/explanations   verifyExplanation — 설명의 주장별 판정
  POST /internal/v1/note-links     findNoteLinks — 노트 사이 연결·경로 후보 (계약에 없는 AI 쪽 제안)
  POST /internal/v1/facts          extractFacts — 노트 하나의 계산용 사실 (계약에 없는 AI 쪽 제안)
  POST /internal/v1/derivations    deriveConclusions — 여러 노트의 사실 → 조건부 결론 R1·R2 (계약에 없는 AI 쪽 제안)
  POST /internal/v1/analogy/paragraphs           segmentNoteParagraphs — 노트 → 제목 단위 문단 (비슷한 개념 추천, 기본 꺼짐)
  POST /internal/v1/analogy/hypotheses           generateAnalogHypotheses — 문단 → 구조 요약·다른 주제의 대응 개념 글
  POST /internal/v1/analogy/rankings             rankAnalogCandidates — 질의 문단 + 후보 → 구조가 같은 순서
  POST /internal/v1/analogy/mappings             generateAnalogyMapping — 문단 쌍 → 대응 카드
  POST /internal/v1/verifications/analogies      verifyAnalogyMapping — 카드를 다른 모델이 판정
  POST /internal/v1/conversions/pages           convertPageImage — 쪽 이미지 한 장 → Markdown과 읽지 못한 곳 (쪽 이미지 변환, 기본 꺼짐)
  POST /internal/v1/reminder/sense-decisions    decideReminderSenses — 알림 후보 쌍마다 같은 개념·설명 확률 (OpenAI Decisions, 기본 꺼짐)
  POST /internal/v1/link-cards/sentences        extractLinkSentences — 노트 → 키워드마다 개념 문장 하나 (연결형 카드, 학생 모델, 기본 꺼짐)
  POST /internal/v1/link-cards/pair-screenings  screenLinkPairs — 문장 쌍마다 선별 라벨 (연결형 카드, 작은 LLM, 기본 꺼짐)
  POST /internal/v1/link-cards/cards            generateLinkCard — 문장 쌍 → 웹 출처가 달린 결론 카드 (연결형 카드, 생성·확인 LLM, 기본 꺼짐)
  GET  /internal/v1/health/live    getAiLiveness
  GET  /internal/v1/health/ready   getAiReadiness

실행: uv run ai serve   (또는 uvicorn app.main:app). 설정은 app/core/config.py.
"""

import asyncio
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool

from app.api.v1 import analogy as analogy_api
from app.api.v1 import chat as chat_api
from app.api.v1 import conversion as conversion_api
from app.api.v1 import external as external_api
from app.api.v1 import link_cards as link_cards_api
from app.api.v1 import link_sentences as link_sentences_api
from app.api.v1 import pipeline as pipeline_api
from app.api.v1 import reminder as reminder_api
from app.api.v1 import derive, embeddings, extract, health, links, reasoning
from app.api.v1.deps import UUID_RE
from app.core.config import API_PREFIX, EMBEDDING_PROFILES, EXTRACT_PROFILE, EXTRACT_PROFILES, Settings
from app.core.errors import AiError, error_response, install_handlers, new_request_id
from app.services.concepts import ConceptExtractor, Idf, StaleIdfError
from app.services.conversion.handwriting import PageConverter, converter_from_env
from app.services.embeddings import HashEmbedder, SentenceTransformerEmbedder
from app.services.links.pair_screen import contract_screen

log = logging.getLogger("app")
ANALOGY_ROLES = ("hypotheses", "rank", "map", "verify")      # 비슷한 개념 추천의 LLM 단계. app.state.analogy_<단계> 와 AI_ANALOGY_<단계>_LLM_*


def load_embedder(profile_id: str):
    p = EMBEDDING_PROFILES[profile_id]
    if p.backend == "hash":
        return HashEmbedder(dims=p.dims)
    emb = SentenceTransformerEmbedder(p.model, p.revision, prefix=p.prefix)
    if emb.dims != p.dims:
        raise RuntimeError(f"{profile_id}: 모델 차원 {emb.dims} ≠ profile {p.dims}")
    return emb


def role_llm_config(role: str, default_effort: str):
    """역할별 LLM 설정. AI_{ROLE}_LLM_* → AI_LLM_* → (ANTHROPIC_API_KEY 가 있으면) anthropic 기본 모델."""
    import os
    from dataclasses import replace

    from app.services.llm import DEFAULT_MODELS, LLMConfig
    cfg = LLMConfig.from_env(role)
    if cfg is None and os.environ.get("ANTHROPIC_API_KEY"):
        cfg = LLMConfig("anthropic", DEFAULT_MODELS["anthropic"], float(os.environ.get("AI_LLM_TIMEOUT_SECONDS", "90")))
    if cfg is not None:
        cfg = replace(cfg, effort=os.environ.get(f"AI_{role.upper()}_LLM_EFFORT", default_effort))
    return cfg


def explain_llm_config():
    return role_llm_config("explain", "medium")


def create_app(settings: Settings | None = None, extractor: ConceptExtractor | None = None,
               typer=None, embedders: dict | None = None, explainer=None, edge_judge=None,
               explanation_judge=None, merge_judge=None, concept_filter=None, fact_extractor=None,
               soundness_judge=None, chat=None, external_finder=None, student=None, concept_llm=None, student_judge=None, pair_relations=None,
               analogy_llms: dict | None = None, conversion_llm=None, reminder_sense=None, link_screen_llm=None,
               link_generate_llm=None, link_check_llm=None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = app.state
        if st.extractor is None and settings.concept_idf.exists():
            try:
                st.extractor = await run_in_threadpool(
                    ConceptExtractor, EXTRACT_PROFILES[EXTRACT_PROFILE].concepts, Idf.load(settings.concept_idf),
                    settings.concept_cache)
            except StaleIdfError as e:   # 다른 설정으로 만든 IDF 로 조용히 돌지 않고, 준비되지 않은 상태로 둔다
                log.error("추출기를 만들지 못했다: %s", e)
        if st.typer is None and settings.relation_llm:
            from app.services.llm import make_llm
            from app.services.relations import RelationTyper
            try:
                cfg = role_llm_config("relation", "low")     # 문장 속 관계 유형 고르기는 짧은 판단이라 effort low
                if cfg is None:
                    raise ValueError("관계 LLM 제공자가 없다 (AI_RELATION_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                llm = make_llm(cfg)
                st.typer = RelationTyper(llm, settings.relation_cache)
                if st.concept_filter is None:          # 개념 거르기도 같은 관계 LLM (짧은 판단, effort low)
                    from app.services.concepts.filter_llm import ConceptFilter
                    st.concept_filter = ConceptFilter(
                        llm, settings.relation_cache / "concepts" if settings.relation_cache else None)
                log.info("관계 판정 LLM: %s · %s", cfg.provider, cfg.model)
            except Exception as e:      # 설정이 틀리면 hybrid profile 만 준비되지 않은 상태로 둔다
                log.error("관계 판정 LLM 을 만들지 못했다: %s", e)
        if st.fact_extractor is None and settings.relation_llm:
            from app.services.derive.extract_llm import FactExtractor
            from app.services.llm import make_llm
            try:
                cfg = role_llm_config("facts", "medium")       # 문장 → 구조화 사실: 관계 고르기보다 판단이 길다
                if cfg is None:
                    raise ValueError("사실 추출 LLM 제공자가 없다 (AI_FACTS_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                st.fact_extractor = FactExtractor(make_llm(cfg), settings.relation_cache / "facts"
                                                  if settings.relation_cache else None)
                log.info("사실 추출 LLM: %s · %s · effort %s", cfg.provider, cfg.model, cfg.effort)
            except Exception as e:      # facts-llm-3 만 준비되지 않은 상태로 둔다
                log.error("사실 추출 LLM 을 만들지 못했다: %s", e)
        if st.soundness_judge is None and settings.verify_llm:
            from app.services.derive.sound_llm import SoundnessJudge
            from app.services.llm import make_llm
            try:
                cfg = role_llm_config("sound", "medium")       # 결론이 맞는 지식인가: 짧지만 지식 판단이라 medium
                if cfg is None:
                    raise ValueError("soundness LLM 제공자가 없다 (AI_SOUND_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                st.soundness_judge = SoundnessJudge(make_llm(cfg), settings.verify_cache / "soundness"
                                                    if settings.verify_cache else None)
                log.info("soundness 판정 LLM: %s · %s · effort %s", cfg.provider, cfg.model, cfg.effort)
            except Exception as e:      # derive-sound-1 만 준비되지 않은 상태로 둔다
                log.error("soundness 판정 LLM 을 만들지 못했다: %s", e)
        if st.chat is None and settings.chat_llm:
            try:
                import os

                import anthropic
                from dataclasses import replace

                from app.services.chat import DEFAULT_MODEL, ChatService
                cfg = role_llm_config("chat", "low")
                if cfg is None:
                    raise ValueError("챗봇 LLM 제공자가 없다 (AI_CHAT_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                if cfg.provider != "anthropic":
                    raise ValueError(f"챗봇은 anthropic 제공자만 쓴다 (지금 {cfg.provider})")
                if not any(os.environ.get(n) for n in ("AI_CHAT_LLM_MODEL", "AI_LLM_MODEL")):
                    cfg = replace(cfg, model=DEFAULT_MODEL)        # 모델을 따로 정하지 않았으면 챗봇은 작은 모델
                st.chat = ChatService(anthropic.AsyncAnthropic(api_key=cfg.api_key, max_retries=0, timeout=cfg.timeout), cfg.model, cfg.effort)
                log.info("챗봇 LLM: %s · %s · effort %s", cfg.provider, cfg.model, cfg.effort)
            except Exception as e:      # /chat 만 준비되지 않은 상태로 둔다
                log.error("챗봇 LLM 을 만들지 못했다: %s", e)
        if st.student is None:
            try:
                from app.services.concepts.student import Student
                st.student = Student.load()
            except Exception as e:      # extract-student-1 만 준비되지 않은 상태로 둔다
                log.error("학생 개념 선택기를 읽지 못했다: %s", e)
        if st.concept_llm is None and settings.concepts_llm:
            try:
                from app.services.concepts.llm_concepts import ConceptLLM
                from app.services.llm import make_llm
                cfg = role_llm_config("concepts", "medium")      # 노트 전체를 읽고 개념을 뽑는다 (정확도는 medium 에서 잰 값)
                if cfg is None:
                    raise ValueError("개념 LLM 제공자가 없다 (AI_CONCEPTS_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                import os

                from dataclasses import replace
                if cfg.provider == "anthropic" and not any(os.environ.get(n) for n in ("AI_CONCEPTS_LLM_MODEL", "AI_LLM_MODEL")):
                    cfg = replace(cfg, model="claude-sonnet-5-5")      # 모델을 따로 정하지 않았으면 Sonnet: 정확도는 Opus 와 같거나 낫고 더 빠르다 (docs/eval/concept-student.md)
                st.concept_llm = ConceptLLM(make_llm(cfg))
                log.info("개념 LLM: %s · %s · effort %s", cfg.provider, cfg.model, cfg.effort)
            except Exception as e:      # extract-llm-1 만 준비되지 않은 상태로 둔다
                log.error("개념 LLM 을 만들지 못했다: %s", e)
        if st.student_judge is None and settings.decisions_judge:
            try:
                import os

                import openai

                from app.services.concepts.judge import DEFAULT_MODEL, DecisionsJudge, StudentJudge
                if st.student is None:
                    raise ValueError("학생 개념 선택기가 없다")
                model = os.environ.get("AI_DECISIONS_MODEL", DEFAULT_MODEL)
                # 요청 두 개가 동시에 나가고 전체 처리 제한(REQUEST_TIMEOUT_S) 안에 끝나야 한다: 시간 제한 30초, 재시도 1번
                client = openai.OpenAI(max_retries=1, timeout=30.0)
                st.student_judge = StudentJudge(st.student, DecisionsJudge(client, model))
                log.info("Decisions 판정: %s", model)
            except Exception as e:      # extract-student-decisions-1 만 준비되지 않은 상태로 둔다
                log.error("Decisions 판정을 만들지 못했다: %s", e)
        if st.pair_relations is None and settings.decisions_judge:
            try:
                import os

                import openai

                from app.services.concepts.judge import DEFAULT_MODEL
                from app.services.relations.pairs import DecisionsPairs, PairModel, PairRelations
                client = openai.OpenAI(max_retries=1, timeout=30.0)
                st.pair_relations = PairRelations(DecisionsPairs(client, os.environ.get("AI_DECISIONS_MODEL", DEFAULT_MODEL)), PairModel.load())
                log.info("관계 분류기: %s", st.pair_relations.version)
            except Exception as e:      # *-pairs-1 profile 만 준비되지 않은 상태로 둔다
                log.error("관계 분류기를 만들지 못했다: %s", e)
        if st.external_finder is None and settings.external_llm:
            try:
                from app.services.links.external import ExternalKnowledgeFinder, SourceJudge
                from app.services.llm import make_llm
                cfg = role_llm_config("external", "medium")      # 검색하고 출처를 고르는 호출 (개발용 지식 생성과 같은 설정)
                if cfg is None:
                    raise ValueError("외부 지식 LLM 제공자가 없다 (AI_EXTERNAL_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                if cfg.provider != "anthropic":
                    raise ValueError(f"외부 지식은 anthropic 제공자만 쓴다 (지금 {cfg.provider})")
                jcfg = role_llm_config("verify", "low")          # 출처 판정은 검증 LLM 과 같은 설정 (제목·URL 만 보는 짧은 판단)
                if jcfg is None:
                    raise ValueError("출처 판정 LLM 제공자가 없다 (AI_VERIFY_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                st.external_finder = ExternalKnowledgeFinder(make_llm(cfg), SourceJudge(make_llm(jcfg)))
                log.info("외부 지식 LLM: %s · %s · effort %s (출처 판정 %s)", cfg.provider, cfg.model, cfg.effort, jcfg.model)
            except Exception as e:      # /external-knowledge 만 준비되지 않은 상태로 둔다
                log.error("외부 지식 LLM 을 만들지 못했다: %s", e)
        if st.explainer is None and settings.explain_llm:
            from app.services.llm import make_llm
            from app.services.reasoning.explain_llm import ExplainLLM
            try:
                cfg = explain_llm_config()
                if cfg is None:
                    raise ValueError("설명 LLM 제공자가 없다 (AI_EXPLAIN_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                st.explainer = ExplainLLM(make_llm(cfg), settings.explain_cache)
                log.info("설명 생성 LLM: %s · %s · effort %s", cfg.provider, cfg.model, cfg.effort)
            except Exception as e:      # explain-llm-8 만 준비되지 않은 상태로 둔다
                log.error("설명 생성 LLM 을 만들지 못했다: %s", e)
        if (st.edge_judge is None or st.explanation_judge is None or st.merge_judge is None) and settings.verify_llm:
            from app.services.llm import make_llm
            from app.services.reasoning.entailment_llm import EdgeJudge
            from app.services.reasoning.explanation_llm import ExplanationJudge
            from app.services.reasoning.identity_llm import MergeJudge
            try:
                cfg = role_llm_config("verify", "low")
                if cfg is None:
                    raise ValueError("검증 LLM 제공자가 없다 (AI_VERIFY_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                llm = make_llm(cfg)
                st.edge_judge = st.edge_judge or EdgeJudge(llm, settings.verify_cache)
                st.explanation_judge = st.explanation_judge or ExplanationJudge(
                    llm, settings.verify_cache / "explanations" if settings.verify_cache else None)
                st.merge_judge = st.merge_judge or MergeJudge(
                    llm, settings.verify_cache / "merges" if settings.verify_cache else None)
                log.info("검증 LLM (간선·설명·병합): %s · %s · effort %s", cfg.provider, cfg.model, cfg.effort)
            except Exception as e:      # edges-llm-1, explanation-hybrid-2, merge-hybrid-1 만 준비되지 않은 상태로 둔다
                log.error("검증 LLM 을 만들지 못했다: %s", e)
        if settings.analogy_llm:
            from app.services.analogy.client import AnalogyLLM
            for role in ANALOGY_ROLES:                 # 단계마다 따로 정한다: 검사 모델은 대응 작성 모델과 달라야 한다
                if getattr(st, f"analogy_{role}") is not None:
                    continue
                try:
                    cfg = role_llm_config(f"analogy_{role}", "medium")
                    if cfg is None:
                        raise ValueError(f"비슷한 개념 {role} LLM 제공자가 없다 (AI_ANALOGY_{role.upper()}_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                    setattr(st, f"analogy_{role}", AnalogyLLM(cfg))
                    log.info("비슷한 개념 %s LLM: %s · %s · effort %s", role, cfg.provider, cfg.model, cfg.effort)
                except Exception as e:      # analogy-<role>-llm-1 만 준비되지 않은 상태로 둔다
                    log.error("비슷한 개념 %s LLM 을 만들지 못했다: %s", role, e)
            same = getattr(st, "analogy_map", None), getattr(st, "analogy_verify", None)
            if None not in same and (same[0].provider, same[0].model) == (same[1].provider, same[1].model):
                log.warning("비슷한 개념 검사 모델이 대응 작성 모델과 같다. 검사 요청은 422 UNSUPPORTED_PROFILE 이 된다")
        if settings.conversion_llm and st.conversion_handwriting is None:
            try:
                st.conversion_handwriting = converter_from_env()
                log.info("쪽 변환 LLM: %s · %s · effort %s", st.conversion_handwriting.llm.provider, st.conversion_handwriting.llm.model,
                         st.conversion_handwriting.llm.config.effort)
            except Exception as e:      # conversion-handwriting-llm-1 만 준비되지 않은 상태로 둔다 (503)
                log.error("쪽 변환 LLM 을 만들지 못했다: %s", e)
        if settings.reminder_sense_llm and st.reminder_sense is None:
            try:
                from app.services.reminder.sense import judge_from_env
                st.reminder_sense = judge_from_env()          # 키워드 추출의 Decisions 판정(decisions_judge)과 따로 만든다
                log.info("알림 다른 뜻 판정 Decisions: %s", st.reminder_sense.model)
            except Exception as e:      # reminder-sense-decisions-1 만 준비되지 않은 상태로 둔다 (503)
                log.error("알림 다른 뜻 판정을 만들지 못했다: %s", e)
        if settings.link_cards_llm and st.link_screen is None:
            try:
                from app.services.llm import make_llm
                cfg = role_llm_config("link_screen", "low")       # 쌍마다 라벨 하나를 고르는 짧은 판단 (/dev 선별과 같은 effort)
                if cfg is None:
                    raise ValueError("연결형 카드 선별 LLM 제공자가 없다 (AI_LINK_SCREEN_LLM_PROVIDER, AI_LLM_PROVIDER 또는 ANTHROPIC_API_KEY)")
                st.link_screen = contract_screen(make_llm(cfg))
                log.info("연결형 카드 선별 LLM: %s · %s · effort %s", cfg.provider, cfg.model, cfg.effort)
            except Exception as e:      # link-screen-llm-1 만 준비되지 않은 상태로 둔다 (503)
                log.error("연결형 카드 선별 LLM 을 만들지 못했다: %s", e)
        if settings.link_cards_llm:
            try:
                link_cards_api.prepare_state(app)             # 카드 만들기의 생성·확인 LLM (AI_LINK_GENERATE_LLM_* · AI_LINK_CHECK_LLM_*)
            except Exception as e:      # link-card-llm-1 만 준비되지 않은 상태로 둔다 (503)
                log.error("연결형 카드 만들기 LLM 을 준비하지 못했다: %s", e)
        for pid in settings.embedding_profiles:
            if pid in st.embedders:
                continue
            if pid not in EMBEDDING_PROFILES:
                log.error("알 수 없는 임베딩 profile: %s", pid)
                continue
            try:
                st.embedders[pid] = await run_in_threadpool(load_embedder, pid)
            except Exception as e:      # 모델을 못 올리면 그 profile 만 준비되지 않은 상태로 둔다
                log.error("임베딩 profile %s 적재 실패: %s", pid, e)
        yield

    app = FastAPI(title="CAPSTONE 내부 BE–AI API", version="0.1.0", lifespan=lifespan,
                  docs_url=f"{API_PREFIX}/docs", openapi_url=f"{API_PREFIX}/openapi.json", redoc_url=None)
    app.state.settings = settings
    app.state.extractor = extractor
    app.state.typer = typer
    app.state.explainer = explainer
    app.state.edge_judge = edge_judge
    app.state.explanation_judge = explanation_judge
    app.state.merge_judge = merge_judge
    app.state.concept_filter = concept_filter
    app.state.fact_extractor = fact_extractor
    app.state.soundness_judge = soundness_judge
    app.state.chat = chat
    app.state.external_finder = external_finder
    app.state.student = student
    app.state.concept_llm = concept_llm
    app.state.student_judge = student_judge
    app.state.pair_relations = pair_relations
    # 비슷한 개념 추천은 스위치(AI_ANALOGY_LLM)가 켜졌을 때만 준비된다. 꺼져 있으면 주입한 것도 쓰지 않는다 (profile 이 준비되지 않아 503)
    on = settings.analogy_llm
    app.state.analogy_segment = True if on else None            # 문단 분할은 모델이 없다
    for role in ANALOGY_ROLES:
        setattr(app.state, f"analogy_{role}", (analogy_llms or {}).get(role) if on else None)
    # 비슷한 개념 추천이 동시에 내보내는 LLM 호출 수 (프로세스 전체). 한 요청이 문단마다 동시에 부르므로 요청 수(inflight)와 따로 묶는다
    app.state.analogy_llm_slots = threading.BoundedSemaphore(max(1, settings.analogy_llm_max_concurrency))
    # 쪽 이미지 변환은 스위치(AI_CONVERSION_LLM)가 켜졌을 때만 준비된다. 꺼져 있으면 주입한 것도 쓰지 않는다 (profile 이 준비되지 않아 503)
    app.state.conversion_handwriting = PageConverter(conversion_llm) if settings.conversion_llm and conversion_llm is not None else None
    # 알림 다른 뜻 판정은 스위치(AI_REMINDER_SENSE_LLM)가 켜졌을 때만 준비된다. 꺼져 있으면 주입한 것도 쓰지 않는다 (profile 이 준비되지 않아 503)
    app.state.reminder_sense = reminder_sense if settings.reminder_sense_llm else None
    # 연결형 카드는 스위치(AI_LINK_CARDS_LLM)가 켜졌을 때만 준비된다. 꺼져 있으면 주입한 것도 쓰지 않는다 (profile 이 준비되지 않아 503)
    # 개념 문장 뽑기는 모델을 부르지 않고 학생 모델과 추출기만 쓰지만 같은 스위치를 따른다
    on = settings.link_cards_llm
    app.state.link_sentences = True if on else None
    app.state.link_screen = contract_screen(link_screen_llm) if on and link_screen_llm is not None else None
    app.state.link_generate = link_generate_llm if on else None
    app.state.link_check = link_check_llm if on else None
    app.state.link_generate_provider = getattr(link_generate_llm, "provider", None) if on else None
    app.state.link_card = None                     # prepare_state 가 정한다 (link-card-llm-1 이 준비됐는가)
    app.state.link_card_slots = None
    app.state.pipeline_override = None             # PUT /pipeline 로 정한 기본 (메모리에만)
    app.state.embedders = dict(embedders or {})
    app.state.inflight = asyncio.Semaphore(settings.max_inflight)
    app.state.kiwi_lock = threading.Lock()
    app.state.embed_lock = threading.Lock()

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        """모든 응답에 X-Request-Id. 누락·형식 오류면 새 UUID 로 추적하고 라우트에서 400 을 낸다."""
        rid = request.headers.get("x-request-id")
        valid = bool(rid and UUID_RE.match(rid))
        request.state.request_id = rid if valid else new_request_id()
        request.state.request_id_valid = valid
        try:
            response = await call_next(request)
        except AiError as e:
            return error_response(e, request.state.request_id)
        response.headers["X-Request-Id"] = request.state.request_id
        return response

    install_handlers(app)
    for router in (extract.router, embeddings.router, reasoning.router, links.router, derive.router, chat_api.router, external_api.router, analogy_api.router, conversion_api.router, reminder_api.router, link_sentences_api.router, link_cards_api.router, pipeline_api.router, health.router):
        app.include_router(router, prefix=API_PREFIX)
    if settings.dev_ui:                 # 개발용 playground. 로컬 노트를 읽으므로 배포에서는 켜지 않는다
        from pathlib import Path

        from fastapi.staticfiles import StaticFiles

        from app.dev.router import router as dev_router
        app.mount("/dev/static", StaticFiles(directory=Path(__file__).parent / "dev" / "static"), name="dev-static")
        app.include_router(dev_router)
    return app


app = create_app()
