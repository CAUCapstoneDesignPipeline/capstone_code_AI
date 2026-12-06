"""비슷한 개념 추천 (계약 api/ai-openapi.yaml 의 /analogy/* 와 /verifications/analogies).

  segment       노트 → 제목 단위 문단 (결정적)
  hypotheses    문단 → 구조 요약 + 다른 주제의 대응 개념 글 (LLM)
  rank          질의 문단 + 후보 문단 → 구조가 같은 순서 (LLM)
  mapping       문단 쌍 → 대응 카드, 근거를 원문과 대조 (LLM + 규칙)
  verify        카드 → 다른 모델의 판정 (LLM)
  client        위 LLM 단계가 쓰는 글 → 글 호출 (제공자 공용)
"""
