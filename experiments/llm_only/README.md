# 새 지식 제안이 적은 까닭: 관계·검증 단계별 측정 (2026-12-07)

노트마다 새 지식 제안이 거의 나오지 않는 까닭을 찾으려고, 운영과 같은 흐름(`app.client.suggest_knowledge`)을
같은 노트 묶음에 두 설정으로 돌리고, 설명까지 간 경로를 사람이 하듯 하나씩 읽어 등급을 매겼다.

- 노트: `data/private/notes` 141개 중 seed 7 로 50개, 그중 25개를 분석 노트로 (후보는 나머지 49개)
- 도구: [`pipeline_compare.py`](pipeline_compare.py). Anthropic SDK 호출을 감싸 토큰을 세고 비용 상한을 넘으면 멈춘다
- 모델: 모든 LLM 단계 `claude-opus-5-5`
- 결과(노트 문장 포함)는 `data/private/compare/` 에만 있다

## 1. 관계: 규칙만으로는 경로가 없다

| | A: 운영 (`links-det-1`·`edges-det-1`·`explanation-det-3`) | B: LLM 관계·간선 (`links-hybrid-1`·`edges-llm-2`·`explanation-det-3`) |
|---|---|---|
| 노트마다 연결 노트 | 4.2 | 4.2 |
| 경로가 있는 분석 노트 | 0 / 25 | 22 / 25 |
| 경로 (설명 전 후보 풀) | 0 | 171 |
| 설명한 경로 (노트마다 최대 2) | 0 | 42 |
| 보여 준 제안 | **0** | **2** |
| 노트마다 시간 | 0.2초 | 13.8초 (관계 캐시가 찬 상태) |
| 노트마다 비용 | $0 | 약 $0.09 + 노트 관계를 처음 판정할 때 약 $0.10 |

규칙 관계(단서 말)만으로는 두 노트를 잇는 A→B→C 경로가 하나도 없었다. 관계를 LLM 으로 보태면 경로는 생기지만
설명한 42개 중 2개만 통과했다.

B 를 캐시 없이 처음 돌렸을 때는 모든 요청이 115초 제한에 걸려 504 였다. `links-hybrid-1` 이 요청마다 후보 노트 50개의
관계를 한 묶음씩 차례로 판정했고, 시간 초과 뒤에도 thread 가 계속 판정했다 (결과 없이 $5.11). → §4 의 수정.

## 2. 무엇이 막는가

설명한 42개의 보류 이유 (하나에 여러 개):

| 이유 | 수 |
|---|---|
| 설명에 애매한 주장이나 빈 단계가 있다 (`explanation-det-3` uncertain) | 27 |
| 합성 규칙이 없다 | 26 |
| 간선 근거가 관계를 분명히 말하지 않는다 (edges unknown) | 19 |
| 매개 개념이 같은지 애매하다 | 18 |

`explanation-det-3` 의 uncertain 27개는 **모두 합성 규칙이 없다는 것 하나**에서 나왔다. 결정적 검사는 전제마다
"근거에 두 개념이 나온다"만 보므로 전제는 42개 모두 통과했다. 즉 설명 검증은 규칙 유무를 한 번 더 세고 있었다.

전체 경로 258개 중 합성 규칙이 있는 것은 39개(15%)뿐이다. 많은 유형 쌍(`requires + contrasts_with`,
`used_for + requires`, `part_of + requires` …)은 건전한 합성 결과 유형이 없다.

## 3. 등급과 단계별 판정

42개를 읽고 등급을 매겼다 (평가자 1명, 같은 모델 계열이라 LLM 판정과 치우침이 겹칠 수 있다. 참고용).

- good (맞고, 두 노트를 합쳐야 나오고, 쓸모 있다) 9
- ok (맞지만 얕다) 11
- weak (뻔하거나 억지) 8
- bad (틀리거나 동음이의로 엮음) 14

| 판정을 통과한 비율 | good | ok | weak | bad |
|---|---|---|---|---|
| 합성 규칙 있음 | **0/9** | 8/11 | 2/8 | 6/14 |
| 매개 개념 같음 (`bridges`) | 6/9 | 6/11 | 2/8 | 9/14 |
| 두 간선 모두 entailed (`edges-llm-2`) | 7/9 | 3/11 | 8/8 | 5/14 |
| `explanation-det-3` pass | 0/9 | 7/11 | 2/8 | 5/14 |

**합성 규칙은 좋은 제안을 하나도 통과시키지 않았다.** 좋은 제안은 대부분 대비·조건 경로다
(Apriori ↔ ECLAT → TID list: "반복 DB 스캔의 차이는 TID list 에서 갈린다", Black-Box ↔ White-Box → Dynamic Test,
Verification 이 보는 process 가 제품 품질을 정한다). `contrasts_with` 는 합성 규칙이 없다. 규칙이 있는 경로는
분류 계층을 따라 올라가는 뻔한 결론이 많았다 ("Language Model 도 모델이니까 Overfitting 이 생긴다").
통과한 2개 중 하나는 틀렸다 (`-executable` 은 `find` 의 옵션인데 `ls` 옵션이라고 했다).

LLM 설명 판정(`explanation-hybrid-2`, 39개 캐시)은 내용을 본다. bad 12개 중 4개를 fail 로 막고 good 은 하나도 fail 하지
않았다 (`-executable` 오류도 잡았다). 다만 합성 규칙이 없으면 결론을 무조건 uncertain 으로 두어, good 8개가 모두
그 이유 하나로 보류됐다.

판정 조합을 바꿨을 때 보여 줄 제안 (같은 39개):

| 조합 | 보여 줌 | good | ok | weak | bad |
|---|---|---|---|---|---|
| 지금 (규칙 + 모든 판정) | 2 | 0 | 1 | 0 | 1 |
| LLM 설명 판정, 규칙 천장 없음 | 15 | 6 | 5 | 1 | 3 |
| 위 + 두 간선 entailed | **8** | 4 | 3 | 1 | **0** |
| 위 + 매개 같음 (BE 의 흐름) | 6 | 3 | 2 | 1 | 0 |

## 4. 바꾼 것

- `explanation-hybrid-3`: hybrid-2 와 같은 LLM 판정이지만 합성 규칙이 없는 결론을 규칙 때문에 uncertain 으로 두지 않는다.
  규칙은 결론의 관계 유형(A→C)만 정한다. 결정적 profile(det-3)은 내용을 보지 못하므로 그대로 규칙을 요구한다.
- `app.client.decide`: 검증 profile 이 규칙을 요구하지 않으면 규칙 없음을 보류 이유로 세지 않는다. 기본 검증 profile 은 hybrid-3.
- 관계 판정(`RelationTyper`, `build_corpus`):
  - 캐시만 읽어 색인을 만들고, 캐시에 없는 쌍을 모아 **형태소 분석 잠금 밖에서** 묶음 6개씩 동시에 판정한다 (전에는 잠금 안에서
    노트마다 차례로 불러 다른 요청까지 막았다)
  - 분석하는 노트의 쌍을 먼저 보낸다
  - `AI_LINKS_TYPING_SECONDS`(기본 60초)가 지나면 새 묶음을 보내지 않는다. 보낸 묶음만 끝까지 받아 캐시에 둔다.
    판정 못 한 쌍은 그 요청에서 규칙 관계만 쓰고 memo 에 두지 않는다 (다음 요청이 다시 판정). 504 를 내지 않는다
  - `/extract` 의 관계 판정도 묶음을 동시에 보낸다

## 5. BE 에서 켜려면

BE(`GraphAnalysisPipeline`)는 경로 두 단계가 `/extract` 관계에 있어야 경로로 쓰고, 합성 규칙이 없는 경로는 간선 검증 전에
보류한다. 다음이 함께 필요하다.

1. profile: EXTRACT `extract-hybrid-2` (같은 관계 캐시를 쓰므로 노트를 분석할 때 그 노트의 관계가 한 번 판정된다),
   LINKS `links-hybrid-1`, EDGES `edges-llm-2`, VERIFY `explanation-hybrid-3`. 운영 증명(attestation)에 이 profile 들이 있어야 한다
2. BE 코드: VERIFY 가 규칙을 요구하지 않는 profile 이면 `proposedTypeCode` 가 없는 경로도 간선·설명 검증까지 보내고,
   통과하면 추천에 넣는다 (지금은 `detail.hypothesis = proposedTypeCode 없음` 이라 추천에서 빠진다)

## 다시 돌리기

```bash
uv run --env-file .env python experiments/llm_only/pipeline_compare.py --arm A
uv run --env-file .env python experiments/llm_only/pipeline_compare.py --arm B --cap 3 --max-paths 2
```

노트 원문이 LLM 제공자로 나간다. B 는 처음(캐시 없이) 약 $0.2/노트, `--cache <폴더>` 로 이전 판정을 다시 쓰면 $0 에 가깝다.
