# AI 서버 배포 (Docker)

기존 AWS 구성은 [서버 아키텍처](../../capstone_docs/architecture/server-architecture.md)의 같은 EC2 host 별도 컨테이너 예시다. GCP 목표는 [GCP 계획](../../capstone_docs/development/gcp-infrastructure-plan.md)의 서울 private AI VM `e2-standard-4`(4 vCPU·16 GiB)다. 두 환경의 네트워크·비밀 주입 방식을 혼용하지 않는다.

GCP 운영 경로는 `deploy/gcp/host_driver.py`가 release별 Compose를 생성하고 host 설치·수동 workflow가 이를 실행한다. 이 경로에 CPU 3.5·메모리 10GiB·동시성 1을 적용하고, 임베딩 계산 스레드 수(`OMP_NUM_THREADS`)는 CPU 제한의 정수 부분인 3으로 넘긴다. 아래 AWS 예시는 별도이며 실제 GCP 배포·모델 부하 인수는 아직 수행하지 않았다.

## 운영 배포

운영 AI 는 GitHub Release 를 게시하면 배포된다. 태그는 `v` 로 시작하고 `develop` 에 있는 커밋이어야 한다.
`develop` 에 병합하는 것만으로는 배포되지 않는다. `.github/workflows/release.yml` 이 CI 를 돌린 뒤
[capstone_deploy](https://github.com/CAUCapstoneDesignPipeline/capstone_deploy) 의 워크플로를 부르고, 그쪽이
이미지 게시와 호스트 교체를 한다.

- 되돌리기: Actions → Release → Run workflow → `rollback`
- 설정 변경(provider key 버전, 모델, 동시 처리 수 등): capstone_deploy 의 `config/ai.json` 을 PR 로 고친 뒤 `config` 로 실행

호스트 도구(`deploy/gcp/` 의 `manifest.py`, `release.py`, `host_driver.py`, `observe.py`)는 이 저장소에 남아 있고
배포가 갱신하지 않는다. 아래 "GCP 이미지 발행 준비" 부터는 처음 구축할 때의 기록이다. 거기 나오는
`gcp-publish-image.yml`, `gcp-deploy.yml`, `submit.py`, `publish_preflight.py` 와 저장소 안의 release manifest 는 지금 없다.

## 이미지

```bash
docker build -t capstone-ai --build-arg SOURCE_REVISION=$(git rev-parse HEAD) .
```

- 의존성은 `uv.lock` 그대로 설치한다 (`uv sync --frozen --no-dev`). Python 3.11, non-root(uid 10001), 약 690 MB (대부분 Kiwi 형태소 모델).
- 이미지에 **넣지 않는 것**: `data/`(노트·IDF·캐시), `.env`·API 키, 개발용 playground(`app/dev`). `.dockerignore` 가 허용 목록이다.
- 임베딩 모델(e5)을 쓰려면 `--build-arg UV_EXTRAS="--extra embeddings"` (torch 포함, 이미지가 커진다). 기본은 넣지 않는다.
- 운영 이미지의 시작값은 uvicorn worker 1개·`AI_MAX_INFLIGHT=1`이다. 초과 요청은 429 `AI_BUSY`로 거부한다. GCP 호스트 도구는 release manifest의 선택 칸 `runtime.maxInflight`(1~8)을 이 값으로 넘기고, 칸이 없으면 1을 쓴다. BE는 분석 호출을 `capstone.ai.client.max-concurrent`개까지 동시에 보내고 챗봇 스트림은 따로 한 자리를 쓰므로, 이 값은 BE 동시 호출 수보다 하나 크게 둔다. GCP 운영 컨테이너의 CPU 3.5개·메모리 10 GiB는 실행 옵션/Compose에서 지정하며 Dockerfile만으로 강제되지 않는다.
- 로컬 개발은 `.env.example`의 동시성4와 코드의 미설정 기본8을 유지한다. 운영에서는 개발 환경 파일을 그대로 전달하지 않는다.
- `HEALTHCHECK` 는 `/internal/v1/health/live` 를 서비스 토큰으로 부른다 (`deploy/healthcheck.py`).

## 실행할 때 주는 것

| 환경 변수 / 파일 | 필수 | 설명 |
| --- | --- | --- |
| `AI_SERVICE_TOKEN` | 예 | BE 서비스 secret (256-bit 이상 무작위). 운영에서는 SSM 의 `CAPSTONE_AI_SERVICE_TOKEN` 을 이 이름으로 넣는다. 없으면 모든 요청 503 |
| `ANTHROPIC_API_KEY` | 예 | 지식 제안(`explain-llm-8`)은 항상 LLM 이 쓴다. 없으면 `/explanations` 만 503, 나머지는 동작 |
| IDF 파일 → `/run/ai/idf.json` (읽기 전용 mount) | 예 | 개념 점수의 기준 통계. 없거나 코드와 맞지 않으면 추출 profile 이 준비되지 않아 readiness 503 |
| `/var/cache/ai` volume | 권장 | 추출·관계·LLM 설명 캐시. 같은 입력의 LLM 호출을 다시 과금하지 않는다 |
| `AI_EXPLAIN_LLM_MODEL` / `AI_EXPLAIN_LLM_EFFORT` | 아니오 | 기본 `claude-opus-5-5`, `medium` |
| `AI_RELATION_LLM=1` | 권장 | 관계를 LLM 으로 보탠다 (`extract-hybrid-2`, `links-hybrid-1`). 끄면 노트 사이 경로가 거의 없다. effort 기본 `low`. 계산용 사실 추출 `facts-llm-3` 도 이것으로 켜진다 (effort 기본 `medium`, `AI_FACTS_LLM_*`) |
| `AI_LINKS_TYPING_SECONDS` / `AI_LINKS_TYPING_WORKERS` | 아니오 | `links-hybrid-1` 한 요청이 캐시에 없는 관계를 판정하는 시간(기본 60초)과 동시에 보내는 묶음 수(기본 6). 시간이 지나면 남은 쌍은 그 요청에서 규칙 관계만 쓴다 |
| `AI_VERIFY_LLM` | 아니오 | 기본 1. LLM 간선 검증 `edges-llm-1`·`edges-llm-2`, LLM 설명 검증 `explanation-hybrid-2`·`explanation-hybrid-3`, LLM 병합 판정 `merge-hybrid-1` (effort `low`), 조건부 결론 판정 `derive-sound-1` (effort `medium`, `AI_SOUND_LLM_*`) |
| `AI_CHAT_LLM=1` | 아니오 | 챗봇 `POST /internal/v1/chat` ([chat-api.md](chat-api.md)). **기본 꺼짐** — provider key 가 있어도 저절로 켜지지 않는다. 모델은 `AI_CHAT_LLM_PROVIDER`·`_MODEL`·`_EFFORT` (기본 `claude-sonnet-5-5`, `low`). 스트림 하나가 처리 자리(`AI_MAX_INFLIGHT`) 하나를 끝날 때까지 쓴다 |
| `AI_EXTERNAL_LLM=1` | 아니오 | 외부 지식 `POST /internal/v1/external-knowledge` ([external-knowledge.md](external-knowledge.md), 웹 검색 한 번). **기본 꺼짐** — 사용자 데이터가 검색 제공자로 나가므로 보존 계약 승인 뒤 명시적으로 켠다. 모델은 `AI_EXTERNAL_LLM_PROVIDER`(anthropic 만)·`_MODEL`·`_EFFORT` (기본 effort `medium`), 출처 판정은 `AI_VERIFY_LLM_*` |
| `AI_CONCEPTS_LLM=1` | 아니오 | `extract-llm-1` (LLM 이 노트를 읽고 개념을 뽑는다, [concept-student.md](eval/concept-student.md)). **기본 꺼짐** — 노트 원문이 provider 로 나가고 호출마다 몇 초·비용이 든다. 모델은 `AI_CONCEPTS_LLM_PROVIDER`·`_MODEL`·`_EFFORT` (정하지 않으면 anthropic `claude-sonnet-5-5`, effort `medium`: 정확도를 잰 값. Opus 와 정확도가 같거나 높고 더 빠르다). 빠른 `extract-student-1` 은 이 설정과 무관하게 항상 켜진다 (모델 파일은 이미지에 들어 있다) |
| `AI_CONVERSION_LLM=1` | 아니오 | 쪽 이미지 변환 `POST /internal/v1/conversions/pages` ([평가](eval/handwriting-conversion.md)). **기본 꺼짐** — 쪽 이미지가 모델 제공자로 나가고 호출마다 비용이 든다. 꺼져 있으면 인증 뒤 503이고 기존 경로와 readiness는 그대로다. 모델은 `AI_CONVERSION_HANDWRITING_LLM_PROVIDER`·`_MODEL` (둘 다 있어야 한다. 다른 역할의 설정이나 코드의 기본 모델로 물러나지 않는다)·`_EFFORT` (기본 `medium`). 운영에서 켜는 조건은 아래 "쪽 이미지 변환을 운영에서 켜려면"에 있다. 설정이나 제공자 키가 없으면 켜져 있어도 이 경로만 503이다. 요청 본문 상한은 이 경로만 6 MiB이고 호출 하나가 처리 자리(`AI_MAX_INFLIGHT`) 하나를 끝날 때까지 쓴다 (쪽 하나에 중앙값 27초) |
| `AI_REMINDER_SENSE_LLM=1` | 아니오 | 알림 후보 쌍의 다른 뜻 판정 `POST /internal/v1/reminder/sense-decisions` ([평가](eval/reminder.md)). **기본 꺼짐** — 키워드·문장·과목 이름·노트 제목이 OpenAI 로 나가고 호출마다 비용이 든다. 꺼져 있으면 인증 뒤 503이고 기존 경로와 readiness는 그대로다. 이 경로는 늘 OpenAI Decisions 를 `OPENAI_API_KEY` 와 `AI_DECISIONS_MODEL`(기본 `gpt-6-luna`)로 부르며 분석의 제공자 설정으로 물러나지 않는다. 키워드 추출의 `AI_DECISIONS_JUDGE` 와 따로라서 한쪽을 켜거나 꺼도 다른 쪽은 그대로다. 키가 없으면 켜져 있어도 이 경로만 503이다. 운영에서 켜는 조건은 아래 "알림 다른 뜻 판정을 운영에서 켜려면"에 있다. 전체 처리 제한은 이 경로만 30초이고 요청 하나가 처리 자리(`AI_MAX_INFLIGHT`) 하나를 끝날 때까지 쓴다 |
| `AI_LINK_CARDS_LLM=1` | 아니오 | 연결형 카드의 쌍 선별·카드 만들기 (profile `link-screen-llm-1`·`link-card-llm-1`). **기본 꺼짐**. 문장 쌍이 모델 제공자로 나가고, 카드 만들기는 Anthropic 웹 검색을 쓴다. 모델은 선별 `AI_LINK_SCREEN_LLM_*`, 생성 `AI_LINK_GENERATE_LLM_*`, 확인 `AI_LINK_CHECK_LLM_*` (각각 `_PROVIDER`·`_MODEL`·`_EFFORT`). 운영에 올리는 순서는 아래 "연결형 카드를 운영에 올리려면"에 있다 |
| `AI_DECISIONS_JUDGE` (`0`/`1`, 없으면 `OPENAI_API_KEY` 가 있을 때 켜짐) | 아니오 | `extract-student-decisions-1` (학생 후보를 OpenAI Decisions API 가 판정, [concept-student.md](eval/concept-student.md)) 과 `extract-student-pairs-1` · `extract-student-decisions-pairs-1` (관계를 후보 쌍마다 Decisions 로 판정해 학습한 분류기로 고름, [relations.md](eval/relations.md)). **키가 있으면 기본 켜짐**(켜는 것은 profile 을 쓸 수 있게 할 뿐이고 노트 원문은 그 profile 이나 기본 파이프라인 `extract-default` 가 그것일 때 OpenAI 로 나간다; 끄려면 `0`) — 미리보기 API 라 모델은 `AI_DECISIONS_MODEL`(기본 `gpt-6-luna`)만 받으며, 노트 하나에 요청 두 개(관계 profile 은 하나 더, 입력 약 6만 토큰)가 분당 토큰 한도를 쓴다. 키는 `OPENAI_API_KEY`. **release manifest 계약은 아직 이 기능을 모른다**: manifest 의 provider 는 하나(키 하나)라서 OpenAI 가 아닌 release 에서는 이 기능을 켤 방법이 없다. 배포에서 쓰려면 manifest 에 OpenAI 키·플래그를 더하는 계약 변경이 먼저다 (지금은 로컬·개발 서버용). `AI_PIPELINE=<profile id>` 는 `extract-default` 가 가리킬 profile 을 못박는다 (바꾸는 API: [be-integration.md](be-integration.md)) |
| `AI_EMBEDDING_PROFILES` | 아니오 | 켤 임베딩 profile. 별칭 병합 후보 찾기는 `embeddings-bge-m3-1` (약 2 GB 메모리, [선택 근거](eval/alias-embeddings.md)). embeddings extra 로 빌드한 이미지만 |
| `AI_MAX_INFLIGHT`, `AI_LLM_TIMEOUT_SECONDS` | 아니오 | 동시성, LLM 한 번 호출 제한(기본 90초) |

## 쪽 이미지 변환을 운영에서 켜려면

지금 release manifest와 호스트 도구로는 켜지 못한다. 아래가 모두 갖춰져야 한다. 스위치를 켜지 않은 릴리즈는 지금과 같게 동작한다 (`AI_CONVERSION_LLM` 기본 0).

- **모델**: 측정(`eval/handwriting-conversion.md`)에서 기준을 넘은 조합은 google `gemini-4-neon`, 추론량 medium, 지시문 `handwriting-2`뿐이다. anthropic·openai 조합은 기준에 못 미쳤다. 운영 manifest의 `provider`는 하나(지금 anthropic)이고 키도 하나라, 역할마다 제공자와 키를 따로 정하는 manifest 변경이 먼저 필요하다. 그대로 켜면 측정에서 못 미친 조합으로 돈다.
- **manifest와 호스트 도구**: 선택 flag(`conversion`)와 역할 모델(`AI_CONVERSION_HANDWRITING_LLM_PROVIDER`·`_MODEL`·`_EFFORT`로 넘어갈 값)을 manifest 검증과 `host_driver`가 받아야 한다. 호스트 도구는 배포가 갱신하지 않으므로 고친 도구를 호스트에 다시 설치하고 manifest의 `bootstrapRevision`을 새 commit으로 맞춘다.
- **호스트 nginx**: 이 경로(`/internal/v1/conversions/pages`)만 요청 본문 6 MiB(6291456바이트)를 받아야 한다. 지금 호스트 설정은 모든 경로가 `client_max_body_size 2m`이라 4 MiB 이미지를 보내면 AI에 닿기 전에 413이다. 다른 경로의 2 MiB는 그대로 둔다.
- **동시 처리**: 요청 하나가 처리 자리(`runtime.maxInflight`) 하나를 끝날 때까지 쓴다 (쪽 하나에 중앙값 27초, 최대 61초). 분석이 쓰는 수에 BE가 동시에 보낼 쪽 호출 수를 더한 값 이상으로 올린다.
- **그 밖**: 제공자 시간 제한(`AI_LLM_TIMEOUT_SECONDS`, manifest 상한 90초)이 요청 전체 제한 115초보다 짧아, 90초를 넘는 쪽은 504가 된다.

## 알림 다른 뜻 판정을 운영에서 켜려면

지금 release manifest와 호스트 도구로는 켜지 못한다. 아래가 모두 갖춰져야 한다. 스위치를 켜지 않은 릴리즈는 지금과 같게 동작한다 (`AI_REMINDER_SENSE_LLM` 기본 0). BE 쪽 선행 조건과 전체 목록은 docs 저장소 `api/rules.md`의 "판정을 켜기 전에 갖출 것"에 있다.

- **키와 모델**: 이 경로는 분석의 제공자와 상관없이 늘 OpenAI Decisions를 부른다. 운영 manifest의 `provider`는 하나(지금 anthropic)이고 `secrets.providerKey`도 하나라서, 호스트 도구는 그 키를 제공자 이름의 환경 변수 하나로만 넣는다. OpenAI 키(`OPENAI_API_KEY`)와 `AI_DECISIONS_MODEL`을 분석 제공자 키와 따로 실을 수 있게 manifest 검증, `host_driver`, `secrets` 구성을 고치는 것이 먼저다. `provider`를 openai로 바꾸면 분석의 모든 역할이 OpenAI로 가므로 대신하지 못한다.
- **`AI_DECISIONS_JUDGE=0`**: OpenAI 키를 넣는 배포에서는 이 값을 명시한다. `AI_DECISIONS_JUDGE`가 `0`·`1`이 아니면 `app/core/config.py`가 `OPENAI_API_KEY` 유무로 정하므로, 값이 없으면 키를 넣는 것만으로 키워드 추출의 Decisions 판정(학생 판정, 관계 분류기)이 켜진다. 그러면 기본 파이프라인 `extract-default`의 첫 순위가 `extract-student-decisions-pairs-1`이 되어 노트 원문이 OpenAI로 나가고 분석 결과가 바뀐다. 호스트 도구는 지금 이 변수를 넣지 않는다. 판정 경로의 준비 여부는 이 값과 따로 스위치와 키로만 정해진다.
- **manifest와 호스트 도구**: 호스트 도구는 manifest의 `flags`를 `AI_<이름>_LLM`으로 옮긴다. `flags.reminder_sense`가 `AI_REMINDER_SENSE_LLM`이 되도록 `deploy/gcp/manifest.py`와 `host_driver.py`의 선택 flag 목록에 `reminder_sense`를 더해야 한다. 다른 선택 flag처럼 같은 이름의 모델·effort를 요구하지 않게(모델은 `AI_DECISIONS_MODEL`이다) 하고, flag가 없는 manifest에는 `AI_REMINDER_SENSE_LLM=0`을 명시하게 한다. 호스트 도구는 배포가 갱신하지 않으므로 고친 도구를 호스트에 다시 설치하고 manifest의 `bootstrapRevision`을 새 commit으로 맞춘다.
- **동시 처리**: 요청 하나가 처리 자리(`runtime.maxInflight`, 1~8) 하나를 끝날 때까지 쓴다. 측정에서 요청 하나는 중앙값 0.38초, 가장 긴 것이 0.81초라 오래 쥐지는 않는다. 분석이 쓰는 수에 BE가 동시에 보낼 판정 호출 수(기본 1)를 더한 값 이상으로 두고, 자리가 없으면 429 `AI_BUSY`이고 BE가 두 번까지 다시 부른다.

## 연결형 카드를 운영에 올리려면

manifest 의 선택 flag `link_cards` 가 `AI_LINK_CARDS_LLM` 이 되고, 역할 `link_screen`·`link_generate`·`link_check` 가 위의 역할별 모델 변수가 된다. flag 가 없거나 false 이면 호스트 도구가 `AI_LINK_CARDS_LLM=0` 을 명시한다. 켜려면 세 역할이 모두 고정되어 있어야 하고, 확인 모델은 생성 모델과 달라야 하며, 제공자는 anthropic 이어야 한다. 끈 채로는 이 검사를 하지 않는다.

호스트 도구는 배포가 갱신하지 않으므로 아래 순서를 지킨다. 옛 도구는 새 역할과 flag 가 든 manifest 를 거부하고, 도구와 manifest 의 `bootstrapRevision` 이 다르면 새 도구도 거부한다.

1. 이 도구 변경을 `develop` 에 병합한다.
2. AI VM 의 도구를 병합 commit 으로 다시 설치한다 (`install.sh reviewed-host.json <병합 commit>`, `/opt/capstone-ai/REVISION` 이 그 commit 이 된다).
3. 바로 이어서 capstone_deploy `config/ai.json` 의 `bootstrapRevision` 을 같은 commit 으로 바꾸고 세 역할의 모델과 `link_cards: false` 를 넣은 PR 을 병합한다. 2와 3 사이에 AI 배포를 돌리지 않는다.
4. AI 저장소의 Release 워크플로에서 `config` 로 반영한다. 이때는 꺼진 채로 들어간다.
5. 세 operation 이 든 이미지가 릴리즈된 뒤, 켤 때 `config/ai.json` 의 `link_cards` 를 true 로 바꾸는 PR 을 따로 내고 `config` 로 반영한다. 사용자에게 보이는지는 BE 의 기능 플래그가 정한다.

새 profile 은 비슷한 개념 추천과 같이 manifest 의 `profiles` 에 넣지 않는다. 그 목록은 readiness 에 모두 나와야 하는데, 꺼진 기능의 profile 은 나오지 않으므로 넣으면 배포가 멈춘다.

`AI_DEV_UI` 는 이미지에서 `0` 이고 playground 코드도 없다. 켜면 시작하지 못한다 (의도된 동작).

## IDF 만들기

IDF 는 **이미지와 같은 commit 의 코드로** 만든다 (추출 설정·코드 hash 가 IDF 에 기록되고, 다르면 서버가 쓰지 않는다).
노트 원문에서 나온 낱말 통계이므로 이미지·저장소에 넣지 않고 host 에만 둔다.

```bash
uv run ai concepts build-idf --notes <참고 노트 폴더> --out /srv/capstone/ai/idf.json
```

## 단독 실행 (확인용)

```bash
docker run -d --name capstone-ai -p 127.0.0.1:8000:8000 \
  --cpus=1.5 --memory=10g -e AI_MAX_INFLIGHT=1 \
  -e AI_SERVICE_TOKEN -e ANTHROPIC_API_KEY \
  -v /srv/capstone/ai/idf.json:/run/ai/idf.json:ro -v capstone-ai-cache:/var/cache/ai \
  capstone-ai
```

`-e NAME` 처럼 값 없이 넘기면 셸 환경의 값이 들어가고 명령 기록에 남지 않는다. `.env` 전체를 `--env-file` 로 넘기지 않는다
(다른 서비스의 비밀값까지 컨테이너에 들어간다).

## Compose (기존 AWS host 예시, 실행하지 않음)

```yaml
services:
  ai:
    image: <ECR>/capstone-ai@sha256:<digest>      # digest 로 고정해 재현·rollback
    cpus: 1.5
    mem_limit: 10g
    environment:
      AI_MAX_INFLIGHT: "1"
      AI_DEV_UI: "0"
      AI_SERVICE_TOKEN: ${CAPSTONE_AI_SERVICE_TOKEN}
      ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY}
    volumes:
      - /srv/capstone/ai/idf.json:/run/ai/idf.json:ro
      - ai-cache:/var/cache/ai
    networks: [ai]                                # BE worker 만 붙는 network. ports 는 publish 하지 않는다
    restart: unless-stopped
    stop_grace_period: 130s                       # 진행 중 요청(최대 130초)을 마치고 내린다
networks:
  ai: {}                                          # 외부 LLM 호출이 나가야 하므로 internal: true 로 두지 않는다
volumes:
  ai-cache: {}
```

GCP 운영 Compose는 별도 구현·검토가 필요하다. AR digest, loopback8000과 private TLS8443, Secret Manager의 승인된 숫자 version, metadata 차단·health·rollback을 연결해야 한다. 실제 배포 전 3.5 CPU/10 GiB 제한 아래 모델 적재·동시2요청·429·timeout·OOM을 측정한다. 제품 AI는 BE 통합 및 별도 활성화 인수 전까지 off를 유지한다. 이 문서의 명령은 이번 로컬 설정 작업에서 실행하지 않았다.

배포 순서는 아키텍처 문서대로 **AI readiness 확인 → BE** 다. readiness 는 `GET /internal/v1/health/ready`
(Bearer + `X-Request-Id`)가 200 이고 `profileVersions` 에 BE manifest 의 profile 이 모두 있으면 된다. readiness 는 LLM 을
호출하지 않는다 (키가 설정됐는지만 본다).

## 확인한 것 (로컬 Docker 28, arm64)

- 빌드 성공, `uid=10001` 로 실행, `HEALTHCHECK` healthy
- readiness 200: 그 commit 의 profile 목록이 `profileVersions` 에 나온다 (LLM profile 은 LLM 설정이 있을 때만). IDF 를 안 주면 readiness 503 (liveness 는 healthy)
- `/dev/` 404, 틀린 토큰 401
- 참조 클라이언트(`app/client.py`)로 컨테이너에 전체 흐름(note-links → 검증 → LLM 설명 → 설명 검증)을 불러 candidate 제안 1건

## GCP 이미지 발행 준비 (#6)

위 EC2/SSM/ECR 절차와 arm64 검증은 과거 배포 기록이다. 신규 GCP 발행은
`.github/workflows/gcp-publish-image.yml`과 `deploy/gcp/publish_preflight.py`를 사용한다.
로컬 코드 준비와 실제 AR 발행·GCP 인수는 별개이며 현재 원격 변경 승인은 없다.

- Python 3.11.18 / uv 0.12.19 공식 image index digest를 2026-10-30 registry 조회로 고정했다.
  운영 build는 `linux/amd64`, 기본 `--extra embeddings`, uv frozen, UID10001이다.
- BGE-M3 `5617a9f61b028005a4858fdac845db406aefb181`은 기존 profile을 그대로 쓴다.
  `deploy/gcp/image_smoke.py`는 합성 2문서로 IDF를 만들고 CPU 모델 적재, 1024차원 벡터,
  인증 live/ready·profile·잘못된 토큰·`/dev` 비노출을 검사한다. 실제 provider를 호출하지 않는다.
- `develop`의 수동 실행만 허용한다. 기본은 실행 안 함이며 `GCP_IMAGE_PUBLISH_ENABLED=true`,
  보호된 `image-publish` environment, BE #36의 AI publisher WIF/AR 출력이 필요하다.
  repo/owner 숫자 ID, ref, workflow를 검사하며 IAM 측 조건과 실제 token 교환도 별도 인수한다.
- `GCP_PROJECT_ID`, `GCP_REGION`, `AR_REPOSITORY=capstone-ai`, `GCP_IMAGE_SERVICE_ACCOUNT`,
  `GCP_WIF_PROVIDER`는 승인된 Terraform output으로 설정한다. 장기 JSON key를 사용하지 않는다.
- run ID와 attempt를 image tag/artifact 이름에 포함해 immutable tag를 덮지 않는다.
  배포 입력은 `image.json`의 정확한 source SHA와 digest이며 tag는 배포에 쓰지 않는다.
- AI publisher가 앱 AR·VM·DB·Secret Manager에 접근할 수 없는지는 실제 IAM 부정 시험이 남는다.
  CI 통과나 preflight는 WIF 정책·provider 호출·모델 품질의 증거가 아니다.

검증 명령(저장소 루트):

```bash
uv sync --frozen --python 3.11
uv run --frozen pytest -q
docker build --platform linux/amd64 --build-arg UV_EXTRAS="--extra embeddings" \
  --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" -t capstone-ai:gcp-check .
docker run --rm --platform linux/amd64 --entrypoint python \
  -v "$PWD/deploy/gcp/image_smoke.py:/opt/image_smoke.py:ro" \
  capstone-ai:gcp-check /opt/image_smoke.py
```

CPU smoke는 BGE-M3 모델 다운로드·적재를 수행한다. local arm64 빌드나 hash embedder 테스트를
이 검사로 대체하지 않는다. 비밀값·IDF·개인 노트·캐시는 build context 허용 목록 밖에 둔다.

## Private GCP runtime 및 release (#7)

`deploy/gcp/install.sh`는 Ubuntu 24.04 amd64 전용 설치 코드다. 실제 실행에는 별도 VM 설치 승인이 필요하다.
`host.example.json`을 Terraform output으로 채우고 `validate_host()` 검사와 SHA256을 검토한다.
`GCP_CLI_PACKAGE_VERSION`(apt exact version), `OPS_AGENT_VERSION`(`MAJOR.MINOR.PATCH`, deb 문자열 아님)을 승인 계획에 고정한다.
설치기는 Google 공식 key/installer bytes의 조회 시 SHA256을 검증하고 서명된 저장소를 사용한다.
이 작업은 프로젝트 생성·secret 값 등록·CA 발급·provider/model 선정·제품 AI 공개를 수행하지 않는다.

### 서로 다른 네 가지 고정 기준

1. **이미지 source SHA**: CI가 검증·발행한 AI 코드와 image digest. BE 코드는 별개다.
2. **설치 tool SHA**: `install.sh reviewed-host.json <40hex>`의 clean checkout commit.
   `/opt/capstone-ai/REVISION`과 manifest `bootstrapRevision`이 일치해야 한다.
3. **manifest 문서 SHA**: `GCP_RELEASE_MANIFEST_SHA`로 승인된 별도 commit을 checkout한다.
   tool commit 안에 그 commit 자신을 참조하는 manifest를 넣지 않는다.
4. **설정 revision**: `host.json`의 key 정렬·compact UTF-8 JSON SHA256 (`manifest.digest(host)`).
   host 주소·bucket·secret 자원·내부 SAN 변경은 설정과 새 manifest를 함께 검토한다.

manifest v1은 `deploy/gcp/manifest.py`로 검증한다. 필수 필드:

| 필드 | 고정 값/조건 |
| --- | --- |
| `schemaVersion`, `kind` | `1`, `ai` |
| `releaseId`, `sourceSha`, `image` | 제한된 release ID, 전체 commit, 서울 `capstone-ai/ai@sha256:…` |
| `bootstrapRevision`, `configRevision` | 설치 tool commit, host 설정 canonical SHA256 |
| `model` | `embeddings-bge-m3-1`, `BAAI/bge-m3`, 기존 고정 revision |
| `profiles` | 준비되어야 할 전체 profile; dev profile 금지 |
| `idf` | AI artifact bucket/object, 양의 숫자 generation, SHA256, 일치 source SHA |
| `provider` | `name`, relation/facts/explain/verify/sound별 명시 `models`·`efforts`, timeout≤90초 |
| `flags` | relation/explain/verify 명시 boolean. 켜진 profile은 readiness와 대조. 선택으로 `chat` boolean — `true` 이면 챗봇을 켠다 (`provider.models.chat`·`efforts.chat` 이 함께 고정되어 있어야 한다). 없으면 host driver 가 `AI_CHAT_LLM=0` 을 명시해 챗봇이 꺼진다 (옛 manifest 도 그대로 유효). 같은 방식의 선택으로 `external`(외부 지식)·`concepts`(`extract-llm-1`): `flags.<이름>` · `provider.models.<이름>` · `provider.efforts.<이름>` (둘 다 기본 꺼짐). 여러 역할을 묶는 선택 flag 로 `analogy`(역할 `analogy_*` 넷)와 `link_cards`(역할 `link_screen`·`link_generate`·`link_check`)가 있다. |
| `secrets` | serviceToken/providerKey/tlsBundle 전체 resource와 숫자 version |
| `tls` | zonal 내부 DNS SAN, public CA PEM SHA256 |
| `cache` | `responses: disabled`, `modelScope: pinned-revision` |

승인된 IDF/provider/CA가 없으면 실제 manifest를 만들거나 허위 준비 완료로 표시하지 않는다.
`host.example.json`의 `REPLACE_…`는 실행 검증에서 거부된다. IDF가 배포 source/config와 맞는지 실제 extractor의
readiness도 확인한다. TLS secret JSON은 `certificate`(leaf PEM), `privateKey`(leaf key), `caCertificate`(public CA)
세 필드만 받는다. CA 개인키는 이 JSON·VM·이미지·state에 넣지 않는다. 서명 담당자·갱신 책임은 별도 결정한다.
leaf SAN/체인/키 일치 및 잔여 유효기간 14일을 preflight에서 검사한다.

### 배포·취소·재부팅·복구

- AI 전용 release bucket의 `releases/<releaseId>.json`, `operations/<operationId>.json`은 generation 0
  create-only. 같은 내용 재실행은 허용하고 같은 ID의 다른 내용은 거부한다.
- host는 `flock`으로 직렬화하고, 변경 전에 fsync한 operation journal을 남긴다.
  GCS `state.json`의 `{current,previous}`를 읽은 generation으로만 교체한다. stale expected release는 기동 전에 거부한다.
- root 전용 release directory에 IDF·숫자 version secret·leaf TLS·Compose 설정을 준비하고 검증한다.
  현재 release는 준비 실패에 영향받지 않는다. config·model·IDF·secret·TLS가 하나의 복원 단위다.
- 비밀없는 drain marker는 Nginx worker가 접근할 수 있는 `/run/capstone-ai-control`(0755)에만 둔다.
  secret release root `/var/lib/capstone-ai`의 0700은 유지한다.
- Nginx와 runtime의 새 요청을 drain한 뒤 기존 프로세스를 최대 180초 동안 종료한다.
  private IP:8443만 Nginx가 받고 Docker는 `127.0.0.1:8000`에만 publish한다.
  AI 내부 처리 115초, provider≤90초, BE 예산130초, Nginx160초, uvicorn graceful150초, Docker stop180초다.
  keep-alive160초를 처리 제한으로 사용하지 않는다.
- 새 컨테이너의 인증 ready/profile·TLS SAN·잘못된 토큰401 검증 후 CAS한다.
  CAS 응답 유실은 cloud state를 다시 읽어 실제 결과를 확인한다. 해석 불가 상태는 maintenance를 유지한다.
- 실패 시 알려진 이전 manifest 전체를 복원한다. 최초 배포 실패는 중지+maintenance다.
  GCP AI 배포 실패가 앱 `aiEnabled=false`나 CRUD를 바꾸지 않는다.
- IAP는 detached systemd operation만 제출한다. Actions 취소가 host 작업을 죽이지 않는다.
  재실행은 같은 operation ID와 같은 request를 사용하고 journal을 확인한다. runner 성공은 durable phase `succeeded`일 때만 기록한다.
- 재부팅 및 Docker 재시작은 `capstone-ai.service`가 미완료 journal·GCS state를 먼저 reconcile한다.
  컨테이너 restart policy는 `no`라서 검증 전 자동 재기동하지 않는다. SQL/DB rollback은 존재하지 않는다.
- rollback 요청은 state의 `previous`만 허용한다. installed tool/config revision이 달라 호환 검증에 실패하면
  tool/config 복구도 포함한 별도 계획이 필요하며, 예전 이미지만 무조건 기동하지 않는다.

### 권한·캐시·관측

`capstone-ai-metadata.service`는 Docker FORWARD에서 IPv4/IPv6 metadata를 차단한다. host의 ADC는 INPUT/OUTPUT
경로를 유지한다. 실제 VM에서 container→metadata 거부, host→ADC 정상, AI→SQL/앱 secret 거부를 각각 시험해야 한다.
실제 환경 검증 없이 이 규칙 존재만으로 격리를 완료했다고 보고하지 않는다.

현재 AI 결과 캐시 키에는 확정된 사용자 scope/삭제/TTL 계약이 없다. 운영 entrypoint `app.gcp_runtime`는
기존 알고리즘 변경 없이 원문·관계·설명·검증 응답 캐시를 비활성화한다. public 모델 파일만 고정 revision으로
별도 mount에 보존한다. 모델 cache의 용량·현행/이전 revision 보존 및 삭제는 운영 인수 시 정한다.
로그는 SDK 예외·원문·credential을 출력하지 않도록 runtime diagnostic만 남기며 Nginx access log는 끈다.
Docker 로그는 10 MiB×3으로 회전한다. Ops Agent 기본 syslog 수집을 명시적으로 끄고 host metrics와
`observe.py`가 5분마다 만드는 비식별 readiness/TLS 만료 상태만 전송한다. provider는 호출하지 않는다.
health JSONL은 5 MiB/daily, 14개 회전한다. `state=degraded` 또는 `tlsExpiring=true`의 log-based alert와
수신자 연결은 실제 GCP 인수 항목이다. [Ops Agent 설정](https://docs.cloud.google.com/stackdriver/docs/solutions/agents/ops-agent/configuration)을 따른다.

실제 인수에는 cold/warm RSS·latency, 동시2요청·429·timeout·drain, TLS 만료 알림·CA 갱신, model cache 용량,
앱 VM에서 인증 ready/profile 및 잘못된 CA/token, 외부 8000/8443 차단, AI→SQL 거부, 재부팅/rollback,
Ops Agent 수신/알림을 포함한다. readiness는 provider를 호출하지 않는다. 실제 provider smoke는 승인된
합성 fixture·호출 수/비용 한도 안에서 별도 수행하고 비용 미측정을 0으로 보고하지 않는다.

### 원격 게시 및 실행 전 필요한 설정

- `image-publish`와 `ai-production` environment의 reviewer 및 develop deployment 정책.
- 숫자 owner/repo ID, develop, environment, exact caller `gcp-deploy.yml`, SHA로 고정한 reusable claim을
  대조한 AI WIF. publisher와 deployer는 다른 SA이며 앱 release bucket/앱 secret/SQL 권한이 없다.
- `GCP_AI_DEPLOY_TOOL_SHA`, `GCP_RELEASE_MANIFEST_SHA`, AI 전용 `GCP_VM_NAME`·`RELEASE_BUCKET`,
  project/zone/WIF/deployer SA. `GCP_DEPLOY_ENABLED` 기본 비활성. 이 설정 및 workflow 실행은 별도 승인 대상이다.
- 로컬-only commit은 Actions checkout할 수 없다. 원격 게시 후 ref 접근을 검증하고 WIF를 활성화한다.
- 이 배포는 private AI 서버 인수다. BE 기능 계약 승인이나 운영 사용자 대상 AI 공개를 대신하지 않는다.

AI caller는 원격 develop commit `9039843f6736d94a0941580f31c60b37a4549880`의 reusable/tool에 고정했다.
이 commit의 `host_driver.py`가 컨테이너 CPU 3.5·메모리 10 GiB·`AI_MAX_INFLIGHT=1`·`OMP_NUM_THREADS=3`을 쓴다. 설치 tool SHA
(`/opt/capstone-ai/REVISION`), manifest `bootstrapRevision`, `GCP_AI_DEPLOY_TOOL_SHA`, WIF `job_workflow_ref`
(Terraform `ai_deploy_workflow_sha`)도 같은 값으로 대조한 후 사용한다. Manifest는 별도의 `GCP_RELEASE_MANIFEST_SHA`에서 읽는다.
