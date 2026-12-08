# 전에 배운 내용 알림 평가

노트 본문에서 "최상위 주제(과목)가 다른 예전 노트가 이미 설명한 키워드"에 표시를 붙이는 기능의 기준을 잰다. 무엇을 어떻게 쟀고 결과가 어땠는지는 `docs/eval/reminder.md` 에 있다.
서버(BE)는 LLM 없이 저장된 분석 결과만으로 고른다. BE 가 가진 것은 노트의 제목·본문·주제, 최상위 주제의 수강 학기와 노트마다 추출된 개념(label, 본문 언급 위치 mentions 최대 20개)뿐이고, 점수(confidence)는 저장하지 않으므로 기준에 쓰지 않는다.

- **양**: 표시가 하나 이상 나온 노트 수 / 양의 분모 (주제가 다르고 시점이 earlier 또는 unknown 인 노트가 하나라도 있는 노트 수). 통과 기준 1/3 이상
- **정밀도**: 표시 표본 가운데 모델 판정을 통과한 비율. 통과 기준 2/3 이상
- **실패 이유**: 통과하지 못한 표시의 이유 분포 (fragment, generic, different_sense, passing_mention)

아래 명령은 `ai/` 폴더에서 `python -m experiments.reminder.<이름>` 으로 실행한다. 기준은 `criteria.py` 의 순수 함수 `marks()` 하나이고 나중에 Java 로 옮긴다. 옮긴 구현은 `parity.py` 의 고정 입력으로 대조한다.

## 필요한 자료 (저장소에 없다)

- 노트 폴더: 과목 폴더마다 `.md` 노트가 있고 루트 `README.md` 에 과목 표(`| [이름](링크) | \`폴더/\` | 수강 | 노트 |`)가 있다. 하위 폴더의 노트도 그 과목의 노트이고 `README.md` 와 `assets/` 는 뺀다.
- 실험 산출물 폴더 `OUT`: 노트 기록, 분할, 함정, 회차별 결과, LLM 캐시와 원장이 쌓인다. 저장소 밖에 두고, 노트에서 나온 자료와 LLM 응답은 저장소에 넣지 않는다.
- 판정 지시문 `judge/show.v1.md` 와 함정 설계 `judge/traps.v1.md` 는 저장소에 있다 (지어낸 보기만 들어 있다).

## 실행 순서

1. 노트 분석: `prepare --notes <노트 폴더> --out OUT`
   과목 폴더마다 최상위 주제 하나, `when` 은 수강 학기의 순서(2학년 1학기=1, 2학년 2학기=2, 3학년 1학기=3 ...)이고 학기가 없으면 null 이다. 운영과 같은 결정적 추출(`extract-det-3`)로 `OUT/notes.jsonl` 을 만들고, 과목별로 반반 나눈 조정용·확인용 분할을 `OUT/split.json` 에 한 번 고정한다 (`--resplit` 이면 다시 만든다).
2. 기준 적용: `criteria --out OUT --config experiments/reminder/configs/r1.json --split tune --run r1`
   그 분할의 노트를 지금 노트로 보고(예전 노트 후보는 전체 노트) 표시를 `OUT/rounds/r1/marks.json` 에 쓰고 양을 출력한다. 한 회차 이름에는 한 분할만 쓴다. 확인용은 `--split confirm` 과 새 회차 이름으로 한 번만 돌린다.
3. 판정 문항: `items --out OUT --run r1 --split tune [--sample 150]`
   표시 표본과 함정 50개(분할마다 한 번 만들어 `OUT/traps-<split>.json` 에 고정)를 섞어 `items.json` 으로 만든다. 표본은 표시의 고정 id 순으로 앞에서 자르므로 기준을 바꿔 다시 돌려도 같은 표시는 같은 문항이 되어 캐시를 다시 쓴다.
4. 판정: `judge --out OUT --run r1 --instructions experiments/reminder/judge/show.v1.md` (`--dry-run` 은 문항 수와 예상 호출 수만 본다)
   세 제공자에 같은 프롬프트를 보내고 `verdicts-<제공자>.json`, `summary.json`, `fixer-input.json` 을 쓴다. 토큰 상한은 800만이다. LLM 을 부르는 것은 이 단계뿐이다.

## 회차 설정

`configs/` 의 설정 파일은 `name`, `description` 과 `criteria.py` 의 `DEFAULTS` 와 같은 모양의 값을 가진다. 빠진 값은 기본값이다.

- `r0.json`: 첫 기준. 예전 노트의 제목에 키워드가 있을 때, 그 노트에서 키워드가 처음 나온 문장.
- `r1.json`: 예전 노트에 키워드를 정의하는 꼴의 문장이 있을 때만, 다른 뜻(두 과목이 함께 가진 개념 비율, 키워드 주변 개념의 겹침)을 걸러 내고 공백 없는 한글 낱말과 5개 이상 과목에 퍼진 키워드를 뺀다. 조정용과 확인용에서 통과했다.
- `production.json`: 서버용. `r1.json` 과 같고 `timing`(`window` 0, `source` `term`)과 `rank.current`(`title_or_heading`, `bold`, `mentions`)만 다르다. 고정한 기준은 이 파일과 `criteria.py` 의 `marks()` 다.
- `narrow.json`: 가장 좁은 기준(제목에 키워드가 있을 때만). `r0.json` 과 내용이 같고 이름과 설명만 다르다.
- `o-mentions.json`, `o-heading.json`, `o-combined.json`, `o-heading-mentions.json`: `r1.json` 과 같고 `rank.current` 만 다르다. 5개를 고르는 순서 안이다.

## 5개를 고르는 순서

노트 하나에 표시가 `max_marks`(5)개를 넘게 나오면 정렬해서 앞의 5개를 고른다. 지금은 예전 노트 제목에 있는 것(`score`), 예전 노트의 언급 수, key 오름차순이다.
설정 `rank.current` 에 지금 노트에서의 비중을 이름으로 적으면 위의 정렬 키 앞에 목록의 순서대로 둔다 (모두 내림차순). 기본은 빈 목록이고 그때는 결과가 예전과 같다.

- `title`: key 가 지금 노트의 제목에 있다 (0/1, `title_hit` 의 token 방식)
- `heading`: 지금 노트에서 그 key 의 언급 가운데 제목줄(`#`) 안에 있는 것이 있다 (0/1)
- `bold`: 그 언급 가운데 굵은 글씨 안에 있는 것이 있다 (0/1)
- `mentions`: 지금 노트에서 그 key 의 언급 수
- `title_or_heading`: title 또는 heading (0/1)

`rank.current` 가 비어 있지 않으면 표시의 `features` 에 `current: {title, heading, bold, mentions}` 가 더해진다. `criteria` 가 쓰는 `marks.json` 에는 노트마다 상한으로 자르기 전의 후보 수가 `candidates`(노트 id: 개수)로,
`stats` 에는 `candidates`(합)와 `notes_over_cap`(후보가 상한을 넘는 노트 수)이 더해진다. 순서에 따라 표시가 달라지는 것은 이 노트들뿐이다.
`timing.source`(`when` 기본, `term`, `created`)는 서버가 `when` 을 무엇으로 채우는지 적어 두는 값이다. 기준 모듈은 이 값을 쓰지 않고 늘 노트의 `when` 을 견준다. 서버는 `term` 이다: 노트의 `when` 은 그 노트의 최상위 주제의 수강 학기 순번(`termYear * 4 + first 0, summer 1, second 2, winter 3`)이고, 학기를 적지 않은 주제의 노트와 미분류 노트는 null 이다. 작성 시각으로 추정하지 않는다.

순서 안끼리 견주는 법: 안마다 `criteria` 를 같은 분할로 돌리고(견줄 기준은 `r1.json` 설정으로 `--run o-current`) 표시가 달라진 노트를 본다. 새로 들어온 표시는 기존 `items` 와 `judge` 로 판정하고(같은 표시는 같은 문항 id 라 캐시를 다시 쓴다),
"이 키워드가 이 노트의 중심인가"는 아래 `central` 로 잰다. `central` 은 통과 기준이 아니라 고르는 근거다.

## 중심 판정

`central --out OUT --split tune|confirm --runs <회차> [<회차> ...] --instructions experiments/reminder/judge/central.v1.md [--dry-run]`
각 회차의 `marks.json` 에서 후보 수가 `max_marks` 를 넘는 노트의 표시만 모아 (지금 노트 id, key) 로 합쳐 한 번만 세 모델에게 묻는다. 문항은 지금 노트의 과목·제목·소제목(제목줄)과 키워드, 키워드가 나오는 지금 노트의 문장(최대 5개)이다.
함정 30개를 분할마다 한 번 만들어 `OUT/central-traps-<split>.json` 에 고정한다 (다른 과목 노트의 키워드를 이 노트에 붙인 것이고 기대 답은 중심 아님). 응답은 `{"central": true|false}` 만 유효하다.
`OUT/rounds/central-<split>/` 에 `items.json`, `verdicts-<제공자>.json`, `summary.json` 을 쓴다. `--dry-run` 은 아무것도 쓰지 않고 문항 수와 예상 호출 수만 본다.

- 모델마다 함정을 false 로 거른 비율이 0.9 미만이거나 표시 문항의 답 없음이 0.1 을 넘으면 그 모델을 뺀다.
- 남은 모델이 셋이면 둘 이상, 둘이면 둘 다 true 일 때 중심이다. 하나 이하면 `judgment: invalid`.
- 회차마다 대상 노트 수, 그 노트들의 표시 수, 중심으로 판정된 표시 수와 비율을 낸다. 세 모델이 모두 같은 답을 낸 비율과 토큰도 `summary.json` 에 있다.
- `--runs` 의 `marks.json` 에 `candidates` 가 없으면(이 기능 전에 돌린 회차) 멈춘다. 같은 설정으로 `criteria` 를 다시 돌린다.

## 다른 뜻 거르기 비교

같은 낱말이 과목마다 다른 뜻으로 쓰이는 후보를 거르는 방법(6번 기준, 결정적 "같은 개념인가" 규칙, Decisions 질문)을 같은 후보로 견준다. `sense.py` 의 하위 명령 셋이고 설명은 파일 머리에 있다.

1. 6번 기준을 끄고 상한 없이(`max_marks` 1000) 후보를 전부 낸 회차를 만든다: `criteria` 를 그런 설정으로 돌리고 `items`(`--sample` 을 후보 수 이상으로), `judge` 로 표시 판정 라벨을 붙인다.
2. `sense rules --out OUT --run <회차>`: 후보마다 규칙 판정(엄격·느슨)을 `sense-rules.json` 에 쓴다. LLM 을 부르지 않는다.
3. `sense decide --out OUT --run <회차> [--dry-run]`: 후보마다 Decisions 요청 하나를 보내 `sense-decisions.json` 을 쓴다. 모델은 `AI_DECISIONS_MODEL`, 없으면 운영 기본값이다. `--dry-run` 으로 요청 수를 먼저 본다.
4. `sense evaluate --out OUT --run <회차> [--arm 'dec2(0.5,0.3)']`: 팔마다 거른 뒤 앞에서 5개의 양·정밀도·실패 이유·잘못 버린 수를 `sense-eval.json` 에 쓰고 표로 보인다.

### 노트 단위 묶음 요청

실험은 후보마다 요청을 하나씩 보냈다. 구현은 한 노트의 후보 쌍을 요청 하나에 넣으려 하므로 `sense_batch.py` 가 묶어도 확률이 같은지 잰다. 입력 글은 후보마다의 글을 빈 줄로 이은 것이고 질문은 후보마다 둘이다(질문 문구는 낱개와 같다). 요청 하나는 질문을 400개까지 받는다.

1. `sense_batch decide --out OUT --run <회차> [--dry-run] [--workers 8]`: 노트마다 요청 하나를 보내 `sense-decisions-batch.json` 을 쓴다. 캐시는 낱개와 같은 폴더를 쓰고 키만 다르다.
2. `sense_batch compare --out OUT --run <회차> [--arm 'dec2(0.3,0.3)'] [--all-arms]`: 같은 후보의 낱개 확률과 묶음 확률의 차이(분포, 문턱을 넘나든 후보)와 팔(rule6, 낱개, 묶음)의 표를 `sense-batch-eval.json` 에 쓰고 통과 기준을 본다. 모델을 다시 부르지 않는다.
3. `sense_batch crosscheck --out OUT --run <회차>`: 묶음 판정으로 기준 모듈의 판정 경로를 돌려 묶음 팔과 노트마다 견준다(아래 절).
4. `sense_batch limit --out OUT --questions 400 401`: 지어낸 글로 질문 수 한도를 확인한다.

### 판정을 입력으로 받는 경로

`criteria.marks(..., decisions=criteria.Decisions)` 는 후보 쌍마다 (같은 개념 확률, 설명 확률)을 받는다. 설정 `sense.decision`(`enabled`, `prompt_version`, `min_sense`, `min_explains`)이 켜졌을 때만 읽고, 기본과 `production.json` 은 꺼져 있다.
키워드마다 먼저 6번 기준을 적용하지 않고 가장 좋은 예전 노트를 고른다(판정을 물은 쌍). 그 쌍에 쓸 수 있는 판정(같은 두 문장, 같은 `prompt_version`, 두 확률 모두 있음)이 있으면 그 키워드는 판정만으로 정한다: 두 확률이 문턱 이상(`>=`)이면 그 쌍을 두고, 아니면 표시하지 않는다(다른 예전 노트로 넘어가지 않는다). 쓸 수 있는 판정이 없으면(없음, 한 질문만 답이 있음, 문장이 바뀜, 다른 `prompt_version`) 그 키워드는 6번 기준을 적용한 지금의 계산 그대로다. 정렬과 상한은 그대로다.
`decisions` 를 주지 않거나 비었거나 `enabled` 가 false 이면 결과와 trace 가 지금과 같다.

BE 대조용 고정 입력은 `tests/experiments/fixtures/reminder/parity/` 의 `decisions.json`(지어낸 판정과 켠 `decision` 설정)과 `expected-decisions.json`(그 판정을 쓴 표시)이고, 형식은 `parity.py` 머리에 있다. `python -m experiments.reminder.parity --decisions` 로 대조하고 `--make-decisions` 로 다시 만든다.
`sense_batch crosscheck --out OUT --run <회차>` 는 묶음 판정을 이 경로에 넣어 노트마다 보인 표시를 묶음 팔과 견준다. 판정이 전부 있는 자료에서는 같아야 한다.

## 키 설정

LLM 을 부르는 `judge` 는 `experiments/env.py` 를 거쳐 키를 읽는다. 키 설정, 모델·추론량, 토큰 원장과 상한은 `experiments/analogy/README.md` 의 "키 설정"과 "토큰 원장과 상한" 절과 같다.

## 판정 집계

- 모델마다 함정을 hide 로 거른 비율이 0.9 미만이면 그 모델을 회차에서 뺀다. 표시 문항의 답 없음이 0.1 을 넘어도 뺀다. 답 없음은 세 번까지 캐시 없이 다시 부른 뒤에도 유효한 JSON 이 아닌 경우다.
- 남은 모델이 셋이면 둘 이상, 둘이면 둘 다 show 일 때 통과다 (답 없음은 hide). 하나 이하면 `judgment: invalid` 로 적고 정밀도를 내지 않는다.
- `fixer-input.json` 은 기준을 고치는 역할에게 주는 유일한 자료이고 집계(설정, 양, 정밀도, 실패 이유, 특징 구간별 표)만 담는다. 키워드, 노트 제목, 문장, 모델의 원답, 판정 지시문은 넣지 않는다.

## 운영과 다른 점

- IDF: 운영 IDF 파일이 로컬에 없어 노트 폴더 전체(50,000자 넘는 노트 제외)로 `build_idf` 를 다시 만들어 쓴다. 운영의 IDF 와 문서 수·빈도가 달라 개념 목록이 조금 다를 수 있다.
- 노트 수: 본문이 50,000자(UTF-16 단위)를 넘는 노트는 BE 제한 때문에 뺀다.
- 시점: 실험의 `when` 은 학기 순서(1, 2, 3 ...)이고 서버의 `when` 은 학기 순번이다. 둘 다 `window` 0 으로 견주고, 같은 학기와 학기가 없는 쪽은 `unknown` 이다. 서버는 학기를 적지 않은 사용자에게 모든 표시를 중립 문구로 보인다.
- 문장 자르기는 마크다운 표시와 `.`, `?`, `!` 뒤 공백만 본다. 코드 블록 안의 줄도 문장으로 센다.

## BE 대조용 고정 입력

`tests/experiments/fixtures/reminder/parity/` 의 `config.json`(= `configs/production.json`), `topics.json`(주제와 수강 학기), `notes.json`(지어낸 노트, `when` 은 그 노트의 주제의 학기 순번), `expected.json`(경우별 기대 표시)을 BE 가 읽어 같은 표시를 같은 순서로 내는지 본다. 읽는 법은 `parity.py` 의 설명에 있다.

- 현재 코드와 맞는지(`expected.json` 과 `when` 이 `topics.json` 의 순번과 맞는지): `python -m experiments.reminder.parity`
- `expected.json` 다시 쓰기: `python -m experiments.reminder.parity --write` (그만 보기 경우를 더하려면 `--add <노트 id> <key> ...`)
- `criteria.marks(..., trace=[])` 로 키워드가 어느 이유로 빠졌는지 셀 수 있다. 시험이 이 이유별 개수와 문턱 하나만 푼 결과로 각 경우가 실제로 걸리는지 확인한다.

## 시험

`tests/experiments/test_reminder_*.py` 가 지어낸 노트(`tests/experiments/fixtures/reminder/`)와 가짜 LLM 으로 돈다. 개인 노트도 API 호출도 필요 없다.
