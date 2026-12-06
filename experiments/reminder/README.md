# 전에 배운 내용 알림 평가

노트 본문에서 "최상위 주제(과목)가 다른 예전 노트가 이미 설명한 키워드"에 표시를 붙이는 기능의 기준을 잰다. 무엇을 어떻게 쟀고 결과가 어땠는지는 `docs/eval/reminder.md` 에 있다.
서버(BE)는 LLM 없이 저장된 분석 결과만으로 고른다. BE 가 가진 것은 노트의 제목·본문·주제·작성 시각과 노트마다 추출된 개념(label, 본문 언급 위치 mentions 최대 20개)뿐이고, 점수(confidence)는 저장하지 않으므로 기준에 쓰지 않는다.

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
- `production.json`: 서버용. `r1.json` 과 같고 `timing.window` 만 600(초)이다. 고정한 기준은 이 파일과 `criteria.py` 의 `marks()` 다.
- `narrow.json`: 가장 좁은 기준(제목에 키워드가 있을 때만). `r0.json` 과 내용이 같고 이름과 설명만 다르다.

## 키 설정

LLM 을 부르는 `judge` 는 `experiments/env.py` 를 거쳐 키를 읽는다. 키 설정, 모델·추론량, 토큰 원장과 상한은 `experiments/analogy/README.md` 의 "키 설정"과 "토큰 원장과 상한" 절과 같다.

## 판정 집계

- 모델마다 함정을 hide 로 거른 비율이 0.9 미만이면 그 모델을 회차에서 뺀다. 표시 문항의 답 없음이 0.1 을 넘어도 뺀다. 답 없음은 세 번까지 캐시 없이 다시 부른 뒤에도 유효한 JSON 이 아닌 경우다.
- 남은 모델이 셋이면 둘 이상, 둘이면 둘 다 show 일 때 통과다 (답 없음은 hide). 하나 이하면 `judgment: invalid` 로 적고 정밀도를 내지 않는다.
- `fixer-input.json` 은 기준을 고치는 역할에게 주는 유일한 자료이고 집계(설정, 양, 정밀도, 실패 이유, 특징 구간별 표)만 담는다. 키워드, 노트 제목, 문장, 모델의 원답, 판정 지시문은 넣지 않는다.

## 운영과 다른 점

- IDF: 운영 IDF 파일이 로컬에 없어 노트 폴더 전체(50,000자 넘는 노트 제외)로 `build_idf` 를 다시 만들어 쓴다. 운영의 IDF 와 문서 수·빈도가 달라 개념 목록이 조금 다를 수 있다.
- 노트 수: 본문이 50,000자(UTF-16 단위)를 넘는 노트는 BE 제한 때문에 뺀다.
- 시점: 실험의 `when` 은 학기 순서라 같은 학기 노트는 서로 `unknown` 이다 (`timing.window` 0). BE 는 초 단위 작성 시각에 `window` 600 을 쓴다.
- 문장 자르기는 마크다운 표시와 `.`, `?`, `!` 뒤 공백만 본다. 코드 블록 안의 줄도 문장으로 센다.

## BE 대조용 고정 입력

`tests/experiments/fixtures/reminder/parity/` 의 `config.json`(= `configs/production.json`), `notes.json`(지어낸 노트), `expected.json`(경우별 기대 표시)을 BE 가 읽어 같은 표시를 같은 순서로 내는지 본다. 읽는 법은 `parity.py` 의 설명에 있다.

- 현재 코드와 맞는지: `python -m experiments.reminder.parity`
- `expected.json` 다시 쓰기: `python -m experiments.reminder.parity --write` (그만 보기 경우를 더하려면 `--add <노트 id> <key> ...`)
- `criteria.marks(..., trace=[])` 로 키워드가 어느 이유로 빠졌는지 셀 수 있다. 시험이 이 이유별 개수와 문턱 하나만 푼 결과로 각 경우가 실제로 걸리는지 확인한다.

## 시험

`tests/experiments/test_reminder_*.py` 가 지어낸 노트(`tests/experiments/fixtures/reminder/`)와 가짜 LLM 으로 돈다. 개인 노트도 API 호출도 필요 없다.
