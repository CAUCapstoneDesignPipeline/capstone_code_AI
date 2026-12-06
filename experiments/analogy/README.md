# 비슷한 개념 추천 평가

다른 과목 노트에서 같은 발상(구조)을 가진 문단을 찾아 대응 카드로 보여 주는 기능을 잰다. 무엇을 어떻게 쟀고 결과가 어땠는지는 `docs/eval/analogy.md` 에 있다.

- **후보**: 정답 문단이 후보 10개 안에 드는 방향의 비율 (`pipeline.py candidates`, 문단 임베딩만 쓰는 기준선은 `measure.py`)
- **카드**: 낸 카드 가운데 두 회사 모델이 모두 통과시킨 비율, 함정 쌍에 카드를 내지 않는 비율 (`pipeline.py cards`, `judge.py cards`)
- **비용**: 노트 하나를 저장할 때 드는 토큰 (`pipeline.py cost`)

아래 명령은 `ai/` 폴더에서 실행한다. 모델 내려받기와 API 호출이 없는 작은 시험은 `tests/experiments/test_analogy_fixture_run.py` 가 지어낸 자료(`tests/experiments/fixtures/analogy/`)로 돌린다.

## 필요한 자료 (저장소에 없다)

개인 노트와 거기서 나온 자료는 각자 준비한다. 아래 폴더는 `.gitignore` 로 막혀 있다.

- 노트 폴더: 과목별 마크다운 노트. 과목은 표본 파일의 `subject` 로 정한다.
- `samples/<이름>.json`: `{"corpus_root": 노트 폴더, "notes": [{"path": 폴더 기준 경로, "subject": 과목, "tier": "core_strong"}], "excluded": []}`. `python -m experiments.analogy.check_sample <표본.json>` 으로 검사한다.
- `gold/<이름>.json`: 정답 쌍 `{"pairs": [{"id", "a": {"subject", "path", "line"}, "b": {...}, "lexical_overlap": "high|low"}]}`. 줄 번호는 노트 파일 기준이다.
- `gold/traps.json`: 함정 쌍(무관한 쌍, 용어만 겹치는 쌍). 모양은 정답과 같고 쌍마다 `kind` 가 있다.
- 결과는 `out/` 에 쌓인다 (LLM 응답 캐시, 토큰 원장, 임베딩 포함).

## 실행 순서

1. 문단과 임베딩: `python -m experiments.analogy.segment --sample <표본> --tiers core_strong` 으로 문단 수를 보고, `python -m experiments.analogy.search build --embedder bge-m3 --sample <표본> --tiers core_strong` 으로 벡터를 만든다. bge-m3 는 `uv sync --extra embeddings` 와 모델 내려받기가 필요하다. `--embedder hash` 는 어휘 겹침 기준선이다.
2. 임베딩만 쓴 기준선: `python -m experiments.analogy.measure <정답.json> --sample <표본> --tiers core_strong`
3. 정답 판정 (두 회사 모델이 따로 판정하고 둘 다 통과한 쌍만 인정):
   `judge.py items <쌍파일> --sample <표본> --prefix gold --out items.json`, 함정은 `--prefix trap` 으로 항목을 만들어 같이 넣는다 (id 가 `trap-` 으로 시작하는 항목을 함정으로 센다).
   `judge.py pairs --items a.json b.json --instructions experiments/analogy/judge/pair.v1.md --out out/judge-pairs`
4. 후보·카드·비용 (회차 설정은 `configs/`, 지시문은 `prompts/`):
   `pipeline.py candidates <정답.json> --config configs/r0.json --run r0 --out out/r0 --sample <표본>` 다음에 `pipeline.py cards <정답.json> --traps <함정.json> ...` 과 `pipeline.py cost --notes 40 ...` (같은 `--out`). 카드는 `judge.py cards --cards out/r0/cards.json --instructions experiments/analogy/judge/card.v1.md --out out/judge-cards --shuffle-traps 10` 으로 판정한다.
   회차: `r0` 모든 문단을 질의로, `r1` 노트당 질의 3개, `r2` 후보 10개·300자, `r3` r0 에 대응 작성 지시문 `write.v2.md`. 결과는 `pipeline.py summary --out <폴더>` 로 모아 본다.

모든 명령은 `python -m experiments.analogy.<이름>` 으로 부른다.

## 키 설정

LLM 을 부르는 단계(`pipeline.py`, `judge.py`)는 `experiments/env.py` 를 거쳐 키를 읽는다. 앞에서 정해진 값을 뒤에서 덮어쓰지 않는다.

1. 이미 있는 환경 변수
2. `EXPERIMENT_ENV_FILE` 이 가리키는 파일, 없으면 저장소에서 위로 올라가며 처음 만나는 `.env.experiments`
3. 저장소 루트의 `.env`

키 이름과 모델·추론량은 `.env.example` 의 1, 2번 항목과 같다. 키 값은 출력하거나 기록하지 않는다. `python -m experiments.analogy.llm smoke` 로 세 제공자를 한 번씩 불러 본다.

## 토큰 원장과 상한

실제로 부른 호출마다 `out/llm-ledger.jsonl` 에 한 줄(회차, 단계, 제공자, 모델, 토큰 수)이 남고 본문과 키는 남지 않는다. 같은 지시문과 입력은 `out/llm-cache/` 에서 다시 쓴다. 원장의 합계가 1,500만 토큰을 넘으면 다음 호출부터 `BudgetExceeded` 로 멈춘다. `python -m experiments.analogy.llm usage` 가 회차·단계·제공자별 합계를 보여 준다.
