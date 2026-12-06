# OCR 변환 실험 측정 도구

PDF 쪽을 이미지로 그려 세 제공자의 멀티모달 모델에 변환시키고, 글자 층과 견주거나(E2) 판정 모델로 검사해(E3) 후보를 고른다. 비용과 시간(E4)은 두 실험의 호출에서 함께 센다.

개인 자료 규칙: 강의 PDF 원본, 쪽 이미지, 변환 결과, 판정 응답은 저장소 안에 쓰지 않는다. 산출물은 모두 `--work-dir` 아래에 둔다. 표준 출력과 집계 파일에는 수치와 불투명 id만 싣는다.

## 준비

```bash
pip install -r experiments/ocr/requirements.txt      # AI 저장소 루트(ai/)에서
```

- 키와 모델은 `experiments/env.py`가 읽는다 (`.env.experiments` 또는 환경 변수).
- 판정은 Codex CLI와 Copilot CLI를 하위 프로세스로 부른다. 둘 다 로그인되어 있어야 하고 PATH에서 `codex`, `copilot`을 찾는다. 다른 곳에 있으면 `--codex-bin`, `--copilot-bin`으로 경로를 준다.
- 모든 명령은 `ai/` 폴더에서 `python -m experiments.ocr.<이름>`으로 돌린다.
- PDF 입력은 `inventory.json`(`classify_pdfs.py`의 결과)과 그 안의 상대 경로를 풀 기준 폴더(`--pdf-root`)다.

공통 인자: `--inventory`, `--pdf-root`, `--work-dir`.

PDF 목록 만들기(`classify_pdfs.py`): `python -m experiments.ocr.classify_pdfs 폴더 [폴더 ...] --out-dir OUT [--exclude 이름패턴 ...]`. 건너뛸 폴더는 `--exclude`로 준다(기본 `.git node_modules .venv`).

## 실행 순서

1. `engines --check`: 세 제공자를 작은 이미지로 한 번씩 불러 본다 (`--work-dir`만 필요). `judge --check`는 세 판정 모델을 같은 방식으로 본다 (`--codex-bin`, `--copilot-bin`).
2. `sample`: 표본을 한 번 뽑아 `samples.json`에 고정한다. 다시 돌려도 바꾸지 않는다 (`--seed`).
3. `render`: 쪽을 PNG로 그린다 (`--set e2_tune|e2_confirm|e3_candidates|e3_tune|e3_confirm`, `--dpi`, `--half`, `--limit`). 같은 쪽·DPI는 다시 그리지 않는다.
4. `run_e2`: E2를 돈다 (`--prompt 변환지시문`, `--label`, `--set tune|confirm`, `--dpi`, `--half`, `--candidates`, `--limit`, `--workers`, `--token-budget`). 설정마다 `e2/results.json`에 한 줄씩 쌓인다.
5. `run_presence`: 필기 후보 쪽을 세 판정 모델로 가려 E3 표본을 확정한다 (`--instruction 필기 여부 판정 지시문`, `--dpi`, `--judge-workers`). 필기 PDF가 10개 미만이면 표본을 만들지 않고 그 사실만 기록한다.
6. `run_e3`: E3을 돈다 (`--round N`, `--prompt`, `--instruction 변환 판정 지시문`, `--set`, `--dpi`, `--half`, `--judge-dpi`, `--candidates`, `--limit`, `--traps`, `--workers`, `--judge-workers`, `--token-budget`). 결과는 `e3/round-N/` 아래 `results.json`, `failures.json`, `traps.json`.
7. `report`: E2·E3·E4 수치를 `summary.md`로 모은다.

## 모듈

| 파일 | 하는 일 |
| --- | --- |
| `sample.py` | 표본 고정. E2 조정·확인 30쪽씩(PDF 단위로 겹치지 않음), E3 후보 최대 120쪽 |
| `render.py` | pymupdf로 쪽 그리기. 쪽을 위아래 반으로 나누는 옵션과 캐시 |
| `engines.py` | 세 제공자 호출, 응답 캐시, 호출별 토큰·시간 기록, 토큰 예산 |
| `cer.py` | 정규화(규칙은 파일 머리 설명), 편집 거리 CER, 글자 다중집합 보조 지표, 중앙값·합산 |
| `run_e2.py` | E2 실행과 후보·설정별 표 |
| `judge.py` | CLI 판정 호출기. 매 호출 새 빈 임시 폴더, 응답 캐시, 사용 한도 감지 |
| `verdict.py` | 판정 집계 규칙 (같은 회사 판정 제외, 함정 미달 판정 모델 제외, 판정 불성립, 통과율) |
| `e2_common.py` | E2 보조 분석: 세 후보가 똑같이 틀린 쪽(정답 쪽의 문제)을 가려 그 쪽을 뺀 수치를 따로 낸다 (`--set`, `--dpi`, `--label`, `--half`) |
| `traps.py` | 함정 문항 (짝 바꾸기, 문장 끼우기, 문단 지우기) |
| `run_presence.py`, `run_e3.py` | 필기 여부 판정과 E3 |
| `report.py` | 수치 모음 |

## 작업 폴더 구성

`samples.json`, `render/`, `cache/convert/`, `cache/judge/`, `calls.jsonl`(호출 기록), `usage.json`(누적 토큰), `e2/`, `e3/`, `summary.md`.

## 알아 둘 것

- 변환 응답은 (모델, 지시문 해시, 이미지 해시, 옵션)으로, 판정 응답은 (판정 모델, 지시문 해시, 문항 해시)로 캐시한다. 같은 명령을 다시 돌려도 호출하지 않는다.
- 토큰 예산(`--token-budget`, 기본 1천만)은 호출 전에 확인하고, 넘을 것 같으면 멈춘 채 결과를 저장한다.
- 판정 CLI가 사용 한도 오류를 내면 멈추고 알린다. 같은 명령을 다시 돌리면 받은 응답은 건너뛴다.
- 변환 결과 안에 판정 지시문의 구분선이 있는 쪽은 판정하지 않고 따로 센다.
- 함정의 바탕은 정상 판정에서 통과한 변환 결과만 쓰고, 바탕이 이미 노린 값을 받은 함정은 그 판정 모델의 집계에서 뺀다.
- 테스트: `uv run --frozen pytest -q tests/experiments/test_ocr_*.py` (외부 호출 없음, pymupdf가 없으면 그리기 시험만 건너뛴다).
