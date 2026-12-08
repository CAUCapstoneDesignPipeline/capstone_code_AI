"""docs 저장소의 api/ai-openapi.yaml 에서 알림 다른 뜻 판정의 계약(경로 /reminder/sense-decisions 와 그것이 가리키는 스키마·응답·헤더 정의)만 JSON 으로 뽑는다.

  python tests/contracts/extract_reminder_sense_contract.py [ai-openapi.yaml 경로]    # 같은 폴더의 ai-reminder-sense.json 을 다시 쓴다

CI 에는 PyYAML 도 docs 저장소도 없으므로 시험은 이 사본으로 돈다. 사본이 docs 의 yaml 과 같은지는 yaml 이 있을 때 test_reminder_sense_contract.py 가 본다.
뽑는 방식은 쪽 이미지 변환의 것(extract_conversion_contract.py)과 같다.
"""

import json
import sys
from pathlib import Path

from extract_conversion_contract import extract as extract_path

PATH = "/reminder/sense-decisions"
PREFIX = "AiReminderSense"
HERE = Path(__file__).resolve().parent
COPY = HERE / "ai-reminder-sense.json"


def extract(spec: dict) -> dict:
    return extract_path(spec, PATH, PREFIX)


if __name__ == "__main__":
    import yaml
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1].parent / "docs/api/ai-openapi.yaml"
    COPY.write_text(json.dumps(extract(yaml.safe_load(source.read_text(encoding="utf-8"))), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
