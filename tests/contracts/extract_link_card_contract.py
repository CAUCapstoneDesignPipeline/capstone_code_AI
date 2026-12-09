"""docs 저장소의 api/ai-openapi.yaml 에서 연결형 카드 만들기의 계약(경로 /link-cards/cards 와 그것이 가리키는 스키마·응답·헤더 정의)만 JSON 으로 뽑는다.

  python tests/contracts/extract_link_card_contract.py [ai-openapi.yaml 경로]    # 같은 폴더의 ai-link-card.json 을 다시 쓴다

CI 에는 PyYAML 도 docs 저장소도 없으므로 시험은 이 사본으로 돈다. 사본이 docs 의 yaml 과 같은지는 yaml 이 있을 때 test_link_card_contract.py 가 본다.
계약의 예시 파일(api/examples/link-cards/ 의 카드 요청·응답·오류)은 같은 폴더의 link-cards/ 에 그대로 옮겨 둔다.
뽑는 방식은 쪽 이미지 변환의 것(extract_conversion_contract.py)과 같다.
"""

import json
import sys
from pathlib import Path

from extract_conversion_contract import extract as extract_path

PATH = "/link-cards/cards"
PREFIX = "AiLinkCard"
HERE = Path(__file__).resolve().parent
COPY = HERE / "ai-link-card.json"


def extract(spec: dict) -> dict:
    return extract_path(spec, PATH, PREFIX)


if __name__ == "__main__":
    import yaml
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1].parent / "docs/api/ai-openapi.yaml"
    COPY.write_text(json.dumps(extract(yaml.safe_load(source.read_text(encoding="utf-8"))), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
