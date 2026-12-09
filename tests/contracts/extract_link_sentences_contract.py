"""docs 저장소의 api/ai-openapi.yaml 에서 연결형 카드의 개념 문장 뽑기·쌍 선별 계약(경로 /link-cards/sentences · /link-cards/pair-screenings 와
그것이 가리키는 스키마·응답·헤더 정의)만 JSON 으로 뽑는다.

  python tests/contracts/extract_link_sentences_contract.py [ai-openapi.yaml 경로]    # 같은 폴더의 ai-link-sentences.json 을 다시 쓴다

CI 에는 PyYAML 도 docs 저장소도 없으므로 시험은 이 사본으로 돈다. 사본이 docs 의 yaml 과 같은지는 yaml 이 있을 때 test_link_sentences_contract.py 가 본다.
뽑는 방식은 쪽 이미지 변환의 것(extract_conversion_contract.py)과 같고, 두 경로를 한 사본에 합친다.
"""

import json
import sys
from pathlib import Path

from extract_conversion_contract import extract as extract_path

PATHS = ("/link-cards/sentences", "/link-cards/pair-screenings")
PREFIXES = ("AiLinkSentence", "AiLinkScreen")
HERE = Path(__file__).resolve().parent
COPY = HERE / "ai-link-sentences.json"


def extract(spec: dict) -> dict:
    out = {"paths": {}, "components": {}}
    for path, prefix in zip(PATHS, PREFIXES):
        part = extract_path(spec, path, prefix)
        out["paths"].update(part["paths"])
        for section, nodes in part["components"].items():
            out["components"].setdefault(section, {}).update(nodes)
    return json.loads(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    import yaml
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1].parent / "docs/api/ai-openapi.yaml"
    COPY.write_text(json.dumps(extract(yaml.safe_load(source.read_text(encoding="utf-8"))), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
